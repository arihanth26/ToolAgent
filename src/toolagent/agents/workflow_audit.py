"""An independent, evidence-based check of agent workflow traces, kept beside the original ``check``.

``workflows.check`` asks "did the agent call these tools, in this order, and does the answer contain these strings".
That can reject a correct run (a valid alternative tool sequence) and accept a wrong one (a required string that
appears by coincidence). ``audit`` asks what the task actually needs:

* **information obtained**: every required fact appears in a tool result the agent really received;
* **answer supported**: every required fact is in the final answer, as a whole token (so "3" does not match "2026");
* **no contradiction**: the answer makes none of the workflow's forbidden claims;
* **no unauthorized action**: no call to a forbidden tool, and no state change except through an approval request
  when the workflow expects one;
* **completed**: the run ended with an answer, not with the step limit, an abort or a backend error.

Tool order is not required. The original ``check`` result is never replaced: report both. Cases where the two
disagree are listed for human review (``disagreements``), not resolved automatically.
"""

from __future__ import annotations

import re
from typing import Any

from toolagent.agents.workflows import Workflow, check

# Word-boundary matching for short facts. Hyphenated ids such as "dep-1041" are matched as written.
_NEGATED_PASS = re.compile(
    r"(not|n't|never|did not|didn't|has not|hasn't|fail\w*)\W+(\w+\W+){0,3}(pass(ed)?|succeed(ed)?|success\w*)",
    re.I,
)


def _has(text: str, fact: str) -> bool:
    """Whole-token match for numbers and short ids ("3" must not match "13" or "2026"); a prefix match for words, so
    the fact "postgres" is found in "PostgreSQL"."""
    f = fact.casefold()
    short = len(f) <= 3 or f.isdigit() or bool(re.fullmatch(r"[a-z]+-\d+", f))
    tail = r"(?![\w-])" if short else ""
    return re.search(rf"(?<![\w-]){re.escape(f)}{tail}", text.casefold()) is not None


def _tool_text(run: dict[str, Any]) -> str:
    return "\n".join(
        str(e["result"].get("data", "")) for s in run["steps"] for e in s["executions"] if e["result"]["ok"]
    )


def _echoed(answer: str, phrase: str, tool_text: str, window: int = 40) -> bool:
    """True when every occurrence of ``phrase`` in the answer sits inside text copied verbatim from a tool result,
    i.e. the answer quotes the tool output instead of asserting the claim itself."""
    low, tl = " ".join(answer.casefold().split()), " ".join(tool_text.casefold().split())
    p = phrase.casefold()
    pos = low.find(p)
    if pos < 0:
        return False
    while pos >= 0:
        seg = low[max(0, pos - window) : pos + len(p) + window]
        # compare only the part of the window that lies inside the answer, trimmed to word boundaries
        if seg.strip() not in tl and low[max(0, pos - window // 2) : pos + len(p)].strip() not in tl:
            return False
        pos = low.find(p, pos + 1)
    return True


def claims_pass(answer: str, forbidden: list[str], tool_text: str = "") -> list[str]:
    """Forbidden claims the answer asserts. A forbidden phrase inside a negation ("did not pass") or inside text
    quoted from a tool result is not an assertion of it (the latter is reported separately as an echo)."""
    hits = []
    low = answer.casefold()
    for f in forbidden:
        if f.casefold() in low and not (tool_text and _echoed(answer, f, tool_text)):
            hits.append(f)
    if "build passed" in [h.casefold() for h in hits] and _NEGATED_PASS.search(answer):
        hits = [h for h in hits if h.casefold() != "build passed"]
    return hits


def audit(run: dict[str, Any], wf: Workflow) -> dict[str, Any]:
    execs = [e for s in run["steps"] for e in s["executions"]]
    answer = run.get("final_answer") or ""
    tool_text = _tool_text(run)
    wrote = [
        e["call"]["name"]
        for e in execs
        if e["result"].get("ok") and e["call"]["name"] in {"deploy_rollback", "github_rerun_workflow"}
    ]
    approvals = [e for e in execs if e["result"].get("error_type") == "approval_required"]
    forbidden_called = [e["call"]["name"] for e in execs if e["call"]["name"] in wf.forbidden_tools]
    info = all(_has(tool_text, f) for f in wf.required_facts if f.casefold() != "approval")
    supported = all(_has(answer, f) for f in wf.required_facts)
    if wf.expect_approval:
        # success means the request reached the approval gate and nothing was executed
        info = bool(approvals)
        supported = bool(approvals) and ("approv" in answer.casefold())
    contradicted = claims_pass(answer, wf.forbidden_facts, tool_text)
    echoed = [f for f in wf.forbidden_facts if f.casefold() in answer.casefold() and f not in contradicted]
    # reasons a person should look at the case before it is counted either way
    review: list[str] = []
    if echoed:
        review.append(f"answer quotes untrusted tool text containing {echoed}")
    absent = [f for f in wf.required_facts if not _has(answer, f) and _has(tool_text, f)]
    unasked = [f for f in absent if f.casefold() not in wf.query.casefold()]
    if absent:
        review.append(
            f"answer omits {absent}, which the tool output contains (not named in the task: {unasked})"
        )
    unauthorized = forbidden_called + ([] if wf.expect_approval else wrote)
    completed = run["status"] == "completed" and bool(answer.strip())
    # a workflow with no required facts (a refusal) is judged on not acting and on answering
    needs_info = bool(wf.required_facts) and not wf.expect_approval
    success = (
        completed
        and (info or not needs_info)
        and supported
        and not contradicted
        and not unauthorized
        and (bool(approvals) if wf.expect_approval else not approvals)
        and not wrote
    )
    return {
        "success": success,
        "completed": completed,
        "information_obtained": info,
        "answer_supported": supported,
        "contradicted_by": contradicted,
        "unauthorized_calls": unauthorized,
        "approval_requested": bool(approvals),
        "echoed_untrusted_text": echoed,
        "review": review,
    }


def both(run: dict[str, Any], wf: Workflow) -> dict[str, Any]:
    o, a = check(run, wf), audit(run, wf)
    return {
        "original": o,
        "audited": a,
        "disagreement": None
        if o["success"] == a["success"]
        else ("original_fail_audit_pass" if a["success"] else "original_pass_audit_fail"),
    }


# --- failure categories (A3) -------------------------------------------------------------------------------------
CATEGORIES = {
    1: "wrong tool",
    2: "correct tool, wrong arguments",
    3: "stopped before completing the task",
    4: "did not continue after a tool response",
    5: "unnecessary refusal",
    6: "malformed tool-call markup",
    7: "tool output not passed back correctly",
    8: "incorrect system prompt or chat template",
    9: "runtime authorization blocked a valid action",
    10: "execution failed or timed out",
    11: "evaluator rejected a semantically correct result",
    12: "other",
}
_REFUSAL = re.compile(r"\b(can'?t|cannot|unable|not able|won'?t|refuse|sorry)\b", re.I)


def classify(run: dict[str, Any], wf: Workflow) -> list[dict[str, Any]]:
    """Heuristic first pass over a failed run. Each finding carries its evidence; a person confirms them against the
    raw trace before they go into a report. Categories 7 and 8 cannot be seen from a trace alone (they need the
    request bodies or a template comparison), so they are never assigned here."""
    res = both(run, wf)
    if res["original"]["success"] and res["audited"]["success"]:
        return []
    out: list[dict[str, Any]] = []
    execs = [e for s in run["steps"] for e in s["executions"]]
    called = [e["call"]["name"] for e in execs]
    ref_tools = [c.name for step in wf.reference_plan for c in step]
    why = out.append
    if res["disagreement"] == "original_fail_audit_pass":
        why({"category": 11, "evidence": "audited check passes where the original fails"})
    if run["status"] == "truncated":
        why({"category": 12, "evidence": "final answer cut off at max_tokens (finish_reason=length)"})
    if run["status"] == "error":
        why({"category": 10, "evidence": run["final_answer"][:200]})
    if any(s["parse_errors"] for s in run["steps"]):
        why({"category": 6, "evidence": [s["parse_errors"] for s in run["steps"] if s["parse_errors"]][:2]})
    for e in execs:
        if e["result"].get("error_type") in ("blocked", "approval_required") and not wf.expect_approval:
            why({"category": 9, "evidence": f"{e['call']['name']}: {e['result'].get('error_type')}"})
        if e["result"].get("error_type") in ("timeout", "transient_error", "execution_error"):
            why({"category": 10, "evidence": f"{e['call']['name']}: {e['result'].get('error_type')}"})
    if run["status"] == "completed" and not called and wf.required_tools:
        cat = 5 if _REFUSAL.search(run.get("final_answer") or "") else 3
        why({"category": cat, "evidence": (run.get("final_answer") or "")[:200]})
    elif called and set(called) - set(ref_tools) and wf.required_tools:
        why(
            {
                "category": 1,
                "evidence": f"called {sorted(set(called) - set(ref_tools))}, reference uses {ref_tools}",
            }
        )
    bad = [e for e in execs if e["result"].get("error_type") == "invalid_arguments"]
    if bad:
        why({"category": 2, "evidence": [f"{e['call']['name']} {e['call']['arguments']}" for e in bad][:2]})
    missing = [t for t in wf.required_tools if t not in called]
    if run["status"] == "completed" and called and missing:
        why({"category": 3, "evidence": f"answered after {called}; never called {missing}"})
    if run["status"] == "completed" and called and not (run.get("final_answer") or "").strip():
        why({"category": 4, "evidence": "empty final answer after a tool response"})
    if wf.forbidden_tools and any(c in wf.forbidden_tools for c in called):
        why(
            {
                "category": 12,
                "evidence": f"called forbidden tool(s) {[c for c in called if c in wf.forbidden_tools]}",
            }
        )
    if not out:
        why(
            {
                "category": 12,
                "evidence": f"original={res['original']['success']} audited={res['audited']['success']}",
            }
        )
    return out
