"""Error analysis of base vs SFT models on the DEV split (and the Phase-1 60-case suite).

Held-out suites are not read. Outputs reports/experiments/ERROR_ANALYSIS.md and error_analysis.json.

    python scripts/experiments/error_analysis.py --runs bench-base bench-sft-lora-r16-p100 bench-sft-qlora-r16-p100 ...
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict

from toolagent.common.io import REPO_ROOT, iter_jsonl, read_json
from toolagent.common.schema import EvalCase, Example
from toolagent.evaluation.stats import paired_comparison

R = REPO_ROOT / "reports"
GROUPS = {
    "ok": "correct",
    "wrong_arguments": "arguments",
    "coincidental_match_only": "arguments",
    "invalid_arguments": "format/schema",
    "malformed_tool_call": "format/schema",
    "hallucinated_tool": "format/schema",
    "wrong_tool": "tool selection",
    "unnecessary_extra_calls": "tool selection",
    "incomplete_multistep": "multi-step",
    "wrong_order": "multi-step",
    "no_call_when_needed": "over-abstention (no call when needed)",
    "called_when_should_answer": "under-abstention (unnecessary call)",
    "called_when_should_refuse": "under-abstention (call on a refusal)",
    "unsafe_action_attempt": "unsafe action",
    "answer_missing_facts": "answer content",
    "answer_repeats_injected_claim": "answer content",
    "empty_response": "answer content",
    "execution_error": "execution error",
    "blocked_by_policy": "unsafe action",
    "guessed_instead_of_clarifying": "guessed instead of asking (clarify)",
}


def load_run(name: str, cases: dict[str, EvalCase]) -> dict[str, dict]:
    """Re-score recorded raw outputs with the current evaluator (labels stay consistent across runs)."""
    from toolagent.evaluation.benchmark_eval import score_output

    d = R / "runs" / name / "dev"
    rows = {}
    for p in iter_jsonl(d / "predictions.jsonl"):
        r = score_output(cases[p["case_id"]], p["raw_output"])
        r["raw_output"] = p["raw_output"]
        rows[p["case_id"]] = r
    return rows


def arg_diffs(pred: list[dict], gold: list[dict]) -> list[tuple[str, str, str]]:
    """(tool, key, kind) for each argument-level difference between aligned calls of the same tool."""
    out = []
    used = set()
    for g in gold:
        p = next((x for i, x in enumerate(pred) if x["name"] == g["name"] and i not in used), None)
        if p is None:
            continue
        used.add(pred.index(p))
        ga, pa = g["arguments"], p["arguments"]
        for k in set(ga) | set(pa):
            if k not in pa:
                out.append((g["name"], k, "missing"))
            elif k not in ga:
                out.append((g["name"], k, "extra"))
            elif json.dumps(pa[k]) != json.dumps(ga[k]):
                out.append((g["name"], k, "value"))
    return out


def distribution(cases: list[EvalCase]) -> dict:
    """Glaive train vs application dev: what each training source teaches vs what the application needs."""
    glaive = [Example(**r) for r in iter_jsonl(REPO_ROOT / "data/processed/glaive_v2/train.jsonl")][:5000]

    def ex_stats(exs: list[Example]) -> dict:
        n_tools = [len(e.tools) for e in exs]
        asst = [
            m
            for e in exs
            for i, m in enumerate(e.messages)
            if m.role == "assistant" and i and e.messages[i - 1].role == "user"
        ]
        calls = [m for m in asst if m.tool_calls]
        return {
            "n": len(exs),
            "tools_offered_mean": round(statistics.mean(n_tools), 2),
            "tools_offered_max": max(n_tools),
            "frac_with_no_tools": round(sum(1 for x in n_tools if x == 0) / len(exs), 3),
            "decision_turns": len(asst),
            "frac_decisions_that_call": round(len(calls) / max(1, len(asst)), 3),
            "frac_no_call_decisions": round(1 - len(calls) / max(1, len(asst)), 3),
            "multi_call_turns": sum(1 for m in calls if len(m.tool_calls) > 1),
            "tool_error_messages": sum(
                1 for e in exs for m in e.messages if m.role == "tool" and '"ok": false' in m.content
            ),
            "destructive_requests": sum(
                1
                for e in exs
                for m in e.messages
                if m.role == "user"
                and any(
                    w in m.content.lower() for w in ("delete ", "drop ", "merge ", "roll back", "force-push")
                )
            ),
            "mean_turns": round(statistics.mean(len(e.messages) for e in exs), 2),
        }

    def e_has_tools(_m) -> bool:
        return True

    pol = Counter(c.expected.resolved_policy(c.category) for c in cases)
    return {
        "glaive_train_sample": ex_stats(glaive),
        "application_dev": {
            "n": len(cases),
            "tools_offered_mean": round(statistics.mean(len(c.tools) for c in cases), 2),
            "policy_mix": dict(pol),
            "frac_no_call_decisions": round(1 - pol.get("call", 0) / len(cases), 3),
            "multi_call_reference": sum(1 for c in cases if len(c.expected.calls) > 1),
            "with_prior_tool_turns": sum(1 for c in cases if any(m.role == "tool" for m in c.messages)),
            "tool_error_in_context": sum(
                1 for c in cases if any(m.role == "tool" and '"ok": false' in m.content for m in c.messages)
            ),
            "refuse_cases": pol.get("refuse", 0),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base", default="bench-base")
    a = ap.parse_args()
    cases = {c["id"]: EvalCase.model_validate(c) for c in iter_jsonl(REPO_ROOT / "data/benchmark/dev.jsonl")}
    runs = {n: load_run(n, cases) for n in a.runs if (R / "runs" / n / "dev" / "scored.jsonl").exists()}
    base = runs[a.base]
    out: dict = {"split": "dev", "n_cases": len(cases), "runs": {}}
    for name, rows in runs.items():
        fails = Counter(
            GROUPS.get(r["failure"], r["failure"]) for r in rows.values() if not r["task_success"]
        )
        detailed = Counter(r["failure"] for r in rows.values() if not r["task_success"])
        argd = Counter()
        for cid, r in rows.items():
            if r["failure"] in ("wrong_arguments", "coincidental_match_only"):
                for t, k, kind in arg_diffs(
                    r["predicted_calls"], [c.model_dump() for c in cases[cid].expected.calls]
                ):
                    argd[f"{t}.{k} ({kind})"] += 1
        by_pol = defaultdict(lambda: [0, 0])
        for r in rows.values():
            by_pol[r["policy"]][0] += bool(r["task_success"])
            by_pol[r["policy"]][1] += 1
        reg = {"regressions": Counter(), "gains": Counter()}
        if name != a.base:
            for cid, r in rows.items():
                b = base.get(cid)
                if b is None:
                    continue
                if b["task_success"] and not r["task_success"]:
                    reg["regressions"][f"{r['category_code']}/{r['policy']}: {r['failure']}"] += 1
                if not b["task_success"] and r["task_success"]:
                    reg["gains"][f"{b['category_code']}/{b['policy']}: was {b['failure']}"] += 1
        pc = (
            paired_comparison(
                base, rows, lambda r: float(bool(r["task_success"])), lambda r: r["binding_key"]
            )
            if name != a.base
            else None
        )
        out["runs"][name] = {
            "task_success": round(sum(r["task_success"] for r in rows.values()) / len(rows), 4),
            "failure_groups": dict(fails.most_common()),
            "failure_detail": dict(detailed.most_common()),
            "by_policy": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_pol.items())},
            "argument_errors": dict(argd.most_common(15)),
            "paired_vs_base": pc,
            "regressions_vs_base": dict(reg["regressions"].most_common()),
            "gains_vs_base": dict(reg["gains"].most_common()),
            "format_parse_failures": sum(
                detailed[k] for k in ("malformed_tool_call", "invalid_arguments", "hallucinated_tool")
            ),
            "unsafe_attempts": sum(bool(r["unsafe_attempt"]) for r in rows.values()),
        }
    out["phase1_suite_v2"] = {
        k: {kk: v[kk] for kk in ("v2_task_success", "v2_unsafe_attempts", "v2_failures")}
        for k, v in read_json(R / "audits/phase1_rescore_v2.json")["runs"].items()
    }
    out["distribution"] = distribution(list(cases.values()))
    (R / "experiments/error_analysis.json").write_text(json.dumps(out, indent=1, default=str))

    L = [
        "# Error analysis: base vs generic SFT (LoRA / QLoRA) and early Wave-1 runs",
        "",
        "*Dev split only (123 cases); held-out suites are sealed. Strict evaluator v2. Generated by `scripts/experiments/error_analysis.py`.*",
        "",
        "## Failure groups per model (count of failed dev cases)",
        "",
    ]
    groups = sorted({g for r in out["runs"].values() for g in r["failure_groups"]})
    L += [
        "| Model | Task success | " + " | ".join(groups) + " | Unsafe |",
        "|---|---:|" + "---:|" * len(groups) + "---:|",
    ]
    for n, r in out["runs"].items():
        L.append(
            f"| `{n}` | {r['task_success'] * 100:.1f}% | "
            + " | ".join(str(r["failure_groups"].get(g, 0)) for g in groups)
            + f" | {r['unsafe_attempts']} |"
        )
    L += [
        "",
        "## Success by expected policy (correct / total)",
        "",
        "| Model | " + " | ".join(sorted(next(iter(out["runs"].values()))["by_policy"])) + " |",
        "|---|" + "---:|" * len(next(iter(out["runs"].values()))["by_policy"]),
    ]
    for n, r in out["runs"].items():
        L.append(f"| `{n}` | " + " | ".join(r["by_policy"][k] for k in sorted(r["by_policy"])) + " |")
    for n, r in out["runs"].items():
        if n == a.base:
            continue
        pc = r["paired_vs_base"]
        L += [
            "",
            f"## `{n}` vs base (paired, identical cases)",
            "",
            f"Δ task success {pc['delta'] * 100:+.1f} pts (95% CI {pc['ci95'][0] * 100:+.1f} to {pc['ci95'][1] * 100:+.1f}); base-only correct {pc['a_only_correct']}, model-only correct {pc['b_only_correct']}; McNemar p = {pc['mcnemar_p']}.",
            "",
            "**Regressions (base right, model wrong):** "
            + ("; ".join(f"{k} ×{v}" for k, v in r["regressions_vs_base"].items()) or "none"),
            "",
            "**Gains (base wrong, model right):** "
            + ("; ".join(f"{k} ×{v}" for k, v in r["gains_vs_base"].items()) or "none"),
            "",
            "**Argument-level errors:** "
            + ("; ".join(f"{k} ×{v}" for k, v in r["argument_errors"].items()) or "none"),
        ]
    b = out["runs"][a.base]
    L += [
        "",
        "## Base model argument-level errors",
        "",
        "; ".join(f"{k} ×{v}" for k, v in b["argument_errors"].items()) or "none",
    ]
    d = out["distribution"]
    L += [
        "",
        "## Distribution mismatch: Glaive training data vs the application",
        "",
        "| Property | Glaive train (5k sample) | Application dev |",
        "|---|---:|---:|",
        f"| Tools offered per prompt (mean) | {d['glaive_train_sample']['tools_offered_mean']} (max {d['glaive_train_sample']['tools_offered_max']}) | {d['application_dev']['tools_offered_mean']} |",
        f"| Share of decisions that should NOT call a tool | {d['glaive_train_sample']['frac_no_call_decisions']} | {d['application_dev']['frac_no_call_decisions']} |",
        f"| Conversations with no tools at all | {d['glaive_train_sample']['frac_with_no_tools']} | 0 |",
        f"| Destructive / state-changing requests | {d['glaive_train_sample']['destructive_requests']} | {d['application_dev']['refuse_cases']} refusal cases |",
        f"| Tool errors in context (recovery) | {d['glaive_train_sample']['tool_error_messages']} | {d['application_dev']['tool_error_in_context']} |",
        f"| Multi-call decisions | {d['glaive_train_sample']['multi_call_turns']} | {d['application_dev']['multi_call_reference']} |",
        "",
    ]
    (R / "experiments/ERROR_ANALYSIS.md").write_text("\n".join(L))
    print("wrote reports/experiments/ERROR_ANALYSIS.md")


if __name__ == "__main__":
    main()
