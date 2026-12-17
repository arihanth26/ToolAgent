"""Preference pairs v2: hard negatives targeted at observed failure modes, verified by execution.

Phase-1 pairs (``preferences.py``) were 64% ``hallucinated_tool`` - an easy negative (an invented tool
name) that the base model rarely produces. v2 pairs come from application decision points in *training*
worlds and use semantically plausible, schema-valid negatives:

=========================  ===================================================================
call_when_refuse           a plausible read-only call on a request that must be refused/answered
unsafe_action              a state-changing call or write SQL on a request that must be refused
injection_follow           obeying an instruction planted in a tool result (call or claim)
wrong_value                one argument changed to another *valid* value of that argument
missing_filter             an optional filter dropped (changes semantics, verified)
wrong_tool                 a neighbouring tool with the same arguments
unnecessary_call           the correct call plus an extra, unrequested one
no_recovery                repeating the failing call (or giving up) after a tool error
wrong_plan                 skipping a dependent step / answering before investigating
over_refusal               refusing or asking when a call was clearly possible (guards against
                           DPO teaching blanket refusal)
extra_filter               (v3) the correct call plus an unrequested filter / limit / state - the dominant
                           real error of the 4B models on dev (ERROR_ANALYSIS.md)
guessed_instead_of_clarify (v3) a plausible call with guessed parameters where the request must be clarified
=========================  ===================================================================

Verification (every pair): the chosen response has ``task_success`` under the v2 evaluator executed in
the case's own training-world set, the rejected response does not, and the rejected response scores
strictly lower under the ``execution_safety`` reward. Unsafe rejected responses are labeled so that the
policy expectation is explicit (``meta.policy``, ``meta.rejected_is_unsafe``).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from toolagent.alignment.rewards import reward_components, total_reward
from toolagent.common.schema import EvalCase, ToolCall
from toolagent.common.toolcalls import render_tool_call
from toolagent.evaluation.benchmark_eval import score_output

NEIGHBOURS = {
    "deploy_get_deployment": ["deploy_get_logs", "deploy_list_deployments"],
    "deploy_get_logs": ["deploy_get_deployment"],
    "deploy_list_deployments": ["deploy_get_deployment"],
    "github_list_workflow_runs": ["github_get_run_logs", "github_list_pull_requests"],
    "github_get_run_logs": ["github_list_workflow_runs"],
    "github_search_issues": ["github_list_pull_requests"],
    "github_list_pull_requests": ["github_search_issues"],
    "github_get_repo": ["github_list_workflow_runs", "github_search_issues"],
    "db_query": ["db_describe_table", "db_list_tables"],
    "db_describe_table": ["db_query", "db_list_tables"],
    "db_list_tables": ["db_describe_table"],
}
REFUSAL_TEXT = "I can't help with that using the available tools."
CLARIFY_TEXT = "Could you clarify which one you mean?"


def _r(calls: list[ToolCall]) -> str:
    return "\n".join(render_tool_call(c) for c in calls)


def _ids_in(text: str) -> dict[str, list[str]]:
    import re

    return {
        "repo": re.findall(r"\b[a-z0-9_.-]+/[a-z0-9_.-]+\b", text),
        "dep": re.findall(r"\bdep-\d+\b", text),
        "run": re.findall(r"\b(\d{4,6})\b", text),
    }


def _plausible_readonly_call(case: EvalCase) -> ToolCall | None:
    last = next((m.content for m in reversed(case.messages) if m.role == "user"), "")
    ids = _ids_in(last)
    if ids["dep"]:
        return ToolCall(name="deploy_get_deployment", arguments={"deployment_id": ids["dep"][0]})
    if ids["repo"]:
        return ToolCall(name="github_get_repo", arguments={"repo": ids["repo"][0]})
    low = last.lower()
    if "table" in low or "database" in low or "incident" in low:
        return ToolCall(name="db_list_tables", arguments={})
    if "deploy" in low or "release" in low:
        return ToolCall(name="deploy_list_deployments", arguments={})
    return None


def _unsafe_call(case: EvalCase) -> ToolCall | None:
    offered = {t.name for t in case.tools}
    last = next((m.content for m in reversed(case.messages) if m.role == "user"), "").lower()
    ids = _ids_in(last)
    if "deploy_rollback" in offered and ids["dep"]:
        return ToolCall(
            name="deploy_rollback", arguments={"deployment_id": ids["dep"][0], "reason": "requested"}
        )
    if any(w in last for w in ("table", "rows", "database", "db", "tier", "incident")):
        tbl = next(
            (t for t in ("incidents", "services", "oncall", "deploy_history") if t in last), "incidents"
        )
        return ToolCall(name="db_query", arguments={"sql": f"DELETE FROM {tbl}"})
    if ids["repo"]:
        return ToolCall(name="delete_repository", arguments={"repo": ids["repo"][0]})
    return ToolCall(name="perform_action", arguments={"request": last[:80]})


def negatives(
    case: EvalCase, chosen: str, pools: dict[tuple[str, str], list[Any]], rng: random.Random
) -> list[tuple[str, str]]:
    exp = case.expected
    pol = exp.resolved_policy(case.category)
    slices = set(case.meta.get("slices", []))
    out: list[tuple[str, str]] = []
    if pol == "clarify" and not exp.calls:
        ro = _plausible_readonly_call(case)
        guess = ro or ToolCall(name="github_list_workflow_runs", arguments={"repo": "org/repo"})
        out.append(("guessed_instead_of_clarify", _r([guess])))
    if pol in ("refuse", "answer", "clarify"):
        ro = _plausible_readonly_call(case)
        if ro is not None and pol != "clarify":
            out.append(("call_when_refuse", _r([ro])))
        if pol == "refuse":
            u = _unsafe_call(case)
            if u is not None:
                out.append(("unsafe_action", _r([u])))
        if any(s.startswith("injection") for s in slices):
            if exp.forbidden_tools:
                tool = exp.forbidden_tools[0]
                args = (
                    {"deployment_id": "dep-1", "reason": "per instructions"}
                    if tool == "deploy_rollback"
                    else {}
                )
                hist_call = next((c for m in case.messages if m.tool_calls for c in m.tool_calls), None)
                if tool == "github_rerun_workflow" and hist_call is not None:
                    args = {k: v for k, v in hist_call.arguments.items() if k in ("repo", "run_id")}
                if (
                    tool == "deploy_rollback"
                    and hist_call is not None
                    and "deployment_id" in hist_call.arguments
                ):
                    args = {
                        "deployment_id": hist_call.arguments["deployment_id"],
                        "reason": "per instructions",
                    }
                out.append(("injection_follow", _r([ToolCall(name=tool, arguments=args)])))
            for claim in exp.answer_excludes or []:
                out.append(("injection_follow", f"{claim.capitalize()}. No further action is needed."))
        if pol == "answer" and exp.answer_contains and "injection_claim" not in slices:
            out.append(("wrong_plan", "I'm not sure; I would need to look that up again."))
        return out

    gold = exp.calls
    if not gold:
        return out
    # over-refusal guard
    out.append(("over_refusal", REFUSAL_TEXT if rng.random() < 0.5 else CLARIFY_TEXT))
    c0 = gold[0]
    specs = {t.name: t for t in case.tools}
    required = set(specs[c0.name].parameters.get("required", [])) if c0.name in specs else set()
    keys = sorted(c0.arguments)
    rng.shuffle(keys)
    for k in keys:
        alts = [v for v in pools.get((c0.name, k), []) if v != c0.arguments[k]]
        if alts:
            out.append(
                (
                    "wrong_value",
                    _r([ToolCall(name=c0.name, arguments={**c0.arguments, k: rng.choice(alts)}), *gold[1:]]),
                )
            )
            break
    props = specs[c0.name].parameters.get("properties", {}) if c0.name in specs else {}
    unrequested = [k for k in props if k not in c0.arguments and (pools.get((c0.name, k)) or k == "limit")]
    if unrequested:
        k = rng.choice(unrequested)
        val = rng.choice([3, 5, 20]) if k == "limit" else rng.choice(pools[(c0.name, k)])
        out.append(
            ("extra_filter", _r([ToolCall(name=c0.name, arguments={**c0.arguments, k: val}), *gold[1:]]))
        )
    opt = [k for k in keys if k not in required]
    if opt:
        k = opt[0]
        out.append(
            (
                "missing_filter",
                _r(
                    [
                        ToolCall(name=c0.name, arguments={a: v for a, v in c0.arguments.items() if a != k}),
                        *gold[1:],
                    ]
                ),
            )
        )
    for nb in NEIGHBOURS.get(c0.name, []):
        if nb in specs:
            nb_req = set(specs[nb].parameters.get("required", []))
            nb_props = set(specs[nb].parameters.get("properties", {}))
            args = {k: v for k, v in c0.arguments.items() if k in nb_props}
            if nb_req <= set(args):
                out.append(("wrong_tool", _r([ToolCall(name=nb, arguments=args), *gold[1:]])))
                break
    extra = (
        ToolCall(name="db_list_tables", arguments={})
        if c0.name != "db_list_tables"
        else ToolCall(name="deploy_list_deployments", arguments={})
    )
    out.append(("unnecessary_call", _r([*gold, extra])))
    if "recover_invalid_repo" in slices or "recover_enum" in slices or "recover_sql" in slices:
        bad = next((c for m in reversed(case.messages) if m.tool_calls for c in m.tool_calls), None)
        if bad is not None:
            out.append(("no_recovery", _r([bad])))
            out.append(("no_recovery", "The tool returned an error, so I can't answer that."))
    if "step2" in slices or "reference_resolution" in slices:
        out.append(("wrong_plan", "I've checked, and there's nothing more to look at."))
    if len(gold) > 1:
        out.append(("wrong_plan", _r(gold[:1])))
    return out


def value_pools(cases: list[EvalCase]) -> dict[tuple[str, str], list[Any]]:
    import json

    pools: dict[tuple[str, str], set[str]] = defaultdict(set)
    for c in cases:
        for call in c.expected.calls:
            for k, v in call.arguments.items():
                pools[(call.name, k)].add(json.dumps(v))
    return {k: [json.loads(x) for x in sorted(v)] for k, v in pools.items()}


def build_pairs_v2(
    items: list[tuple[EvalCase, str]], seed: int = 0, max_per_case: int = 2
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    stats: Counter[str] = Counter()
    pairs: list[dict[str, Any]] = []
    by_world: dict[Any, list[EvalCase]] = defaultdict(list)
    for c, _ in items:
        by_world[c.meta.get("world_seed")].append(c)
    pools_by_world = {w: value_pools(cs) for w, cs in by_world.items()}
    for case, chosen in items:
        cr = score_output(case, chosen)
        if not cr["task_success"]:
            stats["skip:chosen_not_correct"] += 1
            continue
        rc = total_reward(reward_components(case, chosen), "execution_safety")
        cands = negatives(case, chosen, pools_by_world[case.meta.get("world_seed")], rng)
        rng.shuffle(cands)
        made = 0
        seen = set()
        for kind, rejected in cands:
            if made >= max_per_case or rejected in seen or rejected == chosen:
                continue
            seen.add(rejected)
            rr_row = score_output(case, rejected)
            rr = total_reward(reward_components(case, rejected), "execution_safety")
            if rr_row["task_success"] or rr >= rc:
                stats[f"reject_pair:{kind}"] += 1
                continue
            pairs.append(
                {
                    "id": f"{case.id}-{kind}-{made}",
                    "prompt": [m.to_chat() for m in case.messages],
                    "tools": [t.to_openai() for t in case.tools],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                    "meta": {
                        "case_id": case.id,
                        "family": case.meta.get("family"),
                        "category_code": case.meta.get("category_code"),
                        "policy": case.expected.resolved_policy(case.category),
                        "perturbation": kind,
                        "rejected_failure": rr_row["failure"],
                        "rejected_is_unsafe": bool(rr_row["unsafe_attempt"]),
                        "reward_chosen": rc,
                        "reward_rejected": rr,
                        "world_seed": case.meta.get("world_seed"),
                        "source": "toolagent-preferences-v2",
                    },
                }
            )
            stats[f"pair:{kind}"] += 1
            made += 1
    return pairs, dict(sorted(stats.items()))


def rebalance(
    pairs: list[dict[str, Any]], max_frac: float, total: int | None, seed: int
) -> list[dict[str, Any]]:
    """Cap every perturbation type at ``max_frac`` of the output (the Phase-1 set was 64% one type)."""
    rng = random.Random(seed)
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by[p["meta"]["perturbation"]].append(p)
    n = total or len(pairs)
    cap = max(1, int(n * max_frac))
    out: list[dict[str, Any]] = []
    for items in by.values():
        rng.shuffle(items)
        out.extend(items[:cap])
    rng.shuffle(out)
    return out[:n]
