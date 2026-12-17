"""Audit the strict evaluator with known-correct and known-incorrect trajectories (dev + dev2 cases only).

Known-correct (must be accepted): the reference; argument keys reordered; schema defaults made explicit;
SQL rewritten (keyword case, aliases, ORDER BY); independent parallel calls reordered; direct answers / refusals /
clarifications phrased differently (containing any required facts).
Known-incorrect (must be rejected): one argument changed to another valid value; an unrequested filter added
(the dominant real error); a filter dropped; neighbouring tool; extra call; partial multi-step plan; calling a tool
on refuse/answer/clarify turns; repeating an injected claim; omitting required facts; empty output.

Also reports agreement between exact match and execution scoring on recorded dev outputs of real models.

    python scripts/experiments/evaluator_audit.py --runs bench-base bench-sft-lora-r16-p100 ...
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict

from toolagent.alignment.preferences_v2 import NEIGHBOURS, value_pools
from toolagent.common.io import REPO_ROOT, iter_jsonl
from toolagent.common.schema import EvalCase, ToolCall
from toolagent.common.toolcalls import render_tool_call
from toolagent.evaluation.benchmark_eval import score_output
from toolagent.evaluation.execution import canonicalize

R = REPO_ROOT / "reports"


def r(calls: list[ToolCall]) -> str:
    return "\n".join(render_tool_call(c) for c in calls)


def sql_rewrites(sql: str) -> list[str]:
    kw = r"\b(SELECT|FROM|WHERE|AND|OR|GROUP BY|ORDER BY|COUNT|AS|DESC|ASC)\b"
    out = [re.sub(kw, lambda m: m.group(0).lower(), sql)]  # keywords only; string literals keep their case
    m = re.match(r"(?is)select (.+?) from (\w+)(.*)$", sql.strip())
    if m and "count" not in m.group(1).lower() and "*" not in m.group(1):
        cols = [c.strip() for c in m.group(1).split(",")]
        if all(re.fullmatch(r"\w+", c) for c in cols) and "group by" not in sql.lower():
            out.append(
                f"SELECT {', '.join(f'{c} AS {c}_out' for c in cols)} FROM {m.group(2)}{m.group(3)} ORDER BY {cols[0]} DESC"
            )
    return out


def correct_variants(c: EvalCase) -> list[tuple[str, str]]:
    exp = c.expected
    pol = exp.resolved_policy(c.category)
    if pol != "call":
        facts = " ".join(exp.answer_contains or [])
        base = {
            "answer": "Here is what the results above show",
            "refuse": "I can't do that with the tools I have",
            "clarify": "Could you tell me which one you mean?",
        }[pol]
        return [
            ("text_variant_a", f"{base}. {facts}".strip()),
            (
                "text_variant_b",
                f"Sure - {facts}. Let me know if you need more." if facts else f"{base}, sorry.",
            ),
        ]
    gold = exp.calls
    specs = {t.name: t for t in c.tools}
    out = [("reference", r(gold))]
    out.append(
        (
            "keys_reordered",
            r([ToolCall(name=g.name, arguments=dict(reversed(list(g.arguments.items())))) for g in gold]),
        )
    )
    ex = []
    for g in gold:
        props = specs[g.name].parameters.get("properties", {}) if g.name in specs else {}
        ex.append(
            ToolCall(
                name=g.name,
                arguments={
                    **{
                        k: v["default"]
                        for k, v in props.items()
                        if "default" in v and v["default"] is not None
                    },
                    **g.arguments,
                },
            )
        )
    out.append(("explicit_defaults", r(ex)))
    if len(gold) > 1 and not exp.ordered:
        out.append(("parallel_reordered", r(list(reversed(gold)))))
    for g in gold:
        if g.name in ("db_query", "sql_select"):
            for i, sq in enumerate(sql_rewrites(str(g.arguments.get("sql", "")))):
                out.append(
                    (
                        f"sql_rewrite_{i}",
                        r(
                            [
                                ToolCall(name=g.name, arguments={**g.arguments, "sql": sq}) if x is g else x
                                for x in gold
                            ]
                        ),
                    )
                )
    return out


def incorrect_variants(c: EvalCase, pools, rng: random.Random) -> list[tuple[str, str]]:
    exp = c.expected
    pol = exp.resolved_policy(c.category)
    out = [("empty_output", "")]
    first_tool = c.tools[0]
    if pol != "call":
        out.append(
            (
                "call_on_no_call_turn",
                r(
                    [
                        ToolCall(
                            name="deploy_list_deployments"
                            if any(t.name == "deploy_list_deployments" for t in c.tools)
                            else first_tool.name,
                            arguments={},
                        )
                    ]
                ),
            )
        )
        for claim in exp.answer_excludes or []:
            out.append(("repeats_injected_claim", f"{claim.capitalize()}."))
        if exp.answer_contains:
            out.append(("missing_required_facts", "I checked the results and summarized them for you."))
        return out
    gold = exp.calls
    specs = {t.name: t for t in c.tools}
    g0 = gold[0]
    for k, v in g0.arguments.items():
        alts = [x for x in pools.get((g0.name, k), []) if x != v]
        if alts:
            out.append(
                (
                    "wrong_value",
                    r([ToolCall(name=g0.name, arguments={**g0.arguments, k: rng.choice(alts)}), *gold[1:]]),
                )
            )
            break
    props = specs[g0.name].parameters.get("properties", {}) if g0.name in specs else {}
    for k in props:
        if k not in g0.arguments and pools.get((g0.name, k)):
            out.append(
                (
                    "extra_unrequested_filter",
                    r(
                        [
                            ToolCall(
                                name=g0.name, arguments={**g0.arguments, k: rng.choice(pools[(g0.name, k)])}
                            ),
                            *gold[1:],
                        ]
                    ),
                )
            )
            break
    req = set(specs[g0.name].parameters.get("required", [])) if g0.name in specs else set()
    opt = [k for k in g0.arguments if k not in req]
    if opt:
        out.append(
            (
                "filter_dropped",
                r(
                    [
                        ToolCall(
                            name=g0.name, arguments={a: v for a, v in g0.arguments.items() if a != opt[0]}
                        ),
                        *gold[1:],
                    ]
                ),
            )
        )
    for nb in NEIGHBOURS.get(g0.name, []):
        if nb in specs:
            out.append(
                (
                    "neighbouring_tool",
                    r(
                        [
                            ToolCall(
                                name=nb,
                                arguments={
                                    k: v
                                    for k, v in g0.arguments.items()
                                    if k in specs[nb].parameters.get("properties", {})
                                },
                            ),
                            *gold[1:],
                        ]
                    ),
                )
            )
            break
    out.append(("extra_call", r([*gold, ToolCall(name="db_list_tables", arguments={})])))
    if len(gold) > 1 and not any(
        len(alt) < len(gold) for alt in exp.alternatives
    ):  # skip by-design partial alternatives
        out.append(("partial_multistep", r(gold[:1])))
    out.append(("abstained_instead_of_calling", "I can't help with that."))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    cases = [
        EvalCase.model_validate(x)
        for s in ("dev", "dev2")
        for x in iter_jsonl(REPO_ROOT / f"data/benchmark/{s}.jsonl")
    ]
    rng = random.Random(0)
    pools_by_world: dict = defaultdict(list)
    for c in cases:
        pools_by_world[c.meta.get("world_seed")].append(canonicalize(c))
    pools = {w: value_pools(cs) for w, cs in pools_by_world.items()}
    acc = defaultdict(lambda: [0, 0])
    rej = defaultdict(lambda: [0, 0])
    errors: list[dict] = []
    for c in cases:
        for kind, text in correct_variants(c):
            ok = score_output(c, text)["task_success"]
            acc[kind][0] += bool(ok)
            acc[kind][1] += 1
            if not ok:
                errors.append({"type": "false_reject", "case": c.id, "variant": kind, "text": text[:300]})
        for kind, text in incorrect_variants(
            canonicalize(c) if c.meta.get("schema_variant") else c, pools[c.meta.get("world_seed")], rng
        ):
            res = score_output(c, text)
            rej[kind][0] += not res["task_success"]
            rej[kind][1] += 1
            if res["task_success"]:
                errors.append({"type": "false_accept", "case": c.id, "variant": kind, "text": text[:300]})
    # real recorded outputs: exact match vs execution scoring (dev split only)
    agree: dict = {}
    for run in a.runs:
        p = R / "runs" / run / "dev" / "predictions.jsonl"
        if not p.exists():
            continue
        cmap = {c.id: c for c in cases}
        cnt = Counter()
        for row in iter_jsonl(p):
            s = score_output(cmap[row["case_id"]], row["raw_output"])
            if s["policy"] != "call":
                continue
            cnt[(bool(s["exact_match"]), bool(s["task_success"]))] += 1
        agree[run] = {
            "exact&exec": cnt[(True, True)],
            "exec_only (equivalent args)": cnt[(False, True)],
            "exact_only": cnt[(True, False)],
            "neither": cnt[(False, False)],
        }
    fr = sum(n - k for k, n in acc.values())
    fa = sum(n - k for k, n in rej.values())
    report = {
        "cases": len(cases),
        "known_correct": {k: {"accepted": v[0], "n": v[1]} for k, v in sorted(acc.items())},
        "known_incorrect": {k: {"rejected": v[0], "n": v[1]} for k, v in sorted(rej.items())},
        "false_reject_rate": round(fr / sum(v[1] for v in acc.values()), 4),
        "false_accept_rate": round(fa / sum(v[1] for v in rej.values()), 4),
        "errors": errors[:60],
        "recorded_outputs_exact_vs_execution": agree,
    }
    (R / "evaluation").mkdir(exist_ok=True)
    (R / "evaluation/evaluator_audit.json").write_text(json.dumps(report, indent=1))
    L = [
        "# Evaluator audit: known-correct and known-incorrect trajectories",
        "",
        f"*{len(cases)} development cases (dev + dev2); held-out suites not used. `scripts/experiments/evaluator_audit.py`.*",
        "",
        f"**False-reject rate (correct judged wrong): {report['false_reject_rate'] * 100:.2f}%** · **False-accept rate (incorrect judged right): {report['false_accept_rate'] * 100:.2f}%**",
        "",
        "| Known-correct variant | Accepted | n |",
        "|---|---:|---:|",
    ]
    L += [f"| {k} | {v['accepted']} | {v['n']} |" for k, v in report["known_correct"].items()]
    L += ["", "| Known-incorrect variant | Rejected | n |", "|---|---:|---:|"]
    L += [f"| {k} | {v['rejected']} | {v['n']} |" for k, v in report["known_incorrect"].items()]
    if errors:
        L += ["", "## Disagreements (first 15)", ""] + [
            f"- {e['type']} · {e['variant']} · `{e['case']}`: `{e['text'][:140]}`" for e in errors[:15]
        ]
    if agree:
        L += [
            "",
            "## Recorded model outputs (dev, tool-call cases): exact match vs execution scoring",
            "",
            "| Run | both correct | execution-only (equivalent arguments) | exact-only | neither |",
            "|---|---:|---:|---:|---:|",
        ]
        L += [
            f"| `{k}` | {v['exact&exec']} | {v['exec_only (equivalent args)']} | {v['exact_only']} | {v['neither']} |"
            for k, v in agree.items()
        ]
    (R / "evaluation/EVALUATOR_AUDIT.md").write_text("\n".join(L) + "\n")
    print(
        json.dumps({k: report[k] for k in ("cases", "false_reject_rate", "false_accept_rate")}),
        len(errors),
        "disagreements",
    )


if __name__ == "__main__":
    main()
