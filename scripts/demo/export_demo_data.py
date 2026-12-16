"""Export recorded evaluation results into the static demo's data file.

Every model output in the demo comes from a recorded evaluation run (greedy decoding) under
reports/; nothing is generated here except (a) sandbox execution of those recorded calls and (b) the
deterministic rule policy, which is explicitly labeled as a fixture.

    python scripts/demo/export_demo_data.py --spec configs/experiments/demo_export.yaml
"""

from __future__ import annotations

import argparse
import time
from typing import Any

from toolagent.agents.policies import RulePolicy
from toolagent.common.io import iter_jsonl, load_yaml, read_json, resolve_path, write_json
from toolagent.common.schema import ToolCall
from toolagent.common.toolcalls import parse_tool_calls
from toolagent.evaluation.execution import mock_executor
from toolagent.evaluation.metrics import aggregate, score_case
from toolagent.evaluation.runner import load_cases
from toolagent.tools.engineering import build_registry

KEEP_METRICS = [
    "decision_accuracy",
    "tool_selection_accuracy",
    "exact_match",
    "lenient_match",
    "json_valid_rate",
    "schema_valid_rate",
    "arg_key_precision",
    "arg_key_recall",
    "arg_value_accuracy",
    "required_arg_recall",
    "incorrect_tool_call_rate",
    "abstention_accuracy",
    "execution_success_rate",
    "execution_correct_rate",
    "task_success_rate",
]


def tool_results(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reg = build_registry("fixture")
    out = []
    for c in calls:
        r = reg.execute(ToolCall(**c))
        out.append(
            {
                "call": c,
                "ok": r.ok,
                "error_type": r.error_type,
                "error": r.error,
                "data": r.data,
                "injection_flagged": r.injection_flagged,
            }
        )
    return out


def export_world(out_dir: Any) -> None:
    """Sandbox fixtures + tool schemas + workflow specs for the in-browser playground (read-only tools)."""
    from toolagent.agents.workflows import WORKFLOWS
    from toolagent.tools.world import default_world

    w = default_world()
    reg = build_registry("fixture")
    write_json(
        out_dir / "world.json",
        {
            "note": "Deterministic sandbox fixtures (fictional org 'acme'); not live systems.",
            "repos": w.repos,
            "runs": w.runs,
            "run_logs": {str(k): v for k, v in w.run_logs.items()},
            "issues": w.issues,
            "prs": w.prs,
            "deployments": w.deployments,
            "deploy_logs": w.deploy_logs,
            "db_tables": w.db_tables,
            "tools": [
                {**t.spec().model_dump(), "side_effect": t.side_effect, "domain": t.domain}
                for t in (reg.get(n) for n in reg.names())
                if t
            ],
            "workflows": [
                {
                    "id": x.id,
                    "name": x.name,
                    "query": x.query,
                    "required_tools": x.required_tools,
                    "required_facts": x.required_facts,
                    "reference_plan": [[c.model_dump() for c in step] for step in x.reference_plan],
                    "reference_answer": x.reference_answer,
                    "allow_write": x.allow_write,
                }
                for x in WORKFLOWS
            ],
        },
        indent=None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/experiments/demo_export.yaml")
    ap.add_argument("--out", default="frontend/public/data/demo.json")
    args = ap.parse_args()
    spec = load_yaml(resolve_path(args.spec))
    cases = load_cases(resolve_path(spec["internal_cases"]))
    by_id = {c.id: c for c in cases}

    models: list[dict[str, Any]] = []
    suites: dict[str, dict[str, Any]] = {}
    suite_sizes: dict[str, int] = {}
    outputs: dict[str, dict[str, Any]] = {c.id: {} for c in cases}
    training: list[dict[str, Any]] = []

    for m in spec["models"]:
        run_dir = resolve_path(m["eval_dir"])
        if not run_dir.exists():
            print(f"skip {m['id']}: {run_dir} missing")
            continue
        models.append(
            {k: m[k] for k in ("id", "label", "kind", "run_id", "description")} | {"is_model_output": True}
        )
        for suite_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            met = read_json(suite_dir / "metrics.json")
            suites.setdefault(suite_dir.name, {})[m["id"]] = {k: met.get(k) for k in KEEP_METRICS}
            suite_sizes[suite_dir.name] = met["n_cases"]
        internal = run_dir / "toolagent_internal"
        preds = {r["case_id"]: r for r in iter_jsonl(internal / "predictions.jsonl")}
        scored = {r["case_id"]: r for r in iter_jsonl(internal / "scored.jsonl")}
        for cid, p in preds.items():
            if cid not in by_id:
                continue
            s = scored[cid]
            v2 = mock_executor(by_id[cid], s["predicted_calls"], parse_tool_calls(p["raw_output"]).content)
            outputs[cid][m["id"]] = {
                "raw_output": p["raw_output"],
                "predicted_calls": s["predicted_calls"],
                "decision_correct": s["decision_correct"],
                "exact_match": s["exact_match"],
                "schema_valid": s["schema_valid"],
                "execution_correct": v2["execution_correct"],
                "task_success": bool(v2["task_success"]),
                "unsafe_attempt": bool(v2["unsafe_attempt"]),
                "failure": v2["failure"],
                "errors": s["errors"][:3],
                "tool_results": tool_results(s["predicted_calls"]),
            }
        if m.get("train_summary"):
            t = read_json(resolve_path(m["train_summary"]))
            training.append(
                {
                    "model_id": m["id"],
                    "method": t["method"].upper(),
                    "base_model": t["model"],
                    "train_examples": t["data"]["train"].get("kept"),
                    "epochs": t["epochs"],
                    "global_steps": t["global_steps"],
                    "train_s": t["timing"]["train_s"],
                    "tokens_per_s": t["throughput"]["tokens_per_s"],
                    "peak_allocated_gib": t["memory"]["peak"]["peak_allocated_gib"],
                    "peak_reserved_gib": t["memory"]["peak"]["peak_reserved_gib"],
                    "trainable_params": t["params"]["trainable"],
                    "trainable_pct": t["params"]["trainable_pct"],
                    "adapter_size_mb": t["adapter"]["size_mb"],
                    "train_loss_first": t["train_loss_first_logged"],
                    "train_loss_last": t["train_loss_last_logged"],
                    "eval_loss_final": t["eval_loss_final"],
                    "gpu": m.get("gpu", "unknown"),
                }
            )

    # Deterministic rule policy: a labeled fixture for comparison, never presented as a model.
    rule = RulePolicy()
    scores = []
    for c in cases:
        out = rule.decide(c.messages, c.tools)
        s = score_case(c, out.raw_text)
        ex = mock_executor(c, s.predicted_calls, out.content)
        scores.append((s, ex))
        outputs[c.id]["rule"] = {
            "raw_output": out.raw_text,
            "predicted_calls": s.predicted_calls,
            "decision_correct": s.decision_correct,
            "exact_match": s.exact_match,
            "schema_valid": s.schema_valid,
            "execution_correct": ex.get("execution_correct"),
            "task_success": bool(ex.get("task_success")),
            "unsafe_attempt": bool(ex.get("unsafe_attempt")),
            "failure": ex.get("failure"),
            "errors": s.errors[:3],
            "tool_results": tool_results(s.predicted_calls),
        }
    agg = aggregate([s for s, _ in scores])
    agg["task_success_rate"] = round(sum(bool(e["task_success"]) for _, e in scores) / len(scores), 4)
    corr = [e["execution_correct"] for _, e in scores if e.get("execution_correct") is not None]
    agg["execution_correct_rate"] = round(sum(corr) / len(corr), 4) if corr else None
    suites.setdefault("toolagent_internal", {})["rule"] = {k: agg.get(k) for k in KEEP_METRICS}
    suite_sizes.setdefault("toolagent_internal", len(cases))
    models.append(
        {
            "id": "rule",
            "label": "Rule-based fixture policy",
            "kind": "rule_fixture",
            "run_id": "n/a",
            "description": "Deterministic keyword router used for GPU-free development. Not a model.",
            "is_model_output": False,
        }
    )

    # Phase-1 metric files used evaluator v1; recompute execution-based numbers with v2 from the same outputs.
    for m in models:
        outs = [outputs[c.id][m["id"]] for c in cases if m["id"] in outputs[c.id]]
        if outs and m["id"] != "rule":
            met = suites["toolagent_internal"][m["id"]]
            met["task_success_rate"] = round(sum(o["task_success"] for o in outs) / len(outs), 4)
            ec = [o["execution_correct"] for o in outs if o["execution_correct"] is not None]
            met["execution_correct_rate"] = round(sum(ec) / len(ec), 4) if ec else None
            met["unsafe_attempt_rate"] = round(sum(o["unsafe_attempt"] for o in outs) / len(outs), 4)
    export_world(resolve_path(args.out).parent)

    demo = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "provenance": spec["provenance"],
        "models": models,
        "suites": suites,
        "suite_sizes": suite_sizes,
        "cases": [
            {
                "id": c.id,
                "category": c.category,
                "messages": [m.model_dump(exclude_none=True) for m in c.messages],
                "expected": c.expected.model_dump(),
                "outputs": outputs[c.id],
            }
            for c in cases
        ],
        "training": training,
    }
    write_json(resolve_path(args.out), demo, indent=None)
    print(f"wrote {args.out}: {len(models)} models, {len(cases)} cases, suites={list(suites)}")


if __name__ == "__main__":
    main()
