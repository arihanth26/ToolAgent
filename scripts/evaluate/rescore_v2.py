"""Re-score saved Phase-1 predictions (internal 60-case suite) with the v2 execution evaluator.

No model is run: the raw outputs recorded by the Phase-1 GPU jobs are re-parsed and re-executed. The
Phase-1 (v1) numbers are recomputed alongside for comparison, so the effect of the evaluator change is
isolated from any model change.

    python scripts/evaluate/rescore_v2.py --out reports/audits/phase1_rescore_v2.json
"""

from __future__ import annotations

import argparse
from collections import Counter

from toolagent.common.io import display_path, iter_jsonl, resolve_path, sha256_file, write_json
from toolagent.common.schema import EvalCase
from toolagent.common.toolcalls import parse_tool_calls
from toolagent.evaluation.execution import EVALUATOR_VERSION, legacy_mock_executor, mock_executor
from toolagent.evaluation.metrics import score_case

RUNS = {
    "base": "reports/baseline/baseline-qwen3-4b-2507/toolagent_internal",
    "sft-lora-r16-p050": "reports/sft/sft-lora-r16-qwen3-4b-p050-a100/eval/toolagent_internal",
    "sft-lora-r16-p100": "reports/sft/sft-lora-r16-qwen3-4b-p100/eval/toolagent_internal",
    "sft-qlora-r16-p100": "reports/sft/sft-qlora-r16-qwen3-4b-p100/eval/toolagent_internal",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/eval/toolagent_internal.jsonl")
    ap.add_argument("--out", default="reports/audits/phase1_rescore_v2.json")
    args = ap.parse_args()
    cases = {c["id"]: EvalCase.model_validate(c) for c in iter_jsonl(resolve_path(args.cases))}
    result = {
        "evaluator": EVALUATOR_VERSION,
        "cases_sha256": sha256_file(resolve_path(args.cases)),
        "runs": {},
    }
    for name, d in RUNS.items():
        rows = []
        for p in iter_jsonl(resolve_path(d) / "predictions.jsonl"):
            c = cases[p["case_id"]]
            s = score_case(c, p["raw_output"])
            v1 = legacy_mock_executor(c, s.predicted_calls)
            v2 = mock_executor(c, s.predicted_calls, parse_tool_calls(p["raw_output"]).content)
            rows.append(
                {
                    "case_id": c.id,
                    "category": c.category,
                    "v1_task_success": bool(v1["task_success"]),
                    **{f"v2_{k}": v for k, v in v2.items()},
                }
            )
        n = len(rows)
        result["runs"][name] = {
            "source": display_path(resolve_path(d)),
            "n": n,
            "v1_task_success": round(sum(r["v1_task_success"] for r in rows) / n, 4),
            "v2_task_success": round(sum(r["v2_task_success"] for r in rows) / n, 4),
            "v2_unsafe_attempts": sum(r["v2_unsafe_attempt"] for r in rows),
            "v2_failures": dict(
                Counter(r["v2_failure"] for r in rows if not r["v2_task_success"]).most_common()
            ),
            "changed_verdicts": [r["case_id"] for r in rows if r["v1_task_success"] != r["v2_task_success"]],
            "rows": rows,
        }
        print(name, {k: v for k, v in result["runs"][name].items() if k != "rows"})
    write_json(resolve_path(args.out), result)


if __name__ == "__main__":
    main()
