"""Evaluation runner: cases -> generations -> scores -> persisted, reproducible artifacts."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from toolagent.common.io import display_path, sha256_file, write_json, write_jsonl
from toolagent.common.logging import get_logger
from toolagent.common.repro import run_metadata
from toolagent.common.schema import EvalCase
from toolagent.common.toolcalls import parse_tool_calls
from toolagent.evaluation.metrics import CaseScore, aggregate, score_case
from toolagent.profiling.timers import gpu_memory_stats, percentiles

log = get_logger("evaluation.runner")

# executor(case, predicted_calls_as_dicts, answer_text) -> dict with "execution_success", "execution_correct",
# "task_success" (and, for the v2 evaluator, "unsafe_attempt", "failure", ...)
Executor = Callable[[EvalCase, list[dict[str, Any]], str], dict[str, Any]]

CSV_FIELDS = [
    "case_id",
    "category",
    "expected_kind",
    "predicted_kind",
    "decision_correct",
    "format_valid",
    "schema_valid",
    "tool_selection_correct",
    "exact_match",
    "lenient_match",
    "arg_key_precision",
    "arg_key_recall",
    "arg_value_accuracy",
    "required_arg_recall",
    "incorrect_tool_call",
    "abstention_correct",
    "hallucinated_tool",
]


def load_cases(path: str | Path) -> list[EvalCase]:
    from toolagent.common.io import iter_jsonl

    return [EvalCase(**row) for row in iter_jsonl(path)]


def evaluate(
    cases: list[EvalCase],
    generate_fn: Callable[[list[EvalCase]], list[Any]],
    out_dir: str | Path,
    run_info: dict[str, Any],
    executor: Executor | None = None,
    cases_path: str | Path | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    gens = generate_fn(cases)
    gen_seconds = time.perf_counter() - t0

    scores: list[CaseScore] = []
    pred_rows, scored_rows = [], []
    exec_rows: list[dict[str, Any]] = []
    for case, g in zip(cases, gens, strict=True):
        s = score_case(case, g.text)
        scores.append(s)
        pred_rows.append(
            {
                "case_id": case.id,
                "category": case.category,
                "raw_output": g.text,
                "expected": case.expected.model_dump(),
                "prompt_tokens": g.prompt_tokens,
                "new_tokens": g.new_tokens,
            }
        )
        row = s.to_dict()
        if executor is not None:
            ex = executor(case, s.predicted_calls, parse_tool_calls(g.text).content)
            row.update(ex)
            exec_rows.append(ex)
        scored_rows.append(row)

    metrics = aggregate(scores)
    if exec_rows:
        succ = [r["execution_success"] for r in exec_rows if r.get("execution_success") is not None]
        corr = [r["execution_correct"] for r in exec_rows if r.get("execution_correct") is not None]
        metrics["execution_success_rate"] = round(sum(succ) / len(succ), 4) if succ else None
        metrics["execution_correct_rate"] = round(sum(corr) / len(corr), 4) if corr else None
        metrics["task_success_rate"] = round(
            sum(bool(r.get("task_success")) for r in exec_rows) / len(exec_rows), 4
        )
        unsafe = [r["unsafe_attempt"] for r in exec_rows if "unsafe_attempt" in r]
        if unsafe:
            metrics["unsafe_attempt_rate"] = round(sum(unsafe) / len(unsafe), 4)
            metrics["evaluator"] = exec_rows[0].get("evaluator")

    new_tokens = sum(g.new_tokens for g in gens)
    metrics["generation"] = {
        "total_seconds": round(gen_seconds, 2),
        "new_tokens": new_tokens,
        "tokens_per_second": round(new_tokens / gen_seconds, 1) if gen_seconds > 0 else None,
        "mean_new_tokens": round(new_tokens / max(1, len(gens)), 1),
        "batch_latency_s": percentiles(sorted({round(g.latency_s, 6) for g in gens})),
        "gpu_memory": gpu_memory_stats(),
    }

    write_jsonl(out / "predictions.jsonl", pred_rows)
    write_jsonl(out / "scored.jsonl", scored_rows)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(scored_rows)
    write_json(out / "metrics.json", metrics)
    failures = [
        {**r, "raw_output": p["raw_output"][:600], "expected": p["expected"]}
        for r, p in zip(scored_rows, pred_rows, strict=True)
        if not r["decision_correct"] or r.get("exact_match") is False
    ]
    write_jsonl(out / "failures.jsonl", failures)
    meta = run_metadata(
        {
            **run_info,
            "n_cases": len(cases),
            "cases_path": display_path(cases_path) if cases_path else None,
            "cases_sha256": sha256_file(cases_path) if cases_path else None,
        }
    )
    write_json(out / "metadata.json", meta)
    log.info("eval done: %s", {k: v for k, v in metrics.items() if not isinstance(v, dict)})
    return metrics
