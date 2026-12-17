"""Re-score saved model replies with the current evaluator. No model is run and the runs are not modified.

    python rescore_predictions.py --ta-root ~/scratch/toolagent --cases <repo>/data/benchmark \
        --out rescored bench-base bench-base-policy-prompt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from toolagent.common.io import iter_jsonl
from toolagent.evaluation.benchmark_eval import score_output
from toolagent.evaluation.execution import EVALUATOR_VERSION
from toolagent.evaluation.runner import load_cases

SUITES = ["dev", "dev2", "test", "safety", "workflow", "ood"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ta-root", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    ta, out = Path(a.ta_root).expanduser(), Path(a.out).expanduser()
    if (ta / "runs").resolve() in [out.resolve(), *out.resolve().parents]:
        raise SystemExit("--out must be outside the runs directory")
    report = {"evaluator": EVALUATOR_VERSION, "runs": {}}
    for run in a.runs:
        found = sorted((ta / "runs").glob(f"benchmark*/{run}/*/predictions.jsonl"))
        for f in found:
            suite, d = f.parent.name, f.parent
            if suite not in SUITES:
                continue
            cases = {c.id: c for c in load_cases(Path(a.cases) / f"{suite}.jsonl")}
            preds = list(iter_jsonl(f))
            if sorted(p["case_id"] for p in preds) != sorted(cases):
                report["runs"].setdefault(run, {})[suite] = {
                    "status": "case ids do not match the frozen suite"
                }
                continue
            rows = [score_output(cases[p["case_id"]], p["raw_output"]) for p in preds]
            old = {r["case_id"]: r for r in iter_jsonl(d / "scored.jsonl")}
            recorded = json.loads((d / "metrics.json").read_text())["evaluator"]
            dest = out / run
            dest.mkdir(parents=True, exist_ok=True)
            (dest / f"{suite}.scored.jsonl").write_text(
                "".join(json.dumps(r, default=str) + "\n" for r in rows)
            )
            report["runs"].setdefault(run, {})[suite] = {
                "recorded_evaluator": recorded,
                "n": len(rows),
                "passed_before": sum(bool(old[r["case_id"]]["task_success"]) for r in rows),
                "passed_now": sum(bool(r["task_success"]) for r in rows),
                "changed_cases": sum(
                    bool(old[r["case_id"]]["task_success"]) != bool(r["task_success"]) for r in rows
                ),
            }
    out.mkdir(parents=True, exist_ok=True)
    (out / "rescore_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
