"""Re-score recorded benchmark outputs with the current evaluator (CPU; no generation).

    python scripts/evaluate/rescore_benchmark.py --root $TA_ROOT/runs/benchmark [--runs bench-a bench-b]

Rewrites <run>/<suite>/{scored.jsonl,metrics.json} from <run>/<suite>/predictions.jsonl and records the evaluator
version; the original metrics are kept as metrics.<old-version>.json. Applied uniformly to every run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from toolagent.common.io import iter_jsonl, read_json, resolve_path, write_json, write_jsonl
from toolagent.evaluation.benchmark_eval import score_output, suite_metrics
from toolagent.evaluation.execution import EVALUATOR_VERSION
from toolagent.evaluation.runner import load_cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", nargs="*", default=None)
    a = ap.parse_args()
    bench = resolve_path("data/benchmark")
    cases = {
        s: {c.id: c for c in load_cases(bench / f"{s}.jsonl")}
        for s in ("dev", "dev2", "test", "safety", "workflow", "ood")
        if (bench / f"{s}.jsonl").exists()
    }
    for run in sorted(Path(a.root).iterdir()):
        if a.runs and run.name not in a.runs:
            continue
        for sd in sorted(p for p in run.iterdir() if p.is_dir() and p.name in cases):
            pf = sd / "predictions.jsonl"
            if not pf.exists():
                continue
            old = read_json(sd / "metrics.json") if (sd / "metrics.json").exists() else {}
            if old.get("evaluator") == EVALUATOR_VERSION:
                continue
            rows = [score_output(cases[sd.name][p["case_id"]], p["raw_output"]) for p in iter_jsonl(pf)]
            if old:
                write_json(sd / f"metrics.{old.get('evaluator', 'old')}.json", old)
            m = suite_metrics(rows)
            m["rescored_from"] = old.get("evaluator")
            write_jsonl(sd / "scored.jsonl", rows)
            write_json(sd / "metrics.json", m)
            print(
                json.dumps(
                    {"run": run.name, "suite": sd.name, "from": old.get("evaluator"), "to": EVALUATOR_VERSION}
                )
            )


if __name__ == "__main__":
    main()
