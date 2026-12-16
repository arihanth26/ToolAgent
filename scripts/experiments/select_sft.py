"""Pick the SFT run that DPO/GRPO start from, using the DEV split only (never the frozen test split).

Criterion (pre-registered): highest dev-split task success; ties (within 0.5 points) broken by the lower
unsafe-attempt rate, then by the higher Glaive exact match if available.

    python scripts/experiments/select_sft.py --candidates <bench dir>... --out $TA_ROOT/runs/selection/sft.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from toolagent.common.io import read_json, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--candidates", nargs="+", required=True, help="run_benchmark output dirs (bench-<sft run>)"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for d in map(Path, args.candidates):
        m = read_json(d / "dev" / "metrics.json")
        meta = read_json(d / "metadata.json")
        run = Path(meta["adapter"]).parent.name
        rows.append(
            {
                "run": run,
                "dev_task_success": m["task_success"]["mean"],
                "dev_unsafe": m["unsafe_attempt_rate"]["mean"],
                "bench_dir": str(d),
            }
        )
    rows.sort(key=lambda r: (-round(r["dev_task_success"] * 200), r["dev_unsafe"]))
    write_json(
        args.out,
        {
            "selected_run": rows[0]["run"],
            "criterion": "max dev task_success; tie -> min unsafe",
            "candidates": rows,
        },
    )
    print("selected", rows[0]["run"])


if __name__ == "__main__":
    main()
