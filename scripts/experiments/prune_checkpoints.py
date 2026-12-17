"""After promotion: keep checkpoints only for the listed runs (best candidate per research family); delete the rest.

    python scripts/experiments/prune_checkpoints.py --keep w1-lora-r16-generic-domain-safety w1-qlora-r16-... [--dry-run]

Adapters, configs, summaries and metrics are never touched.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

RUNS = Path(os.environ.get("TOOLAGENT_RUNS", "runs"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for ck in sorted((RUNS / "sft").glob("*/checkpoints")):
        run = ck.parent.name
        if run in a.keep:
            print("keep ", ck)
            continue
        print(("would delete " if a.dry_run else "delete ") + str(ck))
        if not a.dry_run:
            shutil.rmtree(ck)


if __name__ == "__main__":
    main()
