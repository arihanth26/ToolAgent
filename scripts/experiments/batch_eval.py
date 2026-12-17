"""Evaluate many adapters on given benchmark suites in ONE job (amortizes queueing; idempotent per entry).

    python scripts/experiments/batch_eval.py --entries cluster/waves/wave2a_dev2_entries.yaml --suites dev2 \
        --out $TA_ROOT/runs/benchmark_dev2

entries: [{run_id: bench-w1-lora-r16-..., adapter: ${TA_ROOT}/runs/sft/<run>/adapter, model: <cfg>, q4: false,
system_prompt: default}, ...]; an entry is skipped when <out>/<run_id>/metadata.json exists or its adapter's
training did not complete.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", required=True)
    ap.add_argument("--suites", nargs="+", default=["dev2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    entries = yaml.safe_load((REPO / a.entries).read_text())
    failed = []
    for i, e in enumerate(entries):
        if i % a.num_shards != a.shard:
            continue
        if (Path(a.out) / e["run_id"] / "metadata.json").exists():
            print("[batch] done already:", e["run_id"])
            continue
        cmd = [
            sys.executable,
            "scripts/evaluate/run_benchmark.py",
            "--policy",
            "hf",
            "--model",
            e.get("model", "configs/models/qwen3_4b_instruct_2507.yaml"),
            "--suites",
            *a.suites,
            "--run-id",
            e["run_id"],
            "--out",
            a.out,
            "--system-prompt",
            e.get("system_prompt", "default"),
        ]
        if e.get("adapter"):
            ad = os.path.expandvars(e["adapter"])
            summ = Path(ad).parent / "summary.json"
            if not summ.exists() or json.loads(summ.read_text()).get("status") != "completed":
                print("[batch] skip (adapter not completed):", e["run_id"])
                continue
            cmd += ["--adapter", ad]
        if e.get("q4"):
            cmd.append("--load-in-4bit")
        print("[batch] $", " ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd=REPO).returncode != 0:
            failed.append(e["run_id"])
    if failed:
        sys.exit(f"failed: {failed}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"shard{a.shard}.done").write_text("ok\n")  # queue completion marker


if __name__ == "__main__":
    main()
