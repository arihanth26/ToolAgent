"""Collect finished queue results from the cluster into reports/ (explicitly run; never automatic).

    python cluster/collect_results.py --host <user>@login-ice.pace.gatech.edu [--jobs id ...] [--dry-run]

For every queue job whose completion marker exists on the cluster, rsyncs its run directory (excluding
checkpoints, adapters, optimizer state and large traces) into reports/<kind>/<run>, scrubs absolute
cluster paths to $TA_ROOT, and writes reports/experiments/queue_status.json. Incomplete runs are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from toolagent.cluster.queue import Queue, expand  # noqa: E402

EXCLUDES = [
    "checkpoints/",
    "adapter/",
    ".adapter.tmp/",
    "*.safetensors",
    "*.pt",
    "*.pt.trace.json",
    "optimizer*",
    "*.bin",
]
DEST = {
    "train": "reports/runs",
    "eval": "reports/runs",
    "benchmark": "reports/runs",
    "serving": "reports/serving",
    "analysis": "reports/runs",
    "data": None,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-root", default="scratch/toolagent", help="TA_ROOT relative to the remote home")
    ap.add_argument("--jobs", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    q = Queue(**yaml.safe_load((REPO / "cluster/experiment_queue.yaml").read_text()))
    status = {}
    for j in q.jobs:
        if (
            (args.jobs is not None and j.id not in args.jobs)
            or DEST.get(j.kind) is None
            or "${SELECTED" in j.run_dir
        ):
            continue
        remote = expand(j.run_dir, q.vars, args.remote_root)
        marker = f"{remote}/{j.done_when.file}"
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", args.host, f"cat {marker} 2>/dev/null | head -c 200000"],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or not r.stdout:
            status[j.id] = "not_finished"
            continue
        if j.done_when.status:
            try:
                if json.loads(r.stdout).get("status") != j.done_when.status:
                    status[j.id] = "not_completed"
                    continue
            except json.JSONDecodeError:
                status[j.id] = "unreadable_marker"
                continue
        dest = REPO / DEST[j.kind] / Path(remote).name
        cmd = ["rsync", "-a", *[f"--exclude={e}" for e in EXCLUDES], f"{args.host}:{remote}/", f"{dest}/"]
        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)
            for p in dest.rglob("*.json*"):
                t = p.read_text()
                p.write_text(
                    t.replace(f"/home/hice1/{args.host.split('@')[0]}/{args.remote_root}", "$TA_ROOT")
                )
        status[j.id] = "collected" if not args.dry_run else "would_collect"
    out = REPO / "reports/experiments/queue_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(status, indent=1) + "\n")
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
