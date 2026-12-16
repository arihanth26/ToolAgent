"""Copy small result artifacts from the cluster run directory into reports/ and scrub absolute
cluster paths (which embed the user name) to ``$TA_ROOT``.

    python scripts/evaluate/collect_results.py --remote user@login-ice.pace.gatech.edu \
        --item eval/baseline-qwen3-4b-2507:reports/baseline/baseline-qwen3-4b-2507
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from toolagent.common.io import resolve_path

_PATH_RE = re.compile(r"/(?:home/hice1|storage/ice1/\d+/\d+)/[A-Za-z0-9_]+/(?:scratch/)?toolagent")
_TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".txt", ".md"}


def scrub(root: Path) -> int:
    n = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in _TEXT_SUFFIXES:
            text = p.read_text(encoding="utf-8")
            new = _PATH_RE.sub("$TA_ROOT", text)
            if new != text:
                p.write_text(new, encoding="utf-8")
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", required=True, help="ssh host holding $TA_ROOT/runs")
    ap.add_argument("--runs", default="scratch/toolagent/runs", help="runs dir relative to remote home")
    ap.add_argument("--item", action="append", required=True, help="<remote subpath>:<local dir>")
    ap.add_argument(
        "--exclude",
        action="append",
        default=["checkpoints", "adapter", ".adapter.tmp", "*.safetensors", "*.pt.trace.json"],
    )
    args = ap.parse_args()
    for item in args.item:
        src, dst = item.split(":", 1)
        dest = resolve_path(dst)
        dest.mkdir(parents=True, exist_ok=True)
        cmd = [
            "rsync",
            "-az",
            *[f"--exclude={e}" for e in args.exclude],
            f"{args.remote}:{args.runs}/{src}/",
            f"{dest}/",
        ]
        subprocess.run(cmd, check=True)
        print(f"{src} -> {dst}: scrubbed {scrub(dest)} files")


if __name__ == "__main__":
    main()
