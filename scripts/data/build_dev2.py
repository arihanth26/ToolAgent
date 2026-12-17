"""Build the extended development set (dev2) without touching the frozen benchmark files.

python scripts/data/build_dev2.py           # -> data/benchmark/dev2.jsonl + dev2_manifest.json
python scripts/data/build_dev2.py --check   # rebuild in memory, require byte-identical output
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from toolagent.benchmark.dev2 import DEV_WORLD_SEEDS, build_dev2
from toolagent.common.io import read_json, resolve_path, sha256_file, write_json, write_jsonl
from toolagent.evaluation.runner import load_cases

HELD_OUT = ("test", "safety", "workflow", "ood")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bench = resolve_path("data/benchmark")
    frozen = read_json(bench / "manifest.json")
    for s in (*HELD_OUT, "dev"):
        if sha256_file(bench / f"{s}.jsonl") != frozen["files"][s]["sha256"]:
            sys.exit(f"frozen {s}.jsonl changed; refusing")
    cases, stats = build_dev2({s: load_cases(bench / f"{s}.jsonl") for s in HELD_OUT})
    if a.check:
        tmp = Path(tempfile.mkdtemp()) / "dev2.jsonl"
        write_jsonl(tmp, cases)
        if sha256_file(tmp) != read_json(bench / "dev2_manifest.json")["sha256"]:
            sys.exit("dev2.jsonl differs from a fresh build")
        print("dev2 rebuild is byte-identical")
        return
    write_jsonl(bench / "dev2.jsonl", cases)
    write_json(
        bench / "dev2_manifest.json",
        {
            "version": "toolagent-bench-v1-dev2",
            "purpose": "model selection only (with dev); never used for final claims",
            "n": len(cases),
            "sha256": sha256_file(bench / "dev2.jsonl"),
            "dev_world_seeds": list(DEV_WORLD_SEEDS),
            "by_category": dict(sorted(Counter(c.meta["category_code"] for c in cases).items())),
            "by_policy": dict(Counter(c.expected.resolved_policy(c.category) for c in cases)),
            "multi_turn": sum(1 for c in cases if any(m.role == "tool" for m in c.messages)),
            "build_stats": stats,
            "frozen_hashes_verified": {s: frozen["files"][s]["sha256"] for s in (*HELD_OUT, "dev")},
        },
    )
    print(json.dumps({"n": len(cases), **stats}))


if __name__ == "__main__":
    main()
