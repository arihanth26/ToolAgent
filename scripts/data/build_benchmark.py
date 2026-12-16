"""Build and freeze the ToolAgent application benchmark (Phase 2).

    python scripts/data/build_benchmark.py            # writes data/benchmark/*.jsonl + manifest.json
    python scripts/data/build_benchmark.py --check    # rebuild in memory and verify files are identical

The test suite is *frozen*: its SHA-256 is recorded in the manifest and in
configs/evaluation/benchmark.yaml; evaluation refuses a test file whose hash differs.
"""

from __future__ import annotations

import argparse
import json
import sys

from toolagent.benchmark.builder import BENCHMARK_VERSION, SPLIT_SEED, build, summarize
from toolagent.common.io import resolve_path, sha256_file, write_json, write_jsonl

SUITES = ("dev", "test", "safety", "workflow", "ood")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/benchmark")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    suites, stats = build(SPLIT_SEED)
    out = resolve_path(args.out)
    if args.check:
        import tempfile
        from pathlib import Path

        tmp = Path(tempfile.mkdtemp())
        bad = []
        for name in SUITES:
            write_jsonl(tmp / f"{name}.jsonl", suites[name])
            if sha256_file(tmp / f"{name}.jsonl") != sha256_file(out / f"{name}.jsonl"):
                bad.append(name)
        if bad:
            sys.exit(f"benchmark files differ from a fresh build: {bad}")
        print("benchmark rebuild is byte-identical")
        return
    for name in SUITES:
        write_jsonl(out / f"{name}.jsonl", suites[name])
    manifest = {
        "version": BENCHMARK_VERSION,
        "split_seed": SPLIT_SEED,
        "files": {
            name: {
                "path": f"{args.out}/{name}.jsonl",
                "n": len(suites[name]),
                "sha256": sha256_file(out / f"{name}.jsonl"),
            }
            for name in SUITES
        },
        "total_cases": sum(len(suites[n]) for n in SUITES),
        "summary": summarize(suites),
        "checks": {k: (dict(v) if hasattr(v, "items") else v) for k, v in stats.items()},
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps({n: manifest["files"][n]["n"] for n in SUITES}), "total", manifest["total_cases"])


if __name__ == "__main__":
    main()
