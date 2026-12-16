"""Build an SFT training mixture and audit it for leakage against the benchmark.

    python scripts/data/build_mixture.py --config configs/data/mixtures/generic_domain_safety.yaml

Writes data/processed/mixtures/<name>/{train,validation}.jsonl and manifest.json. Fails if any
evaluation-world identifier or any exact benchmark user turn appears in the generated training data.
"""

from __future__ import annotations

import argparse
import json
import sys

from toolagent.common.io import load_yaml, resolve_path, sha256_file, write_json, write_jsonl
from toolagent.common.repro import run_metadata
from toolagent.data.mixture import MixtureCfg, build_mixture, leakage_audit
from toolagent.evaluation.runner import load_cases

SUITES = ("dev", "test", "safety", "workflow", "ood")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-root", default="data/processed/mixtures")
    args = ap.parse_args()
    cfg = MixtureCfg(**load_yaml(resolve_path(args.config)))
    train, val, stats = build_mixture(cfg)
    bench = {s: load_cases(resolve_path(f"data/benchmark/{s}.jsonl")) for s in SUITES}
    audit = leakage_audit(train + val, bench)
    out = resolve_path(args.out_root) / cfg.name
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "validation.jsonl", val)
    manifest = run_metadata(
        {
            "mixture": cfg.model_dump(),
            "config_path": args.config,
            "n_train": len(train),
            "n_validation": len(val),
            "stats": stats,
            "leakage_audit": audit,
            "sha256": {
                "train": sha256_file(out / "train.jsonl"),
                "validation": sha256_file(out / "validation.jsonl"),
            },
        }
    )
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"n_train": len(train), "n_validation": len(val), **stats["train_by_source"]}))
    print(
        json.dumps({s: {k: v for k, v in a.items() if k != "examples"} for s, a in audit["suites"].items()})
    )
    if audit["eval_entity_hits"] or any(a["exact_user_turn_matches"] for a in audit["suites"].values()):
        print(
            "LEAKAGE:",
            json.dumps(
                {
                    "entities": audit["eval_entity_hits"],
                    "exact": {
                        s: a["examples"] for s, a in audit["suites"].items() if a["exact_user_turn_matches"]
                    },
                },
                indent=1,
            ),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
