"""Build verified DPO preference pairs from the *train* split only (never from held-out data).

python scripts/data/build_preferences.py --config configs/datasets/glaive_v2.yaml --max-cases 8000
"""

from __future__ import annotations

import argparse
from collections import Counter

from toolagent.alignment.preferences import build_pairs
from toolagent.common.io import (
    display_path,
    iter_jsonl,
    load_yaml,
    resolve_path,
    sha256_file,
    write_json,
    write_jsonl,
)
from toolagent.common.schema import Example
from toolagent.data.eval_cases import decision_points
from toolagent.data.split import unit_hash


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/glaive_v2.yaml")
    ap.add_argument("--max-cases", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    train = [Example(**r) for r in iter_jsonl(resolve_path(cfg["paths"]["processed_dir"]) / "train.jsonl")]
    cases, answers = [], {}
    for ex in train:
        for c in decision_points(ex):
            cases.append(c)
            if c.expected.kind == "no_tool":
                answers[c.id] = ex.messages[c.meta["turn_index"]].content
    cases = sorted(cases, key=lambda c: unit_hash(args.seed, c.id))[: args.max_cases]
    pairs, stats = build_pairs(cases, answers, seed=args.seed)
    out = resolve_path(cfg["paths"]["processed_dir"]) / "preferences_train.jsonl"
    write_jsonl(out, pairs)
    manifest = {
        "source_split": "train",
        "n_cases_considered": len(cases),
        "n_pairs": len(pairs),
        "seed": args.seed,
        "by_perturbation": dict(Counter(p["meta"]["perturbation"] for p in pairs)),
        "by_category": dict(Counter(p["meta"]["category"] for p in pairs)),
        "build_stats": stats,
        "path": display_path(out),
        "sha256": sha256_file(out),
    }
    write_json(resolve_path(cfg["paths"]["manifest_dir"]) / "preferences_manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
