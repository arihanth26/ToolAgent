"""Merge preference sets (e.g. synthetic pref_v3 + on-policy negatives) into one DPO pairs dir.

    python scripts/data/merge_preferences.py --inputs data/processed/preferences/pref_v3 <onpolicy dir> \
        --fractions 0.5 0.5 --total 8000 --out data/processed/preferences/pref_v3_onpolicy
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from toolagent.common.io import iter_jsonl, write_json, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--fractions", nargs="+", type=float, required=True)
    ap.add_argument("--total", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert len(a.inputs) == len(a.fractions) and abs(sum(a.fractions) - 1) < 1e-6
    rng = random.Random(a.seed)
    train, val = [], []
    for d, f in zip(a.inputs, a.fractions, strict=True):
        rows = list(iter_jsonl(Path(d) / "train.jsonl"))
        rng.shuffle(rows)
        n = round(f * a.total)
        if n > len(rows):
            raise SystemExit(f"{d}: need {n} pairs, have {len(rows)}")
        train += rows[:n]
        val += list(iter_jsonl(Path(d) / "validation.jsonl"))[: max(50, int(400 * f))]
    rng.shuffle(train)
    write_jsonl(Path(a.out) / "train.jsonl", train)
    write_jsonl(Path(a.out) / "validation.jsonl", val)
    write_json(
        Path(a.out) / "manifest.json",
        {
            "inputs": a.inputs,
            "fractions": a.fractions,
            "n_train": len(train),
            "n_validation": len(val),
            "by_perturbation": dict(Counter(p["meta"]["perturbation"] for p in train).most_common()),
        },
    )
    print(len(train), len(val))


if __name__ == "__main__":
    main()
