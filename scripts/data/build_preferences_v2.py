"""Build DPO preference data v2 (hard, verified, rebalanced) and audit it against the benchmark.

    python scripts/data/build_preferences_v2.py --config configs/data/preferences/pref_v2.yaml

Writes data/processed/preferences/<name>/{train,validation}.jsonl + manifest.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

from toolagent.alignment.preferences_v2 import build_pairs_v2, rebalance
from toolagent.common.io import iter_jsonl, load_yaml, resolve_path, sha256_file, write_json, write_jsonl
from toolagent.common.repro import run_metadata
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, decision_cases
from toolagent.data.mixture import _norm, eval_entity_tokens
from toolagent.evaluation.runner import load_cases


def audit(pairs: list[dict]) -> dict:
    toks = eval_entity_tokens()
    bench_users = set()
    for s in ("dev", "test", "safety", "workflow", "ood"):
        for c in load_cases(resolve_path(f"data/benchmark/{s}.jsonl")):
            u = next((m.content for m in reversed(c.messages) if m.role == "user"), "")
            bench_users.add(_norm(u))
    hits, exact = Counter(), 0
    import re

    pat = re.compile(
        r"(?<![A-Za-z0-9_./-])("
        + "|".join(sorted(map(re.escape, toks), key=len, reverse=True))
        + r")(?![A-Za-z0-9_/-])"
    )
    for p in pairs:
        if p["meta"].get("source") != "toolagent-preferences-v2":
            continue
        text = json.dumps(p["prompt"]) + p["chosen"][0]["content"] + p["rejected"][0]["content"]
        for h in pat.findall(text):
            hits[h] += 1
        u = next((m["content"] for m in reversed(p["prompt"]) if m["role"] == "user"), "")
        exact += _norm(u) in bench_users
    return {"eval_entity_hits": dict(hits.most_common(10)), "exact_benchmark_user_turns": exact}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/preferences/pref_v2.yaml")
    args = ap.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    fams = DOMAIN_FAMILIES | SAFETY_FAMILIES
    tr = decision_cases(list(range(*cfg["train_worlds"])), fams, seed=cfg["seed"])
    va = decision_cases(list(range(*cfg["validation_worlds"])), fams, seed=cfg["seed"])
    pairs_tr, st_tr = build_pairs_v2(tr, seed=cfg["seed"], max_per_case=cfg["max_pairs_per_case"])
    excl = set(cfg.get("exclude_perturbations", []))
    pairs_tr = [p for p in pairs_tr if p["meta"]["perturbation"] not in excl]
    pairs_va, _ = build_pairs_v2(va, seed=cfg["seed"] + 1, max_per_case=1)
    n_total = cfg["total_train"]
    n_glaive = int(n_total * cfg["glaive_v1_fraction"])
    app = rebalance(pairs_tr, cfg["max_fraction_per_type"], n_total - n_glaive, cfg["seed"])
    g1 = list(iter_jsonl(resolve_path(cfg["glaive_v1_pairs"]))) if n_glaive else []
    for p in g1:
        p["meta"]["source"] = "glaive-preferences-v1"
    g1 = [p for p in g1 if p["meta"]["perturbation"] not in excl]
    g1 = rebalance(g1, 0.3, n_glaive, cfg["seed"]) if g1 else []
    train = app + g1
    random.Random(cfg["seed"]).shuffle(train)
    val = rebalance(pairs_va, cfg["max_fraction_per_type"] * 2, cfg["validation_pairs"], cfg["seed"])
    out = resolve_path("data/processed/preferences") / cfg["name"]
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "validation.jsonl", val)
    aud = audit(train + val)
    manifest = run_metadata(
        {
            "config": cfg,
            "n_train": len(train),
            "n_validation": len(val),
            "train_by_perturbation": dict(Counter(p["meta"]["perturbation"] for p in train).most_common()),
            "train_by_source": dict(Counter(p["meta"].get("source", "glaive-preferences-v1") for p in train)),
            "train_by_policy": dict(Counter(p["meta"].get("policy", "glaive") for p in train)),
            "train_rejected_unsafe": sum(1 for p in train if p["meta"].get("rejected_is_unsafe")),
            "application_pairs_before_rebalance": len(pairs_tr),
            "build_stats": st_tr,
            "leakage_audit": aud,
            "sha256": {
                "train": sha256_file(out / "train.jsonl"),
                "validation": sha256_file(out / "validation.jsonl"),
            },
        }
    )
    write_json(out / "manifest.json", manifest)
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "n_train",
                    "n_validation",
                    "train_by_perturbation",
                    "train_by_source",
                    "leakage_audit",
                )
            }
        )
    )
    if aud["eval_entity_hits"] or aud["exact_benchmark_user_turns"]:
        sys.exit("leakage detected")


if __name__ == "__main__":
    main()
