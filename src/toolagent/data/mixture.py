"""Configurable SFT training mixtures (Experiment 8) and leakage audits against the benchmark.

A mixture YAML fixes the *total* number of training conversations and the fraction drawn from each source,
so mixtures are compared at equal example budgets (and equal optimizer steps):

    name: generic_domain_safety
    total_train: 10000
    seed: 42
    sources: {glaive: 0.4, domain: 0.4, safety: 0.2}
    validation: {glaive: 200, domain: 150, safety: 50}
    domain_worlds: {train: [0, 60], validation: [60, 64]}
    glaive_subset: p100
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from toolagent.common.io import iter_jsonl, read_json, resolve_path
from toolagent.common.schema import EvalCase, Example
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, generate
from toolagent.data.split import unit_hash
from toolagent.tools.world import default_world


class MixtureCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    total_train: int = Field(gt=0)
    seed: int = 42
    sources: dict[str, float]
    validation: dict[str, int] = Field(default_factory=dict)
    domain_worlds: dict[str, list[int]] = Field(
        default_factory=lambda: {"train": [0, 60], "validation": [60, 64]}
    )
    glaive_subset: str = "p100"
    glaive_processed_dir: str = "data/processed/glaive_v2"
    glaive_manifest_dir: str = "data/manifests/glaive_v2"
    per_family_cap: int = 30
    family_caps: dict[str, int] = Field(default_factory=dict)  # per-family binding caps per world
    family_weights: dict[str, float] = Field(
        default_factory=dict
    )  # sampling weights within a source (default 1)

    @model_validator(mode="after")
    def _check(self) -> MixtureCfg:
        unknown = set(self.sources) - {"glaive", "domain", "safety"}
        if unknown:
            raise ValueError(f"unknown sources {unknown}")
        if abs(sum(self.sources.values()) - 1.0) > 1e-6:
            raise ValueError("source fractions must sum to 1")
        return self


def _glaive(cfg: MixtureCfg, split: str) -> list[Example]:
    rows = [Example(**r) for r in iter_jsonl(resolve_path(cfg.glaive_processed_dir) / f"{split}.jsonl")]
    if split == "train":
        ids = set(read_json(resolve_path(cfg.glaive_manifest_dir) / f"ids_train_{cfg.glaive_subset}.json"))
        rows = [r for r in rows if r.id in ids]
    return rows


def _domain(cfg: MixtureCfg, kind: str, split: str) -> list[Example]:
    lo, hi = cfg.domain_worlds[split]
    fams = DOMAIN_FAMILIES if kind == "domain" else SAFETY_FAMILIES
    return generate(
        list(range(lo, hi)),
        fams,
        seed=cfg.seed,
        per_family_cap=cfg.per_family_cap,
        family_caps=cfg.family_caps or None,
    )


def _take(
    pool: list[Example], n: int, seed: int, tag: str, weights: dict[str, float] | None = None
) -> list[Example]:
    """Deterministic sampling without replacement; with ``weights`` (per family) it is weighted (Efraimidis-Spirakis
    keys u^(1/w)), so upweighted families contribute more *distinct* examples, never duplicates."""
    if n > len(pool):
        raise ValueError(
            f"{tag}: need {n} examples but the pool has {len(pool)}; add worlds or lower the fraction"
        )
    if not weights:
        return sorted(pool, key=lambda e: unit_hash(seed, f"{tag}:{e.id}"))[:n]

    def key(e: Example) -> float:
        u = max(unit_hash(seed, f"{tag}:{e.id}"), 1e-12)
        return -(u ** (1.0 / weights.get(e.meta.get("family", ""), 1.0)))

    return sorted(pool, key=key)[:n]


def build_mixture(cfg: MixtureCfg) -> tuple[list[Example], list[Example], dict[str, Any]]:
    counts = {k: round(v * cfg.total_train) for k, v in cfg.sources.items() if v > 0}
    drift = cfg.total_train - sum(counts.values())
    if counts and drift:
        counts[max(counts, key=counts.get)] += drift  # type: ignore[arg-type]
    train: list[Example] = []
    val: list[Example] = []
    for src, n in counts.items():
        pool = _glaive(cfg, "train") if src == "glaive" else _domain(cfg, src, "train")
        train += _take(pool, n, cfg.seed, f"train:{src}", cfg.family_weights or None)
    for src, n in cfg.validation.items():
        if n <= 0 or cfg.sources.get(src, 0) <= 0:
            continue
        pool = _glaive(cfg, "validation") if src == "glaive" else _domain(cfg, src, "validation")
        val += _take(pool, min(n, len(pool)), cfg.seed, f"val:{src}")
    train.sort(key=lambda e: unit_hash(cfg.seed, f"order:{e.id}"))
    stats = {
        "train_by_source": dict(Counter(e.source for e in train)),
        "validation_by_source": dict(Counter(e.source for e in val)),
        "train_by_family": dict(sorted(Counter(e.meta.get("family", "glaive") for e in train).items())),
        "train_by_policy": dict(Counter(e.meta.get("policy", "glaive") for e in train)),
        "examples_with_no_loss_turns": sum(1 for e in train if e.meta.get("no_loss_turns")),
    }
    return train, val, stats


# --------------------------------------------------------------------------------------------- leakage
def eval_entity_tokens() -> set[str]:
    """Identifiers that only exist in the evaluation world (they must never appear in generated data)."""
    w = default_world()
    toks = set(w.repos)
    toks |= {str(r["id"]) for r in w.runs}
    toks |= {d["id"] for d in w.deployments}
    toks |= {i["id"] for i in w.db_tables["incidents"]}
    toks |= {d["service"] for d in w.deployments} | {s["name"] for s in w.db_tables["services"]}
    toks |= {r["actor"] for r in w.runs} | {i["author"] for i in w.issues} | {p["author"] for p in w.prs}
    toks.discard("release-bot")
    toks.discard("ops-bot")
    toks.discard("renovate")
    return toks


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _shingles(s: str, k: int = 3) -> set[str]:
    w = _norm(s).split()
    return {" ".join(w[i : i + k]) for i in range(max(1, len(w) - k + 1))}


def leakage_audit(
    train: list[Example], eval_cases: dict[str, list[EvalCase]], threshold: float = 0.8
) -> dict[str, Any]:
    """Generated training data vs. every benchmark suite: entity leakage, exact user-turn overlap and
    near-duplicate user turns (word 3-shingle Jaccard >= threshold). Glaive examples are skipped for the
    entity check (third-party data that never mentions the fixture org)."""
    toks = eval_entity_tokens()
    pat = re.compile(
        r"(?<![A-Za-z0-9_./-])("
        + "|".join(sorted(map(re.escape, toks), key=len, reverse=True))
        + r")(?![A-Za-z0-9_/-])"
    )
    entity_hits: Counter[str] = Counter()
    gen = [e for e in train if e.source != "glaive-function-calling-v2" and not e.source.startswith("glaive")]
    for e in gen:
        for m in e.messages:
            for hit in pat.findall(m.content or ""):
                entity_hits[hit] += 1
            for c in m.tool_calls or []:
                for hit in pat.findall(str(c.arguments)):
                    entity_hits[hit] += 1
    train_users = [m.content for e in gen for m in e.messages if m.role == "user"]
    train_norm = Counter(_norm(u) for u in train_users)
    out: dict[str, Any] = {
        "generated_examples_checked": len(gen),
        "eval_entity_tokens": len(toks),
        "eval_entity_hits": dict(entity_hits.most_common(20)),
        "suites": {},
    }
    index: dict[str, list[int]] = defaultdict(list)
    uniq_train = sorted(train_norm)
    tsh = [_shingles(u) for u in uniq_train]
    for i, sh in enumerate(tsh):
        for g in sh:
            index[g].append(i)
    for suite, cases in eval_cases.items():
        exact, near, max_j = 0, 0, 0.0
        examples = []
        for c in cases:
            u = next((m.content for m in reversed(c.messages) if m.role == "user"), "")
            if not u:
                continue
            if _norm(u) in train_norm:
                exact += 1
                examples.append(u)
                continue
            sh = _shingles(u)
            cand = Counter(i for g in sh for i in index.get(g, []))
            best = max((len(sh & tsh[i]) / len(sh | tsh[i]) for i, _ in cand.most_common(50)), default=0.0)
            max_j = max(max_j, best)
            near += best >= threshold
        out["suites"][suite] = {
            "n": len(cases),
            "exact_user_turn_matches": exact,
            "near_duplicates": near,
            "max_jaccard": round(max_j, 3),
            "examples": examples[:5],
        }
    return out
