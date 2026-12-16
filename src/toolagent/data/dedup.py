"""Exact and near-duplicate detection.

* Exact duplicates: identical normalized conversation (tools + all turns) -> keep the first occurrence.
* Near duplicates: MinHash-LSH over word 3-gram shingles of the first user request (+ tool names),
  verified by estimated Jaccard >= threshold. Additionally, examples whose first tool call is
  identical after canonicalization (same tool, same argument values) are linked, since they are
  almost always paraphrases of the same request ("equivalent tool-call templates").

Near-duplicates are *clustered* (union-find) rather than deleted, so that the splitter can keep every
cluster entirely inside one split. That is the leakage guarantee for held-out evaluation.
"""

from __future__ import annotations

import json
import re
import zlib
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from toolagent.common.schema import Example

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MERSENNE_31 = np.uint64((1 << 31) - 1)


def normalize_text(s: str) -> str:
    return " ".join(_WORD_RE.findall(s.lower()))


def shingles(text: str, k: int = 3) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


class MinHasher:
    """Vectorized MinHash with universal hashing modulo the Mersenne prime 2^31-1."""

    def __init__(self, num_perm: int = 128, seed: int = 1234) -> None:
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, int(_MERSENNE_31), size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, int(_MERSENNE_31), size=num_perm, dtype=np.uint64)

    def signature(self, items: set[str]) -> np.ndarray:
        if not items:
            return np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        h = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in items), dtype=np.uint64, count=len(items))
        # a < 2^31 and h < 2^32 so a*h < 2^63: no uint64 overflow.
        vals = (self.a[:, None] * h[None, :] + self.b[:, None]) % _MERSENNE_31
        return vals.min(axis=1)


def estimated_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic: smaller index becomes root
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def exact_key(ex: Example) -> str:
    tools = ",".join(sorted(t.name for t in ex.tools))
    turns = "|".join(
        f"{m.role}:{normalize_text(m.content)}:{json.dumps([c.model_dump() for c in (m.tool_calls or [])], sort_keys=True)}"
        for m in ex.messages
    )
    return f"{tools}#{turns}"


def dedup_exact(examples: Sequence[Example]) -> tuple[list[Example], list[tuple[str, str]]]:
    """Return (kept, [(dropped_id, kept_id)])."""
    seen: dict[str, str] = {}
    kept: list[Example] = []
    dropped: list[tuple[str, str]] = []
    for ex in examples:
        k = exact_key(ex)
        if k in seen:
            dropped.append((ex.id, seen[k]))
        else:
            seen[k] = ex.id
            kept.append(ex)
    return kept, dropped


def near_dup_text(ex: Example) -> str:
    first_user = next((m.content for m in ex.messages if m.role == "user"), "")
    return first_user + " " + " ".join(sorted(t.name for t in ex.tools))


def first_call_key(ex: Example) -> str | None:
    for m in ex.messages:
        if m.role == "assistant" and m.tool_calls:
            c = m.tool_calls[0]
            return json.dumps(
                {"n": c.name, "a": {k: normalize_text(str(v)) for k, v in sorted(c.arguments.items())}},
                sort_keys=True,
            )
    return None


def cluster_near_duplicates(
    examples: Sequence[Example],
    threshold: float = 0.8,
    num_perm: int = 128,
    bands: int = 16,
    seed: int = 1234,
    link_identical_calls: bool = True,
) -> tuple[list[int], dict[str, int]]:
    """Return (cluster_root_index_per_example, stats)."""
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    rows = num_perm // bands
    hasher = MinHasher(num_perm=num_perm, seed=seed)
    sigs = np.stack([hasher.signature(shingles(near_dup_text(ex))) for ex in examples]) if examples else None
    uf = UnionFind(len(examples))
    stats = {"lsh_candidate_pairs": 0, "minhash_links": 0, "identical_call_links": 0}

    if sigs is not None:
        verified: set[tuple[int, int]] = set()
        for b in range(bands):
            buckets: dict[bytes, list[int]] = defaultdict(list)
            band = sigs[:, b * rows : (b + 1) * rows]
            for i in range(len(examples)):
                buckets[band[i].tobytes()].append(i)
            for members in buckets.values():
                if len(members) < 2:
                    continue
                anchor = members[0]
                for j in members[1:]:
                    pair = (anchor, j)
                    if pair in verified:
                        continue
                    verified.add(pair)
                    stats["lsh_candidate_pairs"] += 1
                    if estimated_jaccard(sigs[anchor], sigs[j]) >= threshold:
                        if uf.find(anchor) != uf.find(j):
                            stats["minhash_links"] += 1
                        uf.union(anchor, j)

    if link_identical_calls:
        by_call: dict[str, int] = {}
        for i, ex in enumerate(examples):
            k = first_call_key(ex)
            if k is None:
                continue
            if k in by_call:
                if uf.find(by_call[k]) != uf.find(i):
                    stats["identical_call_links"] += 1
                uf.union(by_call[k], i)
            else:
                by_call[k] = i

    roots = [uf.find(i) for i in range(len(examples))]
    sizes: dict[int, int] = defaultdict(int)
    for r in roots:
        sizes[r] += 1
    stats["n_clusters"] = len(sizes)
    stats["n_multi_member_clusters"] = sum(1 for s in sizes.values() if s > 1)
    stats["largest_cluster"] = max(sizes.values()) if sizes else 0
    return roots, stats
