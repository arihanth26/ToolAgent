"""Deterministic, cluster-aware train/validation/test splitting and nested size subsets."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from toolagent.common.schema import Example


def unit_hash(seed: int, key: str) -> float:
    """Map (seed, key) to a stable float in [0, 1)."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_splits(
    examples: Sequence[Example],
    cluster_anchors: Sequence[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    max_heldout_cluster_size: int | None = None,
) -> dict[str, str]:
    """Assign whole near-duplicate clusters to a split by hashing the cluster's anchor id.

    ``cluster_anchors[i]`` is the id of the anchor example of example ``i``'s cluster, so all members of
    a cluster receive the same hash and therefore the same split. Clusters larger than
    ``max_heldout_cluster_size`` (large template families) are forced into train so a single family
    cannot dominate the held-out sets.
    """
    if not 0 <= val_fraction + test_fraction < 1:
        raise ValueError("val_fraction + test_fraction must be in [0, 1)")
    sizes: dict[str, int] = {}
    for a in cluster_anchors:
        sizes[a] = sizes.get(a, 0) + 1
    out: dict[str, str] = {}
    for ex, anchor in zip(examples, cluster_anchors, strict=True):
        u = unit_hash(seed, anchor)
        if max_heldout_cluster_size is not None and sizes[anchor] > max_heldout_cluster_size:
            out[ex.id] = "train"
        elif u < test_fraction:
            out[ex.id] = "test"
        elif u < test_fraction + val_fraction:
            out[ex.id] = "validation"
        else:
            out[ex.id] = "train"
    return out


def nested_subsets(train_ids: Sequence[str], fractions: Sequence[float], seed: int) -> dict[str, list[str]]:
    """Nested subsets (10% ⊂ 25% ⊂ 50% ⊂ 100%) from one fixed hash ordering of training ids."""
    order = sorted(train_ids, key=lambda i: unit_hash(seed + 1, i))
    out: dict[str, list[str]] = {}
    for f in sorted(fractions):
        if not 0 < f <= 1:
            raise ValueError(f"subset fraction must be in (0, 1], got {f}")
        out[f"p{round(f * 100):03d}"] = order[: math.ceil(f * len(order))]
    return out
