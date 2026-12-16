"""Statistical reporting for benchmark results.

* Cluster bootstrap confidence intervals: resample *clusters* (scenario = binding, or template family),
  not individual cases, because cases derived from the same scenario are not independent.
* Paired comparisons of two models on identical cases: cluster-bootstrap CI of the difference and an
  exact two-sided McNemar test on discordant cases. We report p-values with the number of discordant
  pairs and never call a difference "significant" when the CI includes 0.
* Micro (case-weighted) and macro (category-weighted) averages, per-category and per-slice tables, and
  failure-taxonomy counts.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

Row = dict[str, Any]


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def cluster_bootstrap_ci(
    rows: list[Row],
    value: Callable[[Row], float | None],
    cluster: Callable[[Row], str],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = value(r)
        if v is not None:
            clusters[cluster(r)].append(float(v))
    keys = sorted(clusters)
    if not keys:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_clusters": 0}
    allv = [v for k in keys for v in clusters[k]]
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        tot = cnt = 0.0
        for _ in keys:
            vs = clusters[keys[rng.randrange(len(keys))]]
            tot += sum(vs)
            cnt += len(vs)
        stats.append(tot / cnt)
    stats.sort()
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {
        "mean": round(sum(allv) / len(allv), 4),
        "lo": round(lo, 4),
        "hi": round(hi, 4),
        "n": len(allv),
        "n_clusters": len(keys),
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b (A right, B wrong) vs c (A wrong, B right) discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def paired_comparison(
    a: dict[str, Row],
    b: dict[str, Row],
    value: Callable[[Row], float | None],
    cluster: Callable[[Row], str],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare model B against model A on the case ids both evaluated."""
    ids = sorted(set(a) & set(b))
    diffs: dict[str, list[float]] = defaultdict(list)
    only_a = only_b = both = neither = 0
    for i in ids:
        va, vb = value(a[i]), value(b[i])
        if va is None or vb is None:
            continue
        diffs[cluster(a[i])].append(float(vb) - float(va))
        if va and vb:
            both += 1
        elif va:
            only_a += 1
        elif vb:
            only_b += 1
        else:
            neither += 1
    keys = sorted(diffs)
    flat = [d for k in keys for d in diffs[k]]
    if not flat:
        return {"n": 0}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        tot = cnt = 0.0
        for _ in keys:
            ds = diffs[keys[rng.randrange(len(keys))]]
            tot += sum(ds)
            cnt += len(ds)
        boots.append(tot / cnt)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]
    p = mcnemar_exact(only_a, only_b)
    return {
        "n": len(flat),
        "n_clusters": len(keys),
        "delta": round(sum(flat) / len(flat), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "a_only_correct": only_a,
        "b_only_correct": only_b,
        "both_correct": both,
        "neither_correct": neither,
        "mcnemar_p": round(p, 4),
        "conclusion": _conclusion(lo, hi, p),
    }


def _conclusion(lo: float, hi: float, p: float, alpha: float = 0.05) -> str:
    """Reliable only when the cluster-bootstrap CI excludes 0 AND the exact McNemar test agrees."""
    if lo > 0 or hi < 0:
        direction = "B better" if lo > 0 else "B worse"
        if p < alpha:
            return f"{direction} (CI excludes 0, McNemar p < {alpha})"
        return f"suggestive: {direction.split()[1]} for B (CI excludes 0 but McNemar p >= {alpha}; too few discordant cases)"
    return "no reliable difference (CI includes 0)"


def breakdown(
    rows: list[Row], value: Callable[[Row], float | None], group: Callable[[Row], list[str] | str]
) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = value(r)
        if v is None:
            continue
        g = group(r)
        for k in [g] if isinstance(g, str) else g:
            groups[k].append(float(v))
    return {k: {"n": len(v), "mean": round(sum(v) / len(v), 4)} for k, v in sorted(groups.items())}


def micro_macro(
    rows: list[Row], value: Callable[[Row], float | None], category: Callable[[Row], str]
) -> dict[str, Any]:
    by = breakdown(rows, value, category)
    vals = [float(v) for r in rows if (v := value(r)) is not None]
    return {
        "micro": round(sum(vals) / len(vals), 4) if vals else None,
        "macro": round(_mean([x["mean"] for x in by.values()]) or 0, 4) if by else None,
        "n_categories": len(by),
    }


def taxonomy(rows: list[Row]) -> dict[str, int]:
    return dict(Counter(r.get("failure", "unknown") for r in rows if not r.get("task_success")).most_common())
