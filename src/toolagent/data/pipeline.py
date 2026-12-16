"""End-to-end dataset build: download -> normalize -> validate/filter -> dedup -> split -> subsets
-> eval cases -> token-length analysis -> manifests + quality report.

Large outputs (processed JSONL) go to ``paths.processed_dir`` (git-ignored). Small, reviewable
artifacts (manifest, id lists, stats, eval cases) go to ``paths.manifest_dir`` (committed).
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from toolagent.common.io import (
    display_path,
    load_yaml,
    resolve_path,
    sha256_file,
    stable_hash,
    write_json,
    write_jsonl,
)
from toolagent.common.logging import get_logger
from toolagent.common.repro import run_metadata
from toolagent.common.schema import Example
from toolagent.common.toolcalls import schema_is_valid, validate_call
from toolagent.data import glaive
from toolagent.data.dedup import cluster_near_duplicates, dedup_exact
from toolagent.data.eval_cases import decision_points, sample_cases
from toolagent.data.split import assign_splits, nested_subsets, unit_hash

log = get_logger("data.pipeline")


def download(source: dict[str, Any], raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / source["filename"]
    if not dest.exists():
        url = f"https://huggingface.co/datasets/{source['repo_id']}/resolve/{source['revision']}/{source['filename']}"
        log.info("downloading %s", url)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    digest = sha256_file(dest)
    if source.get("sha256") and digest != source["sha256"]:
        raise RuntimeError(f"sha256 mismatch for {dest}: {digest} != {source['sha256']}")
    return dest


def quality_filter(ex: Example, cfg: dict[str, Any]) -> str | None:
    """Return a rejection reason, or None if the example passes."""
    if len(ex.tools) > cfg.get("max_tools", 16):
        return "too_many_tools"
    if len(ex.messages) > cfg.get("max_messages", 24):
        return "too_many_messages"
    for t in ex.tools:
        if not schema_is_valid(t.parameters):
            return "invalid_tool_schema"
    for m in ex.messages:
        for c in m.tool_calls or []:
            errs = validate_call(c, ex.tools)
            if errs:
                return "unknown_tool_called" if errs[0].startswith("unknown_tool") else "call_violates_schema"
    return None


def build(config_path: str | Path, tokenizer: Any | None = None) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_yaml(config_path)
    src, paths = cfg["source"], cfg["paths"]
    processed_dir, manifest_dir = resolve_path(paths["processed_dir"]), resolve_path(paths["manifest_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    raw_path = download(src, resolve_path(paths["raw_dir"]))
    with open(raw_path, encoding="utf-8") as f:
        raw = json.load(f)
    log.info("loaded %d raw records", len(raw))

    funnel: dict[str, int] = {"raw": len(raw)}
    rejects: Counter[str] = Counter()
    examples: list[Example] = []
    for i, rec in enumerate(raw):
        try:
            ex = glaive.convert_record(rec, i, src["revision"])
        except glaive.GlaiveParseError as e:
            rejects[f"parse:{e.reason}"] += 1
            continue
        reason = quality_filter(ex, cfg.get("filters", {}))
        if reason:
            rejects[f"filter:{reason}"] += 1
            continue
        examples.append(ex)
    funnel["after_parse_and_filter"] = len(examples)

    # Down-sample conversations that have no tools at all (generic chat) so they don't dominate.
    frac = cfg.get("filters", {}).get("max_no_tools_fraction")
    if frac is not None:
        with_tools = [e for e in examples if e.tools]
        no_tools = sorted(
            (e for e in examples if not e.tools), key=lambda e: unit_hash(cfg["split"]["seed"], e.id)
        )
        keep_n = int(frac / (1 - frac) * len(with_tools))
        rejects["downsample:no_tools"] += max(0, len(no_tools) - keep_n)
        examples = sorted(with_tools + no_tools[:keep_n], key=lambda e: e.source_index)
    funnel["after_no_tools_downsample"] = len(examples)

    examples, exact_dups = dedup_exact(examples)
    rejects["dedup:exact"] += len(exact_dups)
    funnel["after_exact_dedup"] = len(examples)

    dd = cfg.get("dedup", {})
    roots, cluster_stats = cluster_near_duplicates(
        examples,
        threshold=dd.get("threshold", 0.8),
        num_perm=dd.get("num_perm", 128),
        bands=dd.get("bands", 16),
        seed=dd.get("seed", 1234),
    )

    anchors = [examples[r].id for r in roots]  # cluster identity = id of the cluster's anchor example

    # Optional: cap how many members of one near-dup cluster stay (reduces template redundancy).
    cap = dd.get("max_cluster_members")
    if cap:
        counts: Counter[str] = Counter()
        pairs = []
        for ex, a in zip(examples, anchors, strict=True):
            counts[a] += 1
            if counts[a] <= cap:
                pairs.append((ex, a))
            else:
                rejects["dedup:near_cluster_cap"] += 1
        examples, anchors = [p[0] for p in pairs], [p[1] for p in pairs]
    funnel["after_cluster_cap"] = len(examples)

    # Token lengths (optional; needs the model tokenizer).
    tok_cfg = cfg.get("tokenizer", {})
    lengths: dict[str, int] = {}
    if tokenizer is not None:
        from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, with_system

        max_len = tok_cfg.get("max_seq_len", 2048)
        pairs = []
        for ex, a in zip(examples, anchors, strict=True):
            chat = with_system(ex.messages, DEFAULT_SYSTEM_PROMPT)
            try:
                text = tokenizer.apply_chat_template(chat, tools=ex.openai_tools() or None, tokenize=False)
            except Exception as e:  # template rendering errors are data errors here
                log.warning("template failure %s: %s", ex.id, e)
                rejects["filter:template_error"] += 1
                continue
            n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            lengths[ex.id] = n
            if n > max_len:
                rejects["filter:over_max_seq_len"] += 1
                continue
            ex.meta["n_tokens"] = n
            pairs.append((ex, a))
        examples, anchors = [p[0] for p in pairs], [p[1] for p in pairs]
        funnel["after_length_filter"] = len(examples)
    funnel["final"] = len(examples)

    sp = cfg["split"]
    splits = assign_splits(
        examples,
        anchors,
        sp["val_fraction"],
        sp["test_fraction"],
        sp["seed"],
        max_heldout_cluster_size=sp.get("max_heldout_cluster_size"),
    )
    by_split: dict[str, list[Example]] = {"train": [], "validation": [], "test": []}
    for ex in examples:
        by_split[splits[ex.id]].append(ex)
    subsets = nested_subsets([e.id for e in by_split["train"]], cfg.get("subsets", [1.0]), sp["seed"])

    # Leakage audit: no near-dup cluster spans splits (by construction) + tool overlap stats.
    cluster_split: dict[str, set[str]] = {}
    for ex, a in zip(examples, anchors, strict=True):
        cluster_split.setdefault(a, set()).add(splits[ex.id])
    leaking_clusters = sum(1 for s in cluster_split.values() if len(s) > 1)
    train_tools = {t.name for e in by_split["train"] for t in e.tools}
    test_tools = {t.name for e in by_split["test"] for t in e.tools}

    # Evaluation cases from the held-out test split.
    ev = cfg.get("eval", {})
    all_cases = [c for e in by_split["test"] for c in decision_points(e)]
    eval_cases = sample_cases(
        all_cases, ev.get("n_cases", 500), ev.get("mix", {"tool_call": 1.0}), sp["seed"]
    )

    # Write outputs.
    files: dict[str, dict[str, Any]] = {}
    for name, rows in by_split.items():
        p = processed_dir / f"{name}.jsonl"
        n = write_jsonl(p, rows)
        files[f"{name}.jsonl"] = {"path": display_path(p), "n": n, "sha256": sha256_file(p)}
        write_json(manifest_dir / f"ids_{name}.json", [e.id for e in rows])
    for name, ids in subsets.items():
        write_json(manifest_dir / f"ids_train_{name}.json", ids)
    eval_path = manifest_dir / "eval_cases_test.jsonl"
    write_jsonl(eval_path, eval_cases)

    stats = dataset_stats(by_split, lengths, eval_cases)
    manifest = {
        "dataset": cfg["name"],
        "config": cfg,
        "config_hash": stable_hash(cfg),
        "source": {**src, "raw_sha256": sha256_file(raw_path)},
        "funnel": funnel,
        "rejections": dict(sorted(rejects.items())),
        "near_dup_clustering": cluster_stats,
        "leakage_audit": {
            "clusters_spanning_splits": leaking_clusters,
            "test_tool_names": len(test_tools),
            "test_tool_names_seen_in_train": len(test_tools & train_tools),
        },
        "splits": {k: len(v) for k, v in by_split.items()},
        "subsets": {k: len(v) for k, v in subsets.items()},
        "eval_cases": {
            "n": len(eval_cases),
            "sha256": sha256_file(eval_path),
            "by_category": dict(Counter(c.category for c in eval_cases)),
            "pool_size": len(all_cases),
        },
        "files": files,
        "stats": stats,
        "build_seconds": round(time.time() - t0, 1),
        "run": run_metadata(),
    }
    write_json(manifest_dir / "manifest.json", manifest)
    log.info("built %s: %s", cfg["name"], manifest["splits"])
    return manifest


def _pct(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values)
    return {
        "mean": round(float(a.mean()), 1),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": int(a.max()),
    }


def dataset_stats(
    by_split: dict[str, list[Example]], lengths: dict[str, int], cases: list[Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rows in by_split.items():
        calls_per = [e.meta["n_tool_calls"] for e in rows]
        out[name] = {
            "n": len(rows),
            "with_tools": sum(1 for e in rows if e.tools),
            "with_tool_calls": sum(1 for c in calls_per if c > 0),
            "abstain_only_with_tools": sum(1 for e in rows if e.tools and e.meta["n_tool_calls"] == 0),
            "multi_turn": sum(1 for e in rows if e.meta["n_user_turns"] > 1),
            "tools_per_example": _pct([len(e.tools) for e in rows]),
            "messages_per_example": _pct([len(e.messages) for e in rows]),
            "token_length": _pct([lengths[e.id] for e in rows if e.id in lengths]),
        }
    out["tool_name_top20"] = Counter(t.name for e in by_split["train"] for t in e.tools).most_common(20)
    out["all_lengths_pre_filter"] = _pct(list(lengths.values()))
    return out
