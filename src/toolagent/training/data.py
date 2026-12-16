"""Load processed splits and tokenize them with assistant-only loss masks (cached on disk)."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any

from toolagent.common.io import iter_jsonl, read_json, resolve_path, stable_hash
from toolagent.common.logging import get_logger
from toolagent.common.schema import Example
from toolagent.data.formatting import (
    DEFAULT_SYSTEM_PROMPT,
    no_loss_turns,
    tokenize_with_assistant_mask,
    with_system,
)
from toolagent.data.split import unit_hash
from toolagent.training.config import DataCfg

log = get_logger("training.data")


def load_split(cfg: DataCfg, split: str) -> list[Example]:
    if cfg.mixture:
        mpath = resolve_path("data/processed/mixtures") / cfg.mixture / f"{split}.jsonl"
        if not mpath.exists():
            raise FileNotFoundError(
                f"{mpath} missing: run scripts/data/build_mixture.py --config configs/data/mixtures/{cfg.mixture}.yaml"
            )
        rows = [Example(**r) for r in iter_jsonl(mpath)]
        if split == "train" and cfg.max_train_examples:
            rows = sorted(rows, key=lambda e: unit_hash(7, e.id))[: cfg.max_train_examples]
        if split == "validation":
            rows = sorted(rows, key=lambda e: unit_hash(7, e.id))[: cfg.max_eval_examples]
        return rows
    path = resolve_path(cfg.processed_dir) / f"{split}.jsonl"
    rows = [Example(**r) for r in iter_jsonl(path)]
    if split == "train":
        ids = set(read_json(resolve_path(cfg.manifest_dir) / f"ids_train_{cfg.train_subset}.json"))
        rows = [r for r in rows if r.id in ids]
        if cfg.max_train_examples:
            rows = sorted(rows, key=lambda e: unit_hash(7, e.id))[: cfg.max_train_examples]
    elif split == "validation":
        rows = sorted(rows, key=lambda e: unit_hash(7, e.id))[: cfg.max_eval_examples]
    return rows


def tokenize_examples(
    examples: list[Example],
    tokenizer: Any,
    max_seq_len: int,
    template_kwargs: dict[str, Any],
    cache_dir: Path | None,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    key_obj: dict[str, Any] = {
        "ids": [e.id for e in examples],
        "tok": tokenizer.name_or_path,
        "tpl": stable_hash(tokenizer.chat_template or ""),
        "max": max_seq_len,
        "sys": DEFAULT_SYSTEM_PROMPT,
        "kw": template_kwargs,
    }
    no_loss = [[e.id, e.meta["no_loss_turns"]] for e in examples if e.meta.get("no_loss_turns")]
    if no_loss:  # only part of the key when present, so Phase-1 cache keys are unchanged
        key_obj["no_loss"] = no_loss
    key = stable_hash(key_obj)[:16]
    cache = cache_dir / f"tok-{key}.jsonl" if cache_dir else None
    meta_path = cache.with_suffix(".stats.json") if cache else None
    if cache and meta_path and cache.exists() and meta_path.exists():
        stats = json.loads(meta_path.read_text())
        try:
            rows = [json.loads(l) for l in cache.open()]
        except json.JSONDecodeError:
            rows = []
        if len(rows) == stats.get("kept"):
            log.info("loaded %d tokenized rows from cache %s", len(rows), cache)
            return rows, {**stats, "cached": True}
        log.warning("discarding inconsistent tokenization cache %s", cache)

    global _TOK, _KW
    _TOK, _KW = tokenizer, template_kwargs
    n_proc = min(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)), 16)
    if n_proc > 1 and len(examples) >= 500 and sys.platform.startswith("linux"):
        with mp.get_context("fork").Pool(n_proc) as pool:
            results = pool.map(_tokenize_one, examples, chunksize=64)
    else:
        results = [_tokenize_one(ex) for ex in examples]

    rows, stats = [], {"too_long": 0, "no_trainable": 0, "kept": 0, "trainable_tokens": 0, "total_tokens": 0}
    for input_ids, labels, n_train in results:
        if len(input_ids) > max_seq_len:
            stats["too_long"] += 1
            continue
        if n_train == 0:
            stats["no_trainable"] += 1
            continue
        rows.append({"input_ids": input_ids, "labels": labels})
        stats["kept"] += 1
        stats["trainable_tokens"] += n_train
        stats["total_tokens"] += len(input_ids)
    if cache and meta_path:
        cache.parent.mkdir(parents=True, exist_ok=True)
        # unique temp names: concurrent jobs may build the same cache entry
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(cache)
        tmp_meta = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.tmp")
        tmp_meta.write_text(json.dumps(stats))
        tmp_meta.replace(meta_path)
    log.info("tokenized with %d procs: %s", n_proc, stats)
    return rows, stats


_TOK: Any = None
_KW: dict[str, Any] = {}


def _tokenize_one(ex: Example) -> tuple[list[int], list[int], int]:
    chat = with_system(ex.messages, DEFAULT_SYSTEM_PROMPT)
    skip = no_loss_turns(ex.meta, len(ex.messages), len(chat))
    t = tokenize_with_assistant_mask(_TOK, chat, ex.openai_tools() or None, _KW, skip)
    return t.input_ids, t.labels, t.n_trainable
