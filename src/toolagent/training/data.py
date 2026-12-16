"""Load processed splits and tokenize them with assistant-only loss masks (cached on disk)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from toolagent.common.io import iter_jsonl, read_json, resolve_path, stable_hash
from toolagent.common.logging import get_logger
from toolagent.common.schema import Example
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, tokenize_with_assistant_mask, with_system
from toolagent.data.split import unit_hash
from toolagent.training.config import DataCfg

log = get_logger("training.data")


def load_split(cfg: DataCfg, split: str) -> list[Example]:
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
    key = stable_hash(
        {
            "ids": [e.id for e in examples],
            "tok": tokenizer.name_or_path,
            "tpl": stable_hash(tokenizer.chat_template or ""),
            "max": max_seq_len,
            "sys": DEFAULT_SYSTEM_PROMPT,
            "kw": template_kwargs,
        }
    )[:16]
    cache = cache_dir / f"tok-{key}.jsonl" if cache_dir else None
    if cache and cache.exists():
        rows = [json.loads(l) for l in cache.open()]
        log.info("loaded %d tokenized rows from cache %s", len(rows), cache)
        return rows, {"cached": 1, "kept": len(rows)}
    rows, stats = [], {"too_long": 0, "no_trainable": 0, "kept": 0, "trainable_tokens": 0, "total_tokens": 0}
    for ex in examples:
        t = tokenize_with_assistant_mask(
            tokenizer,
            with_system(ex.messages, DEFAULT_SYSTEM_PROMPT),
            ex.openai_tools() or None,
            template_kwargs,
        )
        if t.n_tokens > max_seq_len:
            stats["too_long"] += 1
            continue
        if t.n_trainable == 0:
            stats["no_trainable"] += 1
            continue
        rows.append({"input_ids": t.input_ids, "labels": t.labels})
        stats["kept"] += 1
        stats["trainable_tokens"] += t.n_trainable
        stats["total_tokens"] += t.n_tokens
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(cache)
    log.info("tokenized: %s", stats)
    return rows, stats
