"""CPU validation of the continuation data with the REAL tokenizer and chat template (run before requesting a GPU).

    HF_HUB_OFFLINE=1 python scripts/data/validate_continuation_tokenization.py --out <report.json>

Checks, per split: sequence lengths against the training limit, assistant-only masking (no tool result and no
no-loss turn is ever a loss target; every kept assistant decision is), and the decisions that actually reach the loss
after over-length examples are dropped, by category (the continue vs stop proportion that training will really see).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

from toolagent.common.io import iter_jsonl, resolve_path
from toolagent.common.schema import Example
from toolagent.data.formatting import (
    DEFAULT_SYSTEM_PROMPT,
    assistant_char_spans,
    no_loss_turns,
    tokenize_with_assistant_mask,
    with_system,
)
from toolagent.models.config import load_model_config


def check_example(tok: Any, ex: Example, kw: dict[str, Any], max_len: int) -> dict[str, Any]:
    chat = with_system(ex.messages, DEFAULT_SYSTEM_PROMPT)
    skip = no_loss_turns(ex.meta, len(ex.messages), len(chat))
    tools = ex.openai_tools() or None
    t = tokenize_with_assistant_mask(tok, chat, tools, kw, skip)
    text, spans = assistant_char_spans(tok, chat, tools, kw, skip)

    def in_span(pos: int) -> bool:
        return any(a <= pos < b for a, b in spans)

    problems: list[str] = []
    # 1. tool results are never loss targets
    for m in ex.messages:
        if m.role == "tool":
            probe = (m.content or "")[:60]
            at = text.find(probe)
            if at < 0:
                problems.append("tool result text not found in rendered chat")
            elif in_span(at):
                problems.append("tool result inside a loss span")
    # 2. a no-loss assistant call is rendered but excluded: its last argument (the wrong id) must appear in the rendered
    #    chat as an argument and must NOT appear as an argument inside any loss span
    trained_text = "".join(text[x:y] for x, y in spans)
    for i in ex.meta.get("no_loss_turns", []):
        args = ex.messages[i].tool_calls[0].arguments
        k = list(args)[-1]
        probe = f'"{k}": {json.dumps(args[k])}'
        if probe not in text:
            problems.append(f"no-loss call argument {probe!r} not found in rendered chat")
        elif probe in trained_text:
            problems.append(f"no-loss call argument {probe!r} inside a loss span")
    # 3. every other assistant decision is trained
    for d in ex.meta["decisions"]:
        if d["context_only"]:
            continue
        m = ex.messages[d["msg_index"]]
        probe = m.tool_calls[0].name if m.tool_calls else (m.content or "")[:40]
        found = [i for i in _all(text, probe) if in_span(i)]
        if not found:
            problems.append(f"decision {d['msg_index']} ({d['category']}) not trained")
    return {
        "n_tokens": t.n_tokens,
        "n_trainable": t.n_trainable,
        "too_long": t.n_tokens > max_len,
        "problems": problems,
    }


def _all(s: str, sub: str) -> list[int]:
    out, i = [], s.find(sub)
    while i >= 0:
        out.append(i)
        i = s.find(sub, i + 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/continuation")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "holdout"])
    ap.add_argument("--model", default="configs/models/qwen3_4b_instruct_2507.yaml")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    mcfg = load_model_config(a.model)
    tok = AutoTokenizer.from_pretrained(mcfg.hf_id, revision=mcfg.revision)
    report: dict[str, Any] = {"max_len": a.max_len, "tokenizer": tok.name_or_path, "splits": {}}
    bad = 0
    for sp in a.splits:
        exs = [Example(**r) for r in iter_jsonl(resolve_path(a.data) / f"{sp}.jsonl")]
        rows = [check_example(tok, e, mcfg.chat_template_kwargs, a.max_len) for e in exs]
        lens = [r["n_tokens"] for r in rows]
        kept = [(e, r) for e, r in zip(exs, rows, strict=True) if not r["too_long"] and r["n_trainable"] > 0]
        cat: collections.Counter[str] = collections.Counter()
        after = collections.Counter()
        for e, _ in kept:
            for d in e.meta["decisions"]:
                if d["context_only"]:
                    continue
                cat[d["category"]] += 1
                if e.messages[d["msg_index"] - 1].role == "tool":
                    after["continue" if d["kind"] == "call" else "stop"] += 1
        probs = [(e.id, r["problems"]) for e, r in zip(exs, rows, strict=True) if r["problems"]]
        bad += len(probs)
        tt = sum(r["n_trainable"] for _, r in kept)
        tot = sum(r["n_tokens"] for _, r in kept)
        report["splits"][sp] = {
            "n": len(exs),
            "kept": len(kept),
            "too_long": sum(r["too_long"] for r in rows),
            "tokens_p50": int(statistics.median(lens)),
            "tokens_p95": sorted(lens)[int(0.95 * len(lens)) - 1],
            "tokens_max": max(lens),
            "trainable_token_share": round(tt / max(1, tot), 4),
            "kept_tokens_total": tot,
            "kept_trainable_tokens": tt,
            "trained_decisions_by_category": dict(sorted(cat.items())),
            "trained_decisions_after_tool_result": dict(after),
            "masking_problems": len(probs),
            "masking_problem_examples": probs[:5],
        }
        print(
            sp,
            json.dumps({k: v for k, v in report["splits"][sp].items() if k != "masking_problem_examples"}),
            flush=True,
        )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("masking problems:", bad)
    return (
        1
        if bad or (os.environ.get("TA_STRICT_LEN") and any(v["too_long"] for v in report["splits"].values()))
        else 0
    )


if __name__ == "__main__":
    sys.exit(main())
