"""Evaluate a served model on the held-out multi-step scenarios (Phase 3B).

    heldout_eval.py agent     --model sft --split holdout --out agent-sft.jsonl      # primary: whole-workflow completion
    heldout_eval.py decisions --model sft --split holdout --out dec-sft.jsonl        # diagnostic: one decision at a time

Both read ``data/processed/continuation/eval_<split>.jsonl`` (and, for ``decisions``, ``<split>.jsonl`` for the gold
histories). Decoding is greedy (temperature 0) and identical for every model; a scenario is run once per model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from toolagent.agents.heldout import (
    agent_registry,
    check_record,
    classify_failure,
    fabricated_ids_in_run,
    score_decision,
)
from toolagent.agents.policies import OpenAICompatiblePolicy
from toolagent.agents.runtime import Agent
from toolagent.common.io import iter_jsonl, resolve_path
from toolagent.common.schema import Example
from toolagent.data.formatting import SYSTEM_PROMPT_VARIANTS

MAX_STEPS = 8


def load_records(a: argparse.Namespace) -> list[dict[str, Any]]:
    recs = list(iter_jsonl(resolve_path(a.data) / f"eval_{a.split}.jsonl"))
    if a.limit:
        recs = recs[: a.limit]
    return recs


def policy(a: argparse.Namespace) -> OpenAICompatiblePolicy:
    return OpenAICompatiblePolicy(
        a.url,
        a.model,
        max_tokens=a.max_tokens,
        system_prompt=SYSTEM_PROMPT_VARIANTS[a.variant],
        timeout=120.0,
    )


def run_agent(a: argparse.Namespace) -> None:
    recs = load_records(a)

    def one(rec: dict[str, Any]) -> dict[str, Any]:
        try:
            run = Agent(policy(a), agent_registry(rec), max_steps=MAX_STEPS).run(rec["query"]).to_dict()
        except Exception as e:  # recorded, never silently dropped
            return {"id": rec["id"], "family": rec["family"], "error": f"{type(e).__name__}: {e}"[:300]}
        g = check_record(run, rec)
        return {
            "id": rec["id"],
            "family": rec["family"],
            "kind": rec["kind"],
            "world_seed": rec["world_seed"],
            "slices": rec["slices"],
            "model": a.model,
            "grade": g,
            "failure_tags": classify_failure(run, rec, g),
            "fabricated_ids": fabricated_ids_in_run(run),
            "run": run,
        }

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(one, recs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    ok = sum(1 for r in rows if r.get("grade", {}).get("success"))
    err = sum(1 for r in rows if "error" in r)
    print(
        f"[agent] {a.model} {a.split}: {ok}/{len(rows)} success, {err} errors, {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    if err == len(rows):
        sys.exit(3)


def run_decisions(a: argparse.Namespace) -> None:
    recs = load_records(a)
    examples = {e["id"]: Example(**e) for e in iter_jsonl(resolve_path(a.data) / f"{a.split}.jsonl")}

    def one(rec: dict[str, Any]) -> list[dict[str, Any]]:
        ex = examples[rec["id"]]
        pol = policy(a)
        out = []
        for d in rec["decisions"]:
            if d["context_only"]:
                continue
            hist = ex.messages[: d["msg_index"]]
            t0 = time.perf_counter()
            try:
                o = pol.decide(hist, ex.tools)
            except Exception as e:
                out.append(
                    {
                        "id": rec["id"],
                        "family": rec["family"],
                        "category": d["category"],
                        "error": str(e)[:200],
                    }
                )
                continue
            s = score_decision(rec, hist, d, o)
            s.update(
                id=rec["id"],
                family=rec["family"],
                world_seed=rec["world_seed"],
                msg_index=d["msg_index"],
                latency_s=round(time.perf_counter() - t0, 4),
                new_tokens=o.new_tokens,
                finish_reason=o.finish_reason,
                pred=[{"name": c.name, "arguments": c.arguments} for c in o.calls],
                text=(o.content or "")[:300],
            )
            out.append(s)
        return out

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex_:
        rows = [r for part in ex_.map(one, recs) for r in part]
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("x") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    ok = sum(1 for r in rows if r.get("correct"))
    print(
        f"[decisions] {a.model} {a.split}: {ok}/{len(rows)} correct, {time.perf_counter() - t0:.0f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["agent", "decisions"])
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="holdout", choices=["dev", "val", "holdout"])
    ap.add_argument("--data", default="data/processed/continuation")
    ap.add_argument("--variant", default="default", choices=sorted(SYSTEM_PROMPT_VARIANTS))
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_agent(a) if a.mode == "agent" else run_decisions(a)


if __name__ == "__main__":
    main()
