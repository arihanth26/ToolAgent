"""Experiment 6 serving benchmark driver (GPU node; the client may run on the same node).

    # vLLM: base, single adapter, mixed adapters (adapter switching), over concurrency 1..64
    python scripts/benchmark/serving_benchmark.py --url http://localhost:8001 --label vllm-bf16 \
        --models base --models sft-generic --models sft-generic,dpo,grpo --out $TA_ROOT/runs/serving/vllm-bf16

Prompts: the first N cases of the frozen benchmark test suite (identical across all configurations).
GPU memory/utilization are sampled with NVML during each run when available.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from toolagent.common.io import resolve_path, write_json
from toolagent.common.repro import run_metadata
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, with_system
from toolagent.evaluation.runner import load_cases
from toolagent.profiling.timers import ResourceSampler
from toolagent.serving.loadtest import sweep


def bench_prompts(n: int) -> list[dict]:
    cases = load_cases(resolve_path("data/benchmark/test.jsonl"))[:n]
    out = []
    for c in cases:
        chat = with_system(c.messages, DEFAULT_SYSTEM_PROMPT)
        for m in chat:
            for tc in m.get("tool_calls") or []:
                tc["function"]["arguments"] = json.dumps(tc["function"]["arguments"])
        out.append({"messages": chat, "tools": [t.to_openai() for t in c.tools]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--models", action="append", required=True, help="comma-separated model names per run")
    ap.add_argument("--levels", default="1,2,4,8,16,32,64")
    ap.add_argument("--requests-per-level", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--n-prompts", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prompts = bench_prompts(args.n_prompts)
    levels = [int(x) for x in args.levels.split(",")]
    results = {}
    for spec in args.models:
        models = spec.split(",")
        sampler = ResourceSampler(interval_s=0.5)
        sampler.start()
        r = asyncio.run(sweep(args.url, prompts, models, levels, args.requests_per_level, args.max_tokens))
        r["gpu"] = sampler.stop()
        results[spec] = r
        write_json(resolve_path(args.out) / f"rows_{spec.replace(',', '+')}.json", r["rows"])
        print(spec, {k: (v["output_tokens_per_s"], v["ttft_s"].get("p50")) for k, v in r["levels"].items()})
    write_json(
        resolve_path(args.out) / "summary.json",
        run_metadata(
            {
                "label": args.label,
                "url": args.url,
                "synthetic": False,
                "max_tokens": args.max_tokens,
                "n_prompts": args.n_prompts,
                "levels": levels,
                "results": {k: {"levels": v["levels"], "gpu": v["gpu"]} for k, v in results.items()},
            }
        ),
    )


if __name__ == "__main__":
    main()
