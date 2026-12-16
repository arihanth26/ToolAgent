"""Hugging Face generation baseline for Experiment 6, and the adapter-slowdown investigation (GPU).

Phase 1 measured 25.3 tok/s (base) vs 12.7 tok/s (base + unmerged LoRA) at batch size 1. Hypothesis
(not yet verified): at batch 1 decoding is latency/launch-bound, and an unmerged PEFT LoRA adds two small
matmuls per adapted projection (7 x 36 layers) plus Python dispatch on every decode step. This script
separates prefill from decode and compares three variants on identical prompts and output lengths:

    base            - no adapter
    lora_unmerged   - PeftModel with the adapter applied on the fly (as in Phase 1)
    lora_merged     - adapter merged into the weights (merge_and_unload): same math, no extra kernels

Prefill time = time to generate 1 token; decode time per token = (t(N) - t(1)) / (N - 1), with
min_new_tokens = max_new_tokens = N so every variant decodes exactly N tokens.

    python scripts/benchmark/hf_generation_benchmark.py --adapter $TA_ROOT/runs/sft/<run>/adapter \
        --batch-sizes 1,4,16 --new-tokens 128 --out $TA_ROOT/runs/serving/hf
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any

from toolagent.common.io import resolve_path, write_json
from toolagent.common.repro import run_metadata
from toolagent.evaluation.runner import load_cases
from toolagent.models.config import load_model_config
from toolagent.profiling.timers import gpu_memory_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="configs/models/qwen3_4b_instruct_2507.yaml")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--variants", default="base,lora_unmerged,lora_merged")
    ap.add_argument("--batch-sizes", default="1,4,16")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, render, with_system

    mcfg = load_model_config(args.model)
    tok = AutoTokenizer.from_pretrained(mcfg.hf_id, revision=mcfg.revision)
    tok.padding_side = "left"
    cases = load_cases(resolve_path("data/benchmark/test.jsonl"))[: args.n_prompts]
    prompts = [
        render(
            tok,
            with_system(c.messages, DEFAULT_SYSTEM_PROMPT),
            [t.to_openai() for t in c.tools],
            True,
            mcfg.chat_template_kwargs,
        )
        for c in cases
    ]
    results: dict[str, dict] = {}
    for variant in args.variants.split(","):
        if variant != "base" and not args.adapter:
            continue
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            mcfg.hf_id,
            revision=mcfg.revision,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation=mcfg.attn_implementation,
        )
        if variant != "base":
            model = PeftModel.from_pretrained(model, args.adapter)
            if variant == "lora_merged":
                model = model.merge_and_unload()
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        per_bs = {}
        for bs in [int(x) for x in args.batch_sizes.split(",")]:
            batch = prompts[:bs]
            enc = tok(batch, return_tensors="pt", padding=True).to("cuda")

            def timed(n: int, model: Any = model, enc: Any = enc) -> float:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    model.generate(
                        **enc,
                        max_new_tokens=n,
                        min_new_tokens=n,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                torch.cuda.synchronize()
                return time.perf_counter() - t0

            timed(2)  # warmup
            pre = statistics.median(timed(1) for _ in range(args.repeats))
            full = statistics.median(timed(args.new_tokens) for _ in range(args.repeats))
            decode_tok = (full - pre) / (args.new_tokens - 1)
            per_bs[str(bs)] = {
                "prefill_s": round(pre, 4),
                "decode_s_per_step": round(decode_tok, 5),
                "decode_tokens_per_s_per_seq": round(1 / decode_tok, 2),
                "decode_tokens_per_s_total": round(bs / decode_tok, 1),
                "total_s": round(full, 3),
                "prompt_tokens_max": int(enc["input_ids"].shape[1]),
            }
            print(variant, bs, per_bs[str(bs)])
        results[variant] = {"by_batch_size": per_bs, "memory": gpu_memory_stats()}
        del model
    write_json(
        resolve_path(args.out) / "hf_generation.json",
        run_metadata(
            {"synthetic": False, "adapter": args.adapter, "new_tokens": args.new_tokens, "results": results}
        ),
    )


if __name__ == "__main__":
    main()
