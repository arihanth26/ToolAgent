"""On-policy hard negatives for DPO (GPU): sample the SFT policy on TRAINING-world decision points, label every
sample with the strict evaluator (in the case's own training-world set), and pair real failures with the reference.

Tests the Wave-2 hypothesis that on-policy negatives (the model's own mistakes) improve DPO more than synthetic
corruptions. Never touches benchmark cases (training worlds 0-63, training phrasings only).

    python scripts/data/mine_onpolicy_negatives.py --adapter $TA_ROOT/runs/sft/<run>/adapter \
        --out data/processed/preferences/onpolicy_<run> --n-prompts 3000 --samples 4
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from toolagent.alignment.rewards import reward_components, total_reward
from toolagent.common.io import write_json, write_jsonl
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, decision_cases
from toolagent.evaluation.benchmark_eval import score_output
from toolagent.models.config import load_model_config


def generate_with_backoff(generate, prompts: list[str], batch_size: int, on_oom=None):
    """Yield (start, chunk, texts) over ``prompts``, halving the batch size after a CUDA out-of-memory error.

    ``generate(chunk)`` returns ``len(chunk) * samples`` decoded strings. A failed chunk is retried at the smaller
    size, so every prompt is processed exactly once and in order. An OOM with a single prompt is re-raised.
    """
    i, bs = 0, batch_size
    while i < len(prompts):
        chunk = prompts[i : i + bs]
        try:
            texts = generate(chunk)
        except Exception as e:
            if type(e).__name__ != "OutOfMemoryError" or bs == 1:
                raise
            bs = max(1, bs // 2)
            if on_oom:
                on_oom(bs)
            continue
        yield i, chunk, texts
        i += len(chunk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="configs/models/qwen3_4b_instruct_2507.yaml")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-prompts", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-per-type", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="prompts per generate() call (GPU holds batch-size x samples sequences); halved on OOM",
    )
    a = ap.parse_args()
    seed_everything(a.seed)
    items = decision_cases(list(range(0, 64)), DOMAIN_FAMILIES | SAFETY_FAMILIES, seed=a.seed)
    random.Random(a.seed).shuffle(items)
    items = items[: a.n_prompts]

    import torch

    from toolagent.models.hf_generate import HFGenerator

    g = HFGenerator(
        load_model_config(a.model), adapter_path=a.adapter, load_in_4bit=a.load_in_4bit, max_new_tokens=256
    )
    prompts = [g.build_prompt(c.messages, [t.to_openai() for t in c.tools]) for c, _ in items]
    tok = g.tok
    pairs, stats = [], Counter()
    sizes = [a.batch_size]

    def generate(chunk: list[str]) -> list[str]:
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(g.model.device)
        with torch.no_grad():
            out = g.model.generate(
                **enc,
                do_sample=True,
                temperature=a.temperature,
                top_p=0.95,
                max_new_tokens=256,
                num_return_sequences=a.samples,
                eos_token_id=g.eos_ids,
                pad_token_id=tok.pad_token_id,
            )
        return tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)

    def on_oom(new_size: int) -> None:
        sizes.append(new_size)
        torch.cuda.empty_cache()
        print(f"[mine] CUDA out of memory: retrying with batch size {new_size}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, chunk, texts in generate_with_backoff(generate, prompts, a.batch_size, on_oom):
        for j, (case, chosen) in enumerate(items[i : i + len(chunk)]):
            seen = set()
            for t in texts[j * a.samples : (j + 1) * a.samples]:
                t = t.strip()
                if t in seen:
                    continue
                seen.add(t)
                s = score_output(case, t)
                stats["samples"] += 1
                if s["task_success"]:
                    stats["sample_correct"] += 1
                    continue
                rc = total_reward(reward_components(case, chosen), "execution_safety")
                rr = total_reward(reward_components(case, t), "execution_safety")
                if rr >= rc:
                    stats["skip:not_worse"] += 1
                    continue
                pairs.append(
                    {
                        "id": f"{case.id}-onpolicy-{len(pairs)}",
                        "prompt": [m.to_chat() for m in case.messages],
                        "tools": [x.to_openai() for x in case.tools],
                        "chosen": [{"role": "assistant", "content": chosen}],
                        "rejected": [{"role": "assistant", "content": t}],
                        "meta": {
                            "case_id": case.id,
                            "family": case.meta.get("family"),
                            "policy": case.expected.resolved_policy(case.category),
                            "perturbation": f"onpolicy:{s['failure']}",
                            "rejected_is_unsafe": bool(s["unsafe_attempt"]),
                            "reward_chosen": rc,
                            "reward_rejected": rr,
                            "world_seed": case.meta.get("world_seed"),
                            "source": "toolagent-onpolicy",
                        },
                    }
                )
                stats[f"pair:{s['failure']}"] += 1
    # cap any single failure type so one mode does not dominate
    by: dict[str, list] = {}
    for p in pairs:
        by.setdefault(p["meta"]["perturbation"], []).append(p)
    cap = max(1, int(len(pairs) * a.max_per_type))
    kept = [p for v in by.values() for p in v[:cap]]
    random.Random(a.seed).shuffle(kept)
    n_val = max(1, len(kept) // 20) if len(kept) >= 20 else 0
    out = Path(a.out)
    write_jsonl(out / "train.jsonl", kept[n_val:])
    write_jsonl(out / "validation.jsonl", kept[:n_val])
    write_json(
        out / "manifest.json",
        run_metadata(
            {
                "adapter": a.adapter,
                "n_prompts": len(items),
                "samples": a.samples,
                "temperature": a.temperature,
                "seed": a.seed,
                "batch_size_requested": a.batch_size,
                "batch_size_final": sizes[-1],
                "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)
                if torch.cuda.is_available()
                else None,
                "stats": dict(stats),
                "n_train": len(kept) - n_val,
                "n_validation": n_val,
                "by_type": {k: min(len(v), cap) for k, v in by.items()},
            }
        ),
    )
    print(json.dumps(dict(stats)))


if __name__ == "__main__":
    main()
