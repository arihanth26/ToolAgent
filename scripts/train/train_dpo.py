"""DPO from an SFT adapter (Experiment 1, stage 3). Prepared in Phase 1; not yet run.

Reference-model correctness: the SFT adapter is merged into the base weights and a *new* LoRA is trained
on top. With PEFT, TRL's implicit reference is "adapter disabled", which is therefore exactly the SFT
policy, not the original base model.

Prompts are rendered with the model's own chat template (system prompt + tool schemas) so preference
pairs see the same text as SFT and evaluation.

    python scripts/train/train_dpo.py --model configs/models/qwen3_4b_instruct_2507.yaml \
        --sft-adapter $TA_ROOT/runs/sft/<run>/adapter --pairs data/processed/glaive_v2/preferences_train.jsonl \
        --out $TA_ROOT/runs/dpo/<run> --max-pairs 4000
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from toolagent.common.io import iter_jsonl, resolve_path, write_json
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, render, with_system
from toolagent.models.config import load_model_config


def balanced(pairs: list[dict], max_pairs: int, max_frac_per_type: float, seed: int) -> list[dict]:
    """Cap any single perturbation type (e.g. the dominant `hallucinated_tool`) at a fraction of the set."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_type[p["meta"]["perturbation"]].append(p)
    cap = int(max_pairs * max_frac_per_type)
    out: list[dict] = []
    for items in by_type.values():
        rng.shuffle(items)
        out.extend(items[:cap])
    rng.shuffle(out)
    return out[:max_pairs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--pairs", default="data/processed/glaive_v2/preferences_train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pairs", type=int, default=4000)
    ap.add_argument("--max-frac-per-type", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    seed_everything(args.seed)
    mcfg = load_model_config(args.model)
    tok = AutoTokenizer.from_pretrained(mcfg.hf_id, revision=mcfg.revision)
    pairs = balanced(
        list(iter_jsonl(resolve_path(args.pairs))), args.max_pairs, args.max_frac_per_type, args.seed
    )
    eot = "<|im_end|>"
    rows = [
        {
            "prompt": render(tok, with_system(p["prompt"], DEFAULT_SYSTEM_PROMPT), p["tools"] or None, True),
            "chosen": p["chosen"][0]["content"] + eot,
            "rejected": p["rejected"][0]["content"] + eot,
        }
        for p in pairs
    ]
    split = int(len(rows) * 0.95)
    train_ds, eval_ds = Dataset.from_list(rows[:split]), Dataset.from_list(rows[split:])

    base = AutoModelForCausalLM.from_pretrained(
        mcfg.hf_id,
        revision=mcfg.revision,
        dtype=torch.bfloat16,
        attn_implementation=mcfg.attn_implementation,
        device_map={"": 0},
    )
    merged = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()  # SFT policy = reference
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=mcfg.lora_target_modules, task_type="CAUSAL_LM"
    )
    out = Path(args.out)
    cfg = DPOConfig(
        output_dir=str(out / "checkpoints"),
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=2048,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        seed=args.seed,
    )
    trainer = DPOTrainer(
        model=merged,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    result = trainer.train()
    trainer.model.save_pretrained(str(out / "adapter"))
    write_json(
        out / "summary.json",
        run_metadata(
            {
                "status": "completed",
                "sft_adapter": args.sft_adapter,
                "n_pairs": len(rows),
                "beta": args.beta,
                "train_loss": result.training_loss,
                "eval": trainer.evaluate(),
                "note": "adapter is relative to the SFT-merged model; load base -> merge SFT -> apply this adapter",
            }
        ),
    )


if __name__ == "__main__":
    main()
