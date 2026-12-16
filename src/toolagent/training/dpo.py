"""Direct Preference Optimization starting from an SFT adapter (Experiment 1, stage 3).

Reference policy (the crux of DPO correctness):

* ``reference: sft_adapter`` (default, works for LoRA *and* QLoRA): the SFT adapter is loaded twice on
  the same base - once trainable (``train``) and once frozen (``reference``) - and TRL is told which is
  which (``model_adapter_name`` / ``ref_adapter_name``). The policy starts exactly at the SFT model and
  the reference *is* the SFT model, as DPO requires; no merge into 4-bit weights is needed.
* ``reference: base`` (only for ablations or smoke tests without an SFT adapter): a fresh LoRA on the
  base model; TRL's implicit reference is the base model with the adapter disabled.

Inputs are rendered with the model's own chat template (system prompt + tool schemas) exactly as in SFT
and evaluation; DPO computes log-probabilities of the completion tokens only (prompt tokens are masked).
Checkpoints are resumable; SIGTERM saves and stops; ``summary.json`` records the final status, losses,
reward margins/accuracies on the validation pairs, timing and memory.
"""

from __future__ import annotations

import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolagent.common.io import iter_jsonl, load_yaml, resolve_path, write_json
from toolagent.common.logging import get_logger
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, render, with_system
from toolagent.models.config import load_model_config
from toolagent.profiling.timers import ResourceSampler, gpu_memory_stats
from toolagent.training.common import (
    STOP,
    atomic_save_adapter,
    device_map,
    dir_size_mb,
    install_sigterm_handler,
    is_main_process,
    last_checkpoint,
    metrics_callback,
    precision,
    reset_peak,
    world_size,
)
from toolagent.training.config import LoraCfg

log = get_logger("training.dpo")


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DPOTrainArgs(_Cfg):
    seed: int = 42
    beta: float = 0.1
    loss_type: str = "sigmoid"
    learning_rate: float = 5e-6
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    max_length: int = 2048
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 2
    optim: str = "adamw_torch"


class DPORunConfig(_Cfg):
    run_name: str
    description: str = ""
    experiment: str | None = None
    model: str
    method: Literal["lora", "qlora"] = "lora"
    sft_adapter: str | None = None  # path (env vars expanded); required unless reference == "base"
    reference: Literal["sft_adapter", "base"] = "sft_adapter"
    pairs_dir: str = "data/processed/preferences/pref_v2"
    max_train_pairs: int | None = None
    max_eval_pairs: int = 400
    lora: LoraCfg = Field(default_factory=LoraCfg)  # only used when reference == "base"
    train: DPOTrainArgs = Field(default_factory=DPOTrainArgs)
    output_root: str = "runs/dpo"


def load_dpo_config(path: str | Path) -> DPORunConfig:
    return DPORunConfig(**load_yaml(resolve_path(path)))


def format_pairs(
    pairs: list[dict[str, Any]], tok: Any, template_kwargs: dict[str, Any], eot: str
) -> list[dict[str, str]]:
    """Preference pairs -> DPO rows: the prompt rendered by the model's chat template with tools and a
    generation prompt; chosen/rejected are the assistant continuations terminated by the end-of-turn token."""
    rows = []
    for p in pairs:
        prompt = render(
            tok,
            with_system(p["prompt"], DEFAULT_SYSTEM_PROMPT),
            p.get("tools") or None,
            True,
            template_kwargs,
        )
        rows.append(
            {
                "prompt": prompt,
                "chosen": p["chosen"][0]["content"] + eot,
                "rejected": p["rejected"][0]["content"] + eot,
            }
        )
    return rows


def _eot(tok: Any) -> str:
    for t in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
        if t in tok.get_vocab():
            return t
    return tok.eos_token


def run_dpo(cfg: DPORunConfig, run_dir: Path | None = None) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    install_sigterm_handler()
    a = cfg.train
    seed_everything(a.seed)
    mcfg = load_model_config(cfg.model)
    run_dir = run_dir or resolve_path(os.path.expandvars(cfg.output_root)) / cfg.run_name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = run_metadata({"run_name": cfg.run_name, "config": cfg.model_dump(), "model": mcfg.model_dump()})
    write_json(run_dir / "run.json", {**meta, "status": "running"})

    sft_adapter = os.path.expandvars(cfg.sft_adapter) if cfg.sft_adapter else None
    if cfg.reference == "sft_adapter":
        if not sft_adapter or not Path(sft_adapter, "adapter_config.json").exists():
            raise FileNotFoundError(f"SFT adapter not found: {sft_adapter}")
        summ = Path(sft_adapter).parent / "summary.json"
        if summ.exists():
            import json

            st = json.loads(summ.read_text()).get("status")
            if st != "completed":
                raise RuntimeError(f"refusing to start DPO from an SFT adapter with status '{st}'")

    tok = AutoTokenizer.from_pretrained(mcfg.hf_id, revision=mcfg.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pdir = resolve_path(cfg.pairs_dir)
    train_pairs = list(iter_jsonl(pdir / "train.jsonl"))
    eval_pairs = list(iter_jsonl(pdir / "validation.jsonl"))
    rng = random.Random(a.seed)
    if cfg.max_train_pairs:
        rng.shuffle(train_pairs)
        train_pairs = train_pairs[: cfg.max_train_pairs]
    eval_pairs = eval_pairs[: cfg.max_eval_pairs]
    eot = _eot(tok)
    train_ds = Dataset.from_list(format_pairs(train_pairs, tok, mcfg.chat_template_kwargs, eot))
    eval_ds = Dataset.from_list(format_pairs(eval_pairs, tok, mcfg.chat_template_kwargs, eot))

    dtype, use_bf16, use_fp16 = precision(a.bf16)
    kw: dict[str, Any] = {"dtype": dtype, "attn_implementation": mcfg.attn_implementation}
    if cfg.method == "qlora":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    reset_peak()
    t_load = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        mcfg.hf_id, revision=mcfg.revision, device_map=device_map(), **kw
    )
    if cfg.method == "qlora":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=a.gradient_checkpointing)
    extra: dict[str, Any] = {}
    if cfg.reference == "sft_adapter":
        model = PeftModel.from_pretrained(base, sft_adapter, adapter_name="train", is_trainable=True)
        model.load_adapter(sft_adapter, adapter_name="reference", is_trainable=False)
        model.set_adapter("train")
        extra = {"model_adapter_name": "train", "ref_adapter_name": "reference"}
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=cfg.lora.r,
                lora_alpha=cfg.lora.alpha,
                lora_dropout=cfg.lora.dropout,
                target_modules=cfg.lora.target_modules or mcfg.lora_target_modules,
                task_type="CAUSAL_LM",
            ),
        )
    load_s = time.perf_counter() - t_load
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    args = DPOConfig(
        output_dir=str(ckpt_dir),
        seed=a.seed,
        beta=a.beta,
        loss_type=[a.loss_type],
        learning_rate=a.learning_rate,
        num_train_epochs=a.num_train_epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.per_device_train_batch_size,
        per_device_eval_batch_size=a.per_device_eval_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        lr_scheduler_type=a.lr_scheduler_type,
        warmup_steps=a.warmup_ratio,
        max_grad_norm=a.max_grad_norm,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=a.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if a.gradient_checkpointing else None,
        max_length=a.max_length,
        logging_steps=a.logging_steps,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_total_limit=a.save_total_limit,
        optim=a.optim,
        report_to="none",
        **extra,
    )
    cb = metrics_callback(run_dir / "metrics.jsonl")
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        callbacks=[cb],
    )
    resume = last_checkpoint(ckpt_dir)
    if resume:
        log.info("resuming from %s", resume)
    sampler = ResourceSampler(interval_s=2.0, device_index=int(os.environ.get("LOCAL_RANK", 0)))
    sampler.start()
    t0 = time.perf_counter()
    try:
        result = trainer.train(resume_from_checkpoint=resume)
    except Exception as e:
        sampler.stop()
        write_json(
            run_dir / "run.json", {**meta, "status": "failed", "error": repr(e), "mem": gpu_memory_stats()}
        )
        raise
    train_s = time.perf_counter() - t0
    util = sampler.stop()
    eval_metrics = trainer.evaluate()
    if not is_main_process():
        return {"status": "worker_done"}
    if cfg.reference == "sft_adapter":
        model.set_adapter("train")
    adapter_dir, save_s = atomic_save_adapter(_only_train_adapter(trainer.model, cfg), run_dir)
    hist = trainer.state.log_history
    summary = {
        "run_name": cfg.run_name,
        "status": "stopped_early" if STOP["requested"] else "completed",
        "method": cfg.method,
        "reference": cfg.reference,
        "sft_adapter": cfg.sft_adapter,
        "model": mcfg.name,
        "model_revision": mcfg.revision,
        "n_train_pairs": len(train_ds),
        "n_eval_pairs": len(eval_ds),
        "train_pairs_by_type": dict(Counter(p["meta"]["perturbation"] for p in train_pairs)),
        "beta": a.beta,
        "loss_type": a.loss_type,
        "params": {"trainable": trainable, "total": total},
        "global_steps": trainer.state.global_step,
        "train_loss_final_avg": round(result.training_loss, 4),
        "loss_curve": [(h["step"], h["loss"]) for h in hist if "loss" in h],
        "eval": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in eval_metrics.items()},
        "eval_curve": [
            {k: h[k] for k in h if k.startswith("eval_") or k == "step"} for h in hist if "eval_loss" in h
        ],
        "timing": {
            "model_load_s": round(load_s, 1),
            "train_s": round(train_s, 1),
            "adapter_save_s": round(save_s, 3),
        },
        "memory": {"peak": gpu_memory_stats()},
        "gpu_utilization": util,
        "adapter": {"path": str(adapter_dir), "size_mb": dir_size_mb(adapter_dir)},
        "world_size": world_size(),
        "global_batch_size": a.per_device_train_batch_size * a.gradient_accumulation_steps * world_size(),
        "note": "adapter is a full replacement for the SFT adapter on the same base (reference=sft_adapter)",
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "run.json", {**meta, "status": summary["status"], "summary": "summary.json"})
    del torch
    return summary


def _only_train_adapter(model: Any, cfg: DPORunConfig) -> Any:
    """Save only the trained adapter (not the frozen reference copy)."""
    if cfg.reference != "sft_adapter":
        return model

    class _Saver:
        def save_pretrained(self, path: str) -> None:
            model.save_pretrained(path, selected_adapters=["train"])
            # PEFT writes non-default adapters into a subfolder; flatten so the dir loads directly
            sub = Path(path) / "train"
            if sub.exists():
                for f in sub.iterdir():
                    f.rename(Path(path) / f.name)
                sub.rmdir()

    return _Saver()
