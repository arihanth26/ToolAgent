"""GRPO with verifiable tool-use rewards (Experiment 1 stage 3b, Experiment 7 reward ablation).

Prompts are application decision points from *training* worlds (``data/domain.decision_cases``) plus
optionally Glaive train decision points. The dataset has two columns: ``prompt`` (chat-template text with
the tool schemas, exactly what the model sees at inference) and ``case`` (the serialized gold case,
consumed only by the reward function - never rendered into the prompt; see ``tests``).

Policy initialisation / reference (``init``):

* ``sft_adapter`` (default): keep training the SFT LoRA adapter. Use with ``beta: 0`` (TRL's default; no
  KL term, no reference model in memory). The result is a drop-in replacement for the SFT adapter and
  is served exactly like it (vLLM multi-LoRA on the original base).
* ``merged_sft``: merge the SFT adapter into bf16 base weights and train a *new* LoRA, so a KL penalty
  (``beta > 0``) is measured against the SFT policy (TRL's implicit reference = adapter disabled). The
  new adapter is relative to the merged weights; ``compose_lora_adapters`` turns SFT + GRPO adapters into
  one exact rank-(r1+r2) adapter on the original base for serving.

Group semantics: TRL samples ``num_generations`` completions per prompt, computes rewards with our
functions, and normalizes advantages within each group (``scale_rewards``). Groups whose rewards are all
equal produce zero advantage (no learning signal); ``scripts/train/analyze_rewards.py`` measures that
fraction per preset before any GPU time is spent.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolagent.alignment.rewards import PRESETS, make_trl_reward
from toolagent.common.io import load_yaml, resolve_path, write_json
from toolagent.common.logging import get_logger
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.common.schema import EvalCase
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, render, with_system
from toolagent.models.config import load_model_config
from toolagent.profiling.timers import ResourceSampler, gpu_memory_stats
from toolagent.training.common import (
    STOP,
    atomic_save_adapter,
    cpu_kwargs,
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

log = get_logger("training.grpo")


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GRPOTrainArgs(_Cfg):
    seed: int = 42
    reward_preset: str = "execution"
    num_generations: int = 8  # group size
    max_prompt_length: int = 3072
    max_completion_length: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    beta: float = 0.0
    scale_rewards: str = "group"
    loss_type: str = "dapo"
    learning_rate: float = 1e-6
    num_train_epochs: float = 1.0
    max_steps: int = 300
    per_device_train_batch_size: int = 8  # completions per device per step (multiple of num_generations)
    gradient_accumulation_steps: int = 4
    lr_scheduler_type: str = "constant_with_warmup"
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    logging_steps: int = 5
    save_steps: int = 50
    save_total_limit: int = 2
    use_vllm: bool = False  # colocated vLLM generation on GPU (faster rollouts)
    vllm_gpu_memory_utilization: float = 0.35


class GRPORunConfig(_Cfg):
    run_name: str
    description: str = ""
    experiment: str | None = None
    model: str
    sft_adapter: str | None = None
    init: Literal["sft_adapter", "merged_sft", "base"] = "sft_adapter"
    prompt_worlds: list[int] = Field(default_factory=lambda: [0, 64])
    prompt_families: Literal["domain", "safety", "all"] = "all"
    max_prompts: int | None = 4000
    lora: LoraCfg = Field(default_factory=LoraCfg)
    train: GRPOTrainArgs = Field(default_factory=GRPOTrainArgs)
    output_root: str = "runs/grpo"


def load_grpo_config(path: str | Path) -> GRPORunConfig:
    return GRPORunConfig(**load_yaml(resolve_path(path)))


def build_prompt_dataset(
    cfg: GRPORunConfig, tok: Any, template_kwargs: dict[str, Any]
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    from toolagent.data.domain import DOMAIN_FAMILIES, SAFETY_FAMILIES, decision_cases

    fams = {"domain": DOMAIN_FAMILIES, "safety": SAFETY_FAMILIES, "all": DOMAIN_FAMILIES | SAFETY_FAMILIES}[
        cfg.prompt_families
    ]
    items = decision_cases(list(range(*cfg.prompt_worlds)), fams, seed=cfg.train.seed)
    rng = random.Random(cfg.train.seed)
    rng.shuffle(items)
    if cfg.max_prompts:
        items = items[: cfg.max_prompts]
    rows = [prompt_row(c, tok, template_kwargs) for c, _ in items]
    stats = {
        "n_prompts": len(rows),
        "by_family": dict(Counter(c.meta["family"] for c, _ in items)),
        "by_policy": dict(Counter(c.expected.resolved_policy(c.category) for c, _ in items)),
    }
    return rows, stats


def prompt_row(case: EvalCase, tok: Any, template_kwargs: dict[str, Any]) -> dict[str, str]:
    prompt = render(
        tok,
        with_system([m.to_chat() for m in case.messages], DEFAULT_SYSTEM_PROMPT),
        [t.to_openai() for t in case.tools],
        True,
        template_kwargs,
    )
    return {"prompt": prompt, "case": case.model_dump_json()}


def run_grpo(cfg: GRPORunConfig, run_dir: Path | None = None) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    install_sigterm_handler()
    a = cfg.train
    if a.reward_preset not in PRESETS:
        raise ValueError(f"unknown reward preset {a.reward_preset}; choose from {sorted(PRESETS)}")
    if cfg.init == "sft_adapter" and a.beta > 0:
        raise ValueError(
            "init=sft_adapter with beta>0 would measure KL against the *base* model; use init=merged_sft"
        )
    if a.per_device_train_batch_size * world_size() % a.num_generations:
        raise ValueError("per_device_train_batch_size x world_size must be a multiple of num_generations")
    seed_everything(a.seed)
    mcfg = load_model_config(cfg.model)
    run_dir = run_dir or resolve_path(os.path.expandvars(cfg.output_root)) / cfg.run_name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = run_metadata({"run_name": cfg.run_name, "config": cfg.model_dump(), "model": mcfg.model_dump()})
    write_json(run_dir / "run.json", {**meta, "status": "running"})

    sft = os.path.expandvars(cfg.sft_adapter) if cfg.sft_adapter else None
    if cfg.init != "base":
        if not sft or not Path(sft, "adapter_config.json").exists():
            raise FileNotFoundError(f"SFT adapter not found: {sft}")
        summ = Path(sft).parent / "summary.json"
        if summ.exists() and json.loads(summ.read_text()).get("status") != "completed":
            raise RuntimeError("refusing to start GRPO from an unfinished SFT adapter")

    tok = AutoTokenizer.from_pretrained(mcfg.hf_id, revision=mcfg.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    rows, data_stats = build_prompt_dataset(cfg, tok, mcfg.chat_template_kwargs)
    train_ds = Dataset.from_list(rows)

    dtype, use_bf16, use_fp16 = precision(a.bf16)
    reset_peak()
    t_load = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        mcfg.hf_id,
        revision=mcfg.revision,
        device_map=device_map(),
        dtype=dtype,
        attn_implementation=mcfg.attn_implementation,
    )
    new_lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules or mcfg.lora_target_modules,
        task_type="CAUSAL_LM",
    )
    if cfg.init == "sft_adapter":
        model = PeftModel.from_pretrained(base, sft, is_trainable=True)
    elif cfg.init == "merged_sft":
        model = get_peft_model(PeftModel.from_pretrained(base, sft).merge_and_unload(), new_lora)
    else:
        model = get_peft_model(base, new_lora)
    load_s = time.perf_counter() - t_load

    args = GRPOConfig(
        output_dir=str(ckpt_dir),
        seed=a.seed,
        num_generations=a.num_generations,
        max_completion_length=a.max_completion_length,
        temperature=a.temperature,
        top_p=a.top_p,
        beta=a.beta,
        scale_rewards=a.scale_rewards,
        loss_type=a.loss_type,
        learning_rate=a.learning_rate,
        num_train_epochs=a.num_train_epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.per_device_train_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        lr_scheduler_type=a.lr_scheduler_type,
        warmup_steps=a.warmup_ratio,
        max_grad_norm=a.max_grad_norm,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=a.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if a.gradient_checkpointing else None,
        logging_steps=a.logging_steps,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_total_limit=a.save_total_limit,
        report_to="none",
        **cpu_kwargs(),
        log_completions=False,
        use_vllm=a.use_vllm,
        **(
            {"vllm_mode": "colocate", "vllm_gpu_memory_utilization": a.vllm_gpu_memory_utilization}
            if a.use_vllm
            else {}
        ),
    )
    reward_fn = make_trl_reward(a.reward_preset)
    cb = metrics_callback(run_dir / "metrics.jsonl")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=args,
        train_dataset=train_ds,
        processing_class=tok,
        callbacks=[cb],
    )
    resume = last_checkpoint(ckpt_dir)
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
    if not is_main_process():
        return {"status": "worker_done"}
    adapter_dir, save_s = atomic_save_adapter(trainer.model, run_dir)
    hist = trainer.state.log_history
    reward_keys = sorted({k for h in hist for k in h if "reward" in k})
    summary = {
        "run_name": cfg.run_name,
        "status": "stopped_early" if STOP["requested"] else "completed",
        "init": cfg.init,
        "sft_adapter": cfg.sft_adapter,
        "reward_preset": a.reward_preset,
        "reward_weights": PRESETS[a.reward_preset],
        "group_size": a.num_generations,
        "beta": a.beta,
        "data": data_stats,
        "global_steps": trainer.state.global_step,
        "train_loss_final_avg": round(result.training_loss, 6),
        "reward_curve": [
            {
                k: h[k]
                for k in h
                if "reward" in k or k in ("step", "frac_reward_zero_std", "completions/mean_length")
            }
            for h in hist
            if any("reward" in k for k in h)
        ],
        "reward_keys": reward_keys,
        "timing": {
            "model_load_s": round(load_s, 1),
            "train_s": round(train_s, 1),
            "adapter_save_s": round(save_s, 3),
        },
        "memory": {"peak": gpu_memory_stats()},
        "gpu_utilization": util,
        "adapter": {
            "path": str(adapter_dir),
            "size_mb": dir_size_mb(adapter_dir),
            "relative_to": "base" if cfg.init != "merged_sft" else "base+sft (merged)",
        },
        "world_size": world_size(),
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "run.json", {**meta, "status": summary["status"], "summary": "summary.json"})
    return summary


def compose_lora_adapters(first: str | Path, second: str | Path, out: str | Path) -> dict[str, Any]:
    """Exactly compose two LoRA adapters trained in sequence (``second`` on top of ``first`` merged) into
    one adapter on the original base: dW = s1*B1A1 + s2*B2A2 = [s1*B1 | s2*B2] [A1 ; A2], i.e. a
    rank-(r1+r2) LoRA with scaling 1 (alpha = r). Requires identical target modules."""
    import torch
    from safetensors.torch import load_file, save_file

    def load(p: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        conf = json.loads((p / "adapter_config.json").read_text())
        return conf, load_file(str(p / "adapter_model.safetensors"))

    c1, w1 = load(Path(first))
    c2, w2 = load(Path(second))
    if set(c1["target_modules"]) != set(c2["target_modules"]):
        raise ValueError("adapters target different modules")
    s1 = c1["lora_alpha"] / c1["r"]
    s2 = c2["lora_alpha"] / c2["r"]
    out_w: dict[str, Any] = {}
    for k in w1:
        if ".lora_A." in k:
            out_w[k] = torch.cat([w1[k], w2[k]], dim=0)
        elif ".lora_B." in k:
            out_w[k] = torch.cat([w1[k] * s1, w2[k] * s2], dim=1).contiguous()
    r = c1["r"] + c2["r"]
    conf = {**c1, "r": r, "lora_alpha": r, "lora_dropout": 0.0}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    save_file(out_w, str(o / "adapter_model.safetensors"))
    (o / "adapter_config.json").write_text(json.dumps(conf, indent=2))
    return {"rank": r, "tensors": len(out_w)}
