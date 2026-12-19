"""Supervised fine-tuning (LoRA / QLoRA) with TRL's SFTTrainer.

Design choices:
* Data is pre-tokenized with *our* assistant-only loss masks (verified prefix-preserving against the
  model's own chat template), and passed to TRL with an explicit ``labels`` column, which TRL uses
  as-is. No template patching, no silent fallback to full-sequence loss.
* Instrumentation (tokens/s, step time with CUDA sync, peak memory, GPU utilization) is recorded by a
  callback into ``metrics.jsonl``; the final ``summary.json`` is the artifact used by reports.
* Fault tolerance: resumes from the latest checkpoint in the run directory; SIGTERM (Slurm
  ``--signal``) triggers save-and-stop; the final adapter is written atomically.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Any

from toolagent.common.io import resolve_path, write_json
from toolagent.common.logging import get_logger
from toolagent.common.repro import run_metadata, seed_everything
from toolagent.models.config import load_model_config
from toolagent.profiling.timers import ResourceSampler, gpu_memory_stats
from toolagent.training.common import (
    cpu_kwargs,
    device_map,
    is_main_process,
    precision,
    reset_peak,
    sync,
    world_size,
)
from toolagent.training.config import SFTRunConfig
from toolagent.training.data import load_split, tokenize_examples

log = get_logger("training.sft")

_STOP_REQUESTED = False


def _on_sigterm(signum: int, frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    log.warning("received signal %s: will checkpoint and stop after the current step", signum)


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_fingerprint(adapter_dir: Path) -> dict[str, Any]:
    """Hashes of the adapter's weights and config, for provenance and for proving an init adapter is untouched."""
    w = adapter_dir / "adapter_model.safetensors"
    c = adapter_dir / "adapter_config.json"
    return {
        "path": str(adapter_dir),
        "weights_sha256": file_sha256(w) if w.exists() else None,
        "config_sha256": file_sha256(c) if c.exists() else None,
    }


def split_eval_groups(examples: list[Any], groups: dict[str, str]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {k: [] for k in groups}
    for ex in examples:
        for name, prefix in groups.items():
            if ex.id.startswith(prefix):  # "" matches everything not claimed earlier
                out[name].append(ex)
                break
    return out


def dir_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 2)


def run_sft(cfg: SFTRunConfig, run_dir: Path | None = None) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    signal.signal(signal.SIGTERM, _on_sigterm)
    seed_everything(cfg.train.seed)
    mcfg = load_model_config(cfg.model)
    run_dir = run_dir or resolve_path(os.path.expandvars(cfg.output_root)) / cfg.run_name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "run.json"
    meta = run_metadata({"run_name": cfg.run_name, "config": cfg.model_dump(), "model": mcfg.model_dump()})
    write_json(status_path, {**meta, "status": "running"})

    # ---------------- data ----------------
    tok = AutoTokenizer.from_pretrained(mcfg.hf_id, revision=mcfg.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cache_dir = resolve_path(os.environ.get("TA_ROOT", "runs")) / "cache" / "tokenized"
    t_data = time.perf_counter()
    train_rows, train_stats = tokenize_examples(
        load_split(cfg.data, "train"), tok, cfg.data.max_seq_len, mcfg.chat_template_kwargs, cache_dir
    )
    val_examples = load_split(cfg.data, "validation")
    eval_rows, eval_stats = tokenize_examples(
        val_examples, tok, cfg.data.max_seq_len, mcfg.chat_template_kwargs, cache_dir
    )
    group_names: list[str] = []
    eval_ds: Any
    if cfg.data.eval_groups:
        grouped = split_eval_groups(val_examples, cfg.data.eval_groups)
        eval_ds = {}
        group_stats: dict[str, Any] = {}
        for name, exs in grouped.items():
            rows_g, st_g = tokenize_examples(
                exs, tok, cfg.data.max_seq_len, mcfg.chat_template_kwargs, cache_dir
            )
            eval_ds[name] = Dataset.from_list(rows_g)
            group_stats[name] = {"n": len(exs), **st_g}
        group_names = list(eval_ds)
        eval_stats = {**eval_stats, "groups": group_stats}
    data_seconds = time.perf_counter() - t_data
    train_ds = Dataset.from_list(train_rows)
    if not cfg.data.eval_groups:
        eval_ds = Dataset.from_list(eval_rows)
    train_ds = train_ds.add_column("length", [len(r["input_ids"]) for r in train_rows])
    total_train_tokens = int(sum(train_ds["length"]))

    # ---------------- model ----------------
    dtype, use_bf16, use_fp16 = precision(cfg.train.bf16)
    model_kwargs: dict[str, Any] = {"dtype": dtype, "attn_implementation": mcfg.attn_implementation}
    if cfg.method == "qlora":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    reset_peak()
    t_load = time.perf_counter()
    is_main = is_main_process()  # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE for DDP (Experiment 5)
    model = AutoModelForCausalLM.from_pretrained(
        mcfg.hf_id, revision=mcfg.revision, device_map=device_map(), **model_kwargs
    )
    if cfg.method == "qlora":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.train.gradient_checkpointing
        )
    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules or mcfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    init_fp: dict[str, Any] | None = None
    if cfg.init_adapter:
        if cfg.method != "lora":
            raise ValueError("init_adapter is only supported with method=lora")
        init_dir = resolve_path(os.path.expandvars(cfg.init_adapter))
        init_fp = adapter_fingerprint(init_dir)
        if init_fp["weights_sha256"] is None:
            raise FileNotFoundError(f"no adapter_model.safetensors in {init_dir}")
        log.info("initialising from adapter %s (sha256 %s)", init_dir, init_fp["weights_sha256"])
        model = PeftModel.from_pretrained(model, str(init_dir), is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    load_seconds = time.perf_counter() - t_load
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    mem_after_load = gpu_memory_stats()
    log.info("trainable params %d / %d (%.3f%%)", trainable, total, 100 * trainable / total)

    a = cfg.train
    args = SFTConfig(
        output_dir=str(ckpt_dir),
        seed=a.seed,
        num_train_epochs=a.num_train_epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.per_device_train_batch_size,
        per_device_eval_batch_size=a.per_device_eval_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        learning_rate=a.learning_rate,
        lr_scheduler_type=a.lr_scheduler_type,
        warmup_steps=a.warmup_ratio,  # transformers>=5: float in [0, 1) is interpreted as a ratio
        weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm,
        optim=a.optim,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=a.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if a.gradient_checkpointing else None,
        train_sampling_strategy="group_by_length" if a.group_by_length else "random",
        length_column_name="length",
        logging_steps=a.logging_steps,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_total_limit=a.save_total_limit,
        save_only_model=False,
        dataloader_num_workers=a.dataloader_num_workers,
        dataloader_pin_memory=a.dataloader_pin_memory,
        max_length=cfg.data.max_seq_len,
        packing=False,
        assistant_only_loss=False,  # labels are already masked
        completion_only_loss=False,
        report_to="none",
        **cpu_kwargs(),
        remove_unused_columns=False,
    )

    sampler = ResourceSampler(interval_s=2.0, device_index=int(os.environ.get("LOCAL_RANK", 0)))
    metrics_path = run_dir / "metrics.jsonl"

    class Instrumented(SFTTrainer):
        tokens_seen = 0
        trainable_tokens_seen = 0

        def training_step(self, model: Any, inputs: dict[str, Any], num_items_in_batch: Any = None) -> Any:
            if "attention_mask" in inputs:
                Instrumented.tokens_seen += int(inputs["attention_mask"].sum())
            else:
                Instrumented.tokens_seen += int(inputs["input_ids"].numel())
            Instrumented.trainable_tokens_seen += int((inputs["labels"] != -100).sum())
            return super().training_step(model, inputs, num_items_in_batch)

    class MetricsCallback(TrainerCallback):
        def __init__(self) -> None:
            self.t_start = 0.0
            self.t_last = 0.0
            self.tok_last = 0
            self.step_times: list[float] = []
            self.ckpt_seconds: list[float] = []

        def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            sync()
            self.t_start = self.t_last = time.perf_counter()
            self.tok_last = Instrumented.tokens_seen

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            sync()
            now = time.perf_counter()
            self.step_times.append(now - self.t_last)
            self.t_last = now
            if _STOP_REQUESTED:
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            self.ckpt_seconds.append(time.perf_counter() - self.t_last)

        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any
        ) -> None:
            elapsed = time.perf_counter() - self.t_start
            row = {
                "step": state.global_step,
                "epoch": round(state.epoch or 0, 4),
                "elapsed_s": round(elapsed, 2),
                "tokens_seen": Instrumented.tokens_seen,
                "tokens_per_s": round(Instrumented.tokens_seen / elapsed, 1) if elapsed > 0 else None,
                "step_time_s": round(self.step_times[-1], 4) if self.step_times else None,
                "mem": gpu_memory_stats(),
                **(logs or {}),
            }
            with metrics_path.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")

    cb = MetricsCallback()
    callbacks: list[Any] = [cb]
    prof = None
    if cfg.profile.enabled:
        from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

        prof_dir = run_dir / "profile"
        prof_dir.mkdir(exist_ok=True)
        p = cfg.profile
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=p.wait, warmup=p.warmup, active=p.active, repeat=1),
            on_trace_ready=tensorboard_trace_handler(str(prof_dir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )

        class ProfCallback(TrainerCallback):
            def on_step_end(self, *args_: Any, **kw: Any) -> None:
                prof.step()

        callbacks.append(ProfCallback())

    trainer = Instrumented(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        callbacks=callbacks,
    )

    last_ckpt = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    if last_ckpt:
        log.info("resuming from %s", last_ckpt)
    sampler.start()
    if prof:
        prof.start()
    t_train = time.perf_counter()
    try:
        result = trainer.train(resume_from_checkpoint=last_ckpt)
    except Exception as e:
        sampler.stop()
        write_json(status_path, {**meta, "status": "failed", "error": repr(e), "mem": gpu_memory_stats()})
        raise
    train_seconds = time.perf_counter() - t_train
    if prof:
        prof.stop()
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=30)
        (run_dir / "profile" / "key_averages.txt").write_text(table)
    util = sampler.stop()
    peak = gpu_memory_stats()

    eval_metrics = trainer.evaluate()
    stopped_early = _STOP_REQUESTED
    init_unchanged: bool | None = None
    if init_fp:
        init_unchanged = (
            adapter_fingerprint(Path(init_fp["path"]))["weights_sha256"] == init_fp["weights_sha256"]
        )
        if not init_unchanged:
            raise RuntimeError("the init adapter's weights changed during training; refusing to continue")
    if not is_main:  # only rank 0 writes artifacts
        return {"status": "worker_done", "rank": os.environ.get("RANK")}

    # Atomic adapter export.
    adapter_dir = run_dir / "adapter"
    tmp = run_dir / ".adapter.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    t_save = time.perf_counter()
    trainer.model.save_pretrained(str(tmp))
    save_seconds = time.perf_counter() - t_save
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    tmp.rename(adapter_dir)

    history = trainer.state.log_history
    train_losses = [h["loss"] for h in history if "loss" in h]
    eval_losses = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    group_losses: dict[str, Any] = {}
    for g in group_names:
        key = f"eval_{g}_loss"
        group_losses[g] = {
            "curve": [(h["step"], h[key]) for h in history if key in h],
            "final": round(eval_metrics.get(key, float("nan")), 4),
        }
    step_times = cb.step_times[1:] or cb.step_times  # drop first (warmup/compile) step
    summary = {
        "run_name": cfg.run_name,
        "status": "stopped_early" if stopped_early else "completed",
        "method": cfg.method,
        "model": mcfg.name,
        "model_revision": mcfg.revision,
        "train_subset": cfg.data.train_subset,
        "data": {
            "train": train_stats,
            "eval": eval_stats,
            "train_tokens_per_epoch": total_train_tokens,
            "data_prep_seconds": round(data_seconds, 1),
        },
        "params": {
            "trainable": trainable,
            "total": total,
            "trainable_pct": round(100 * trainable / total, 4),
        },
        "lora": cfg.lora.model_dump(),
        "global_steps": trainer.state.global_step,
        "epochs": round(trainer.state.epoch or 0, 3),
        "train_loss_final_avg": round(result.training_loss, 4),
        "train_loss_first_logged": train_losses[0] if train_losses else None,
        "train_loss_last_logged": train_losses[-1] if train_losses else None,
        "eval_loss_curve": eval_losses,
        # with grouped validation there is no single honest number: read eval_loss_by_group
        "eval_loss_final": None if group_names else round(eval_metrics.get("eval_loss", float("nan")), 4),
        "eval_loss_by_group": group_losses,
        "init_adapter": ({**init_fp, "unchanged_after_training": init_unchanged} if init_fp else None),
        "adapter_fingerprint": adapter_fingerprint(adapter_dir),
        "timing": {
            "model_load_s": round(load_seconds, 1),
            "train_s": round(train_seconds, 1),
            "train_runtime_reported_s": result.metrics.get("train_runtime"),
            "mean_step_s": round(sum(step_times) / len(step_times), 4) if step_times else None,
            "adapter_save_s": round(save_seconds, 3),
            "checkpoint_events": len(cb.ckpt_seconds),
        },
        "throughput": {
            "tokens_seen": Instrumented.tokens_seen,
            "trainable_tokens_seen": Instrumented.trainable_tokens_seen,
            "tokens_per_s": round(Instrumented.tokens_seen / train_seconds, 1),
            "examples_per_s": result.metrics.get("train_samples_per_second"),
        },
        "memory": {"after_load": mem_after_load, "peak": peak},
        "gpu_utilization": util,
        "adapter": {"path": str(adapter_dir), "size_mb": dir_size_mb(adapter_dir)},
        "effective_batch_size": a.per_device_train_batch_size * a.gradient_accumulation_steps,
        "world_size": world_size(),
        "global_batch_size": a.per_device_train_batch_size * a.gradient_accumulation_steps * world_size(),
        "mixture": cfg.data.mixture,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(status_path, {**meta, "status": summary["status"], "summary": "summary.json"})
    log.info("SFT done: %s", {k: summary[k] for k in ("status", "train_loss_final_avg", "eval_loss_final")})
    return summary
