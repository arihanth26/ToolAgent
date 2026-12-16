"""Shared training utilities for SFT, DPO and GRPO: device/precision selection, instrumentation,
SIGTERM-safe stopping, resumable checkpoints and atomic adapter export.

Everything here also works on CPU so the full training code paths can be smoke-tested without a GPU
(tests/integration/test_training_cpu.py); on CPU, bf16/fp16 are disabled and fp32 is used.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Any

from toolagent.common.logging import get_logger
from toolagent.profiling.timers import gpu_memory_stats

log = get_logger("training.common")

STOP = {"requested": False}


def install_sigterm_handler() -> None:
    def _h(signum: int, frame: Any) -> None:
        STOP["requested"] = True
        log.warning("received signal %s: will checkpoint and stop after the current step", signum)

    signal.signal(signal.SIGTERM, _h)


def cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover
        return False


def device_map() -> dict[str, Any] | None:
    """Per-process device placement: the local rank's GPU, or CPU (no device_map) for smoke tests."""
    if cuda_available():
        return {"": int(os.environ.get("LOCAL_RANK", 0))}
    return None


def precision(bf16_requested: bool) -> tuple[Any, bool, bool]:
    """(torch dtype, bf16 flag, fp16 flag). CPU runs use fp32."""
    import torch

    if not cuda_available():
        return torch.float32, False, False
    if bf16_requested:
        return torch.bfloat16, True, False
    return torch.float16, False, True


def cpu_kwargs() -> dict[str, Any]:
    """Device/DDP trainer kwargs: force CPU on machines without CUDA (avoids slow/partial MPS paths) and, under
    DDP, skip the unused-parameter graph traversal (every LoRA parameter receives a gradient)."""
    kw: dict[str, Any] = {} if cuda_available() else {"use_cpu": True}
    if world_size() > 1:
        kw["ddp_find_unused_parameters"] = False
    return kw


def sync() -> None:
    if cuda_available():
        import torch

        torch.cuda.synchronize()


def reset_peak() -> None:
    if cuda_available():
        import torch

        torch.cuda.reset_peak_memory_stats()


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", 1))


def is_main_process() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def dir_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 2)


def atomic_save_adapter(model: Any, run_dir: Path) -> tuple[Path, float]:
    adapter_dir = run_dir / "adapter"
    tmp = run_dir / ".adapter.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    t0 = time.perf_counter()
    model.save_pretrained(str(tmp))
    seconds = time.perf_counter() - t0
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    tmp.rename(adapter_dir)
    return adapter_dir, seconds


def metrics_callback(metrics_path: Path) -> Any:
    """TrainerCallback that logs step time, throughput hooks and memory to ``metrics.jsonl`` and honours
    SIGTERM by saving and stopping after the current step."""
    from transformers import TrainerCallback

    class MetricsCallback(TrainerCallback):
        def __init__(self) -> None:
            self.t_start = self.t_last = 0.0
            self.step_times: list[float] = []

        def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            sync()
            self.t_start = self.t_last = time.perf_counter()

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            sync()
            now = time.perf_counter()
            self.step_times.append(now - self.t_last)
            self.t_last = now
            if STOP["requested"]:
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any
        ) -> None:
            if not is_main_process():
                return
            row = {
                "step": state.global_step,
                "epoch": round(state.epoch or 0, 4),
                "elapsed_s": round(time.perf_counter() - self.t_start, 2),
                "step_time_s": round(self.step_times[-1], 4) if self.step_times else None,
                "mem": gpu_memory_stats(),
                "rank_world": [int(os.environ.get("RANK", 0)), world_size()],
                **(logs or {}),
            }
            with metrics_path.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")

    return MetricsCallback()


def last_checkpoint(ckpt_dir: Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint

    return get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
