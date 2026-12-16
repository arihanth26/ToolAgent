"""Accurate timing and resource sampling for training and inference benchmarks.

* :class:`CudaTimer` synchronizes the device before reading the clock. Without synchronization,
  asynchronous kernel launches make wall-clock timings of GPU work meaningless.
* :class:`ResourceSampler` polls NVML (GPU util/memory/power) and psutil (CPU) on a background thread.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class CudaTimer:
    """Context manager measuring wall time of GPU work with device synchronization on both edges."""

    def __init__(self, sync: bool = True) -> None:
        self.sync = sync
        self.elapsed = 0.0

    def __enter__(self) -> CudaTimer:
        if self.sync:
            _sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.sync:
            _sync()
        self.elapsed = time.perf_counter() - self._t0


def percentiles(values: list[float], qs: tuple[int, ...] = (50, 95, 99)) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    out = {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs}
    out["mean"] = round(float(a.mean()), 4)
    out["n"] = len(values)
    return out


def gpu_memory_stats() -> dict[str, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
            "total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3),
        }
    except ImportError:
        return {}


@dataclass
class ResourceSampler:
    """Background sampler of GPU utilization/memory (NVML) and process CPU utilization."""

    interval_s: float = 1.0
    device_index: int = 0
    samples: list[dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self._nvml = None

    def _loop(self) -> None:
        import psutil

        proc = psutil.Process()
        proc.cpu_percent(None)
        while not self._stop.is_set():
            row: dict[str, float] = {"t": time.time(), "cpu_percent": proc.cpu_percent(None)}
            if self._nvml is not None:
                try:
                    u = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                    m = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    row.update(
                        gpu_util=float(u.gpu), gpu_mem_util=float(u.memory), gpu_mem_used_gib=m.used / 2**30
                    )
                    row["gpu_power_w"] = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000
                except Exception:
                    pass
            self.samples.append(row)
            self._stop.wait(self.interval_s)

    def start(self) -> ResourceSampler:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"n_samples": len(self.samples)}
        for key in ("gpu_util", "gpu_mem_used_gib", "gpu_power_w", "cpu_percent"):
            vals = [s[key] for s in self.samples if key in s]
            if vals:
                out[key] = {"mean": round(float(np.mean(vals)), 2), "max": round(float(np.max(vals)), 2)}
        return out
