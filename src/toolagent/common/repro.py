"""Reproducibility: seeding and environment/run metadata capture."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np

from toolagent.common.io import REPO_ROOT

TRACKED_PACKAGES = (
    "toolagent",
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "bitsandbytes",
    "datasets",
    "vllm",
    "pydantic",
    "numpy",
)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def git_info() -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        # cluster node names are useful provenance; personal machine names are not recorded
        "hostname": socket.gethostname() if os.environ.get("SLURM_JOB_ID") else "local",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpus"] = [
                {
                    "name": torch.cuda.get_device_name(i),
                    "total_mem_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
                }
                for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        pass
    return info


def run_metadata(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_info(),
        "packages": package_versions(),
        "hardware": hardware_info(),
    }
    if extra:
        meta.update(extra)
    return meta
