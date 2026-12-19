"""Typed SFT configuration loaded from YAML (configs/training/*.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from toolagent.common.io import load_yaml, resolve_path


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataCfg(_Cfg):
    processed_dir: str = "data/processed/glaive_v2"
    manifest_dir: str = "data/manifests/glaive_v2"
    train_subset: str = "p100"  # p010 | p025 | p050 | p100
    # Phase 2: train on a built mixture instead (data/processed/mixtures/<name>/{train,validation}.jsonl;
    # build with scripts/data/build_mixture.py). When set, processed_dir/train_subset are ignored.
    mixture: str | None = None
    max_train_examples: int | None = None  # hard cap (smoke tests)
    max_eval_examples: int = 400
    max_seq_len: int = 2048
    # Report validation loss per group as well as overall. name -> example-id prefix, first match wins, "" matches the rest.
    eval_groups: dict[str, str] | None = None


class LoraCfg(_Cfg):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] | None = None  # default: model config's lora_target_modules


class TrainArgs(_Cfg):
    seed: int = 42
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch_fused"
    bf16: bool = True
    gradient_checkpointing: bool = True
    group_by_length: bool = True
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 200
    save_total_limit: int = 2
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = True


class ProfileCfg(_Cfg):
    enabled: bool = False
    wait: int = 2
    warmup: int = 2
    active: int = 4


class SFTRunConfig(_Cfg):
    run_name: str
    description: str = ""
    experiment: str | None = None  # id in configs/experiments/registry.yaml
    model: str  # path to model config YAML
    method: Literal["lora", "qlora"] = "lora"
    data: DataCfg = Field(default_factory=DataCfg)
    lora: LoraCfg = Field(default_factory=LoraCfg)
    train: TrainArgs = Field(default_factory=TrainArgs)
    profile: ProfileCfg = Field(default_factory=ProfileCfg)
    output_root: str = "runs/sft"
    # Continue training an existing LoRA adapter (directory with adapter_config.json). The adapter's own rank/alpha/targets
    # are used; ``lora`` is ignored then. Its weights file is hashed before and after to prove it was not modified.
    init_adapter: str | None = None


def load_sft_config(path: str | Path) -> SFTRunConfig:
    return SFTRunConfig(**load_yaml(resolve_path(path)))
