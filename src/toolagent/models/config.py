"""Model configuration, independent of training code so larger checkpoints are a config change."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from toolagent.common.io import load_yaml, resolve_path


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    hf_id: str
    revision: str
    license: str
    params_b: float
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    tool_call_format: str = "hermes"
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    lora_target_modules: list[str] = Field(default_factory=list)


def load_model_config(path: str | Path) -> ModelConfig:
    return ModelConfig(**load_yaml(resolve_path(path)))


def load_tokenizer(cfg: ModelConfig) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
