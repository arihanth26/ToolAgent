"""Batched, deterministic (greedy) generation with Hugging Face Transformers.

Supports a base checkpoint, a base + LoRA adapter (loaded fresh from disk), and 4-bit loading.
Used for evaluation and the model-backed agent policy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolagent.common.logging import get_logger
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT, render, with_system
from toolagent.models.config import ModelConfig
from toolagent.profiling.timers import CudaTimer

log = get_logger("models.generate")


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    new_tokens: int
    latency_s: float  # wall time of the batch that produced this output
    batch_size: int


class HFGenerator:
    def __init__(
        self,
        cfg: ModelConfig,
        adapter_path: str | Path | None = None,
        load_in_4bit: bool = False,
        max_new_tokens: int = 384,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.cfg = cfg
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt
        self.tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = getattr(torch, cfg.dtype)
        kwargs: dict[str, Any] = {"dtype": dtype, "attn_implementation": cfg.attn_implementation}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            cfg.hf_id,
            revision=cfg.revision,
            device_map="cuda" if torch.cuda.is_available() else None,
            **kwargs,
        )
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_path))
            log.info("loaded adapter %s", adapter_path)
        model.eval()
        self.model = model
        self.load_seconds = round(time.perf_counter() - t0, 2)
        eot = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_ids = sorted({i for i in (eot, self.tok.eos_token_id) if isinstance(i, int) and i >= 0})

    def build_prompt(self, messages: list[Any], tools: list[dict[str, Any]] | None) -> str:
        chat = with_system(messages, self.system_prompt)
        return render(
            self.tok, chat, tools, add_generation_prompt=True, template_kwargs=self.cfg.chat_template_kwargs
        )

    def generate_prompts(self, prompts: list[str], batch_size: int = 16) -> list[GenResult]:
        import torch

        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # length-aware batching
        results: list[GenResult | None] = [None] * len(prompts)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = [prompts[i] for i in idx]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.model.device
            )
            with torch.inference_mode(), CudaTimer() as t:
                out = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=self.eos_ids,
                    pad_token_id=self.tok.pad_token_id,
                )
            gen = out[:, enc["input_ids"].shape[1] :]
            for j, i in enumerate(idx):
                ids = gen[j].tolist()
                n_new = next((k + 1 for k, x in enumerate(ids) if x in self.eos_ids), len(ids))
                text = self.tok.decode(ids[:n_new], skip_special_tokens=True)
                results[i] = GenResult(
                    text=text,
                    prompt_tokens=int(enc["attention_mask"][j].sum()),
                    new_tokens=n_new,
                    latency_s=t.elapsed,
                    batch_size=len(idx),
                )
        return [r for r in results if r is not None]
