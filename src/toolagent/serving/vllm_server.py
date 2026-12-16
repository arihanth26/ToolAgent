"""vLLM launch configuration for base + multi-LoRA serving (Experiment 6).

Only checkpoints that exist and finished training are exposed; everything else is reported as
unavailable with the reason. The command uses vLLM's OpenAI-compatible server with:

* continuous batching and paged KV cache (vLLM defaults),
* ``--enable-prefix-caching`` (the long, shared system prompt + tool schemas are cached across requests),
* ``--enable-lora`` with one ``--lora-modules name=path`` per available adapter (multi-adapter batching),
* the Hermes tool-call parser, so responses carry structured ``tool_calls``,
* optional quantization (``fp8`` weight quantization; ``bitsandbytes`` 4-bit) for the quality/perf trade-off.

    python -m toolagent.serving.vllm_server --print            # show the command and adapter availability
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path
from typing import Any

from toolagent.common.io import load_yaml, resolve_path
from toolagent.models.config import load_model_config


def discover_adapters(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    available, unavailable = [], []
    for a in cfg.get("adapters", []):
        path = Path(os.path.expandvars(a["path"]))
        summary = path.parent / "summary.json"
        if "${" in str(path) or not (path / "adapter_config.json").exists():
            unavailable.append({**a, "reason": "adapter directory not found"})
            continue
        status = json.loads(summary.read_text()).get("status") if summary.exists() else "unknown"
        if status != "completed":
            unavailable.append({**a, "reason": f"training status '{status}'"})
            continue
        rank = json.loads((path / "adapter_config.json").read_text()).get("r")
        available.append({**a, "resolved_path": str(path), "rank": rank})
    return available, unavailable


def build_command(
    cfg: dict[str, Any], quantization: str | None = None, adapters: list[dict[str, Any]] | None = None
) -> list[str]:
    m = load_model_config(cfg["base_model"])
    v = cfg["vllm"]
    adapters = adapters if adapters is not None else discover_adapters(cfg)[0]
    cmd = [
        "vllm",
        "serve",
        m.hf_id,
        "--revision",
        m.revision,
        "--served-model-name",
        cfg.get("served_base_name", "base"),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(v["max_model_len"]),
        "--gpu-memory-utilization",
        str(v["gpu_memory_utilization"]),
        "--port",
        str(v["port"]),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        v["tool_call_parser"],
        "--seed",
        "0",
    ]
    if v.get("enable_prefix_caching"):
        cmd.append("--enable-prefix-caching")
    if adapters:
        max_rank = max([int(a.get("rank") or 16) for a in adapters] + [16])
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(max(max_rank, v.get("max_lora_rank", 16))),
            "--max-loras",
            str(min(len(adapters), v.get("max_loras", 4))),
        ]
        cmd += ["--lora-modules", *[f"{a['name']}={a['resolved_path']}" for a in adapters]]
    if quantization:
        if quantization not in ("fp8", "bitsandbytes"):
            raise ValueError("quantization must be fp8 or bitsandbytes")
        cmd += ["--quantization", quantization]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/serving/adapters.yaml")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--print", action="store_true", help="print the command instead of executing it")
    args = ap.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    avail, unavail = discover_adapters(cfg)
    cmd = build_command(cfg, args.quantization, avail)
    print(
        json.dumps(
            {
                "available_adapters": [a["name"] for a in avail],
                "unavailable": [{k: a[k] for k in ("name", "reason")} for a in unavail],
            },
            indent=1,
        )
    )
    print(shlex.join(cmd))
    if not args.print:
        os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
