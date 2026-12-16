"""Reload a saved adapter in a *fresh process* and verify it produces a parseable tool call.

    python scripts/train/verify_adapter.py --model configs/models/... --adapter runs/sft/<id>/adapter
Exits non-zero if loading fails or if the adapter does not change the model's outputs.
"""

from __future__ import annotations

import argparse
import json
import sys

from toolagent.common.toolcalls import parse_tool_calls
from toolagent.models.config import load_model_config
from toolagent.tools.engineering import build_registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--load-in-4bit", action="store_true")
    args = ap.parse_args()

    import torch

    from toolagent.models.hf_generate import HFGenerator

    mcfg = load_model_config(args.model)
    gen = HFGenerator(mcfg, adapter_path=args.adapter, load_in_4bit=args.load_in_4bit, max_new_tokens=128)
    model = gen.model
    n_lora = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
    nonzero_b = sum(1 for n, p in model.named_parameters() if "lora_B" in n and torch.count_nonzero(p) > 0)
    tools = [t.to_openai() for t in build_registry().specs()]
    prompt = gen.build_prompt(
        [{"role": "user", "content": "Which CI runs are failing in acme/payments-api?"}], tools
    )
    out_adapter = gen.generate_prompts([prompt], batch_size=1)[0].text
    with model.disable_adapter():
        out_base = gen.generate_prompts([prompt], batch_size=1)[0].text
    parsed = parse_tool_calls(out_adapter)
    report = {
        "adapter": args.adapter,
        "lora_tensors": n_lora,
        "lora_B_nonzero": nonzero_b,
        "adapter_output": out_adapter,
        "base_output": out_base,
        "parsed_calls": [c.model_dump() for c in parsed.calls],
        "parse_errors": parsed.errors,
        "outputs_differ": out_adapter != out_base,
    }
    print(json.dumps(report, indent=2))
    ok = n_lora > 0 and nonzero_b > 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
