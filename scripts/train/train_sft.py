"""Run LoRA/QLoRA SFT from a YAML config.

python scripts/train/train_sft.py --config configs/training/sft_lora_smoke.yaml
"""

from __future__ import annotations

import argparse
import os

from toolagent.training.config import load_sft_config
from toolagent.training.sft import run_sft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None, help="override run_name (unique experiment id)")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    cfg = load_sft_config(args.config)
    if args.run_name:
        cfg.run_name = args.run_name
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if "TOOLAGENT_RUNS" in os.environ and cfg.output_root.startswith("runs/"):
        cfg.output_root = cfg.output_root.replace("runs", os.environ["TOOLAGENT_RUNS"], 1)
    run_sft(cfg)


if __name__ == "__main__":
    main()
