"""GRPO with verifiable tool-use rewards (config-driven).

    python scripts/train/train_grpo.py --config configs/training/grpo_qwen3_4b_execution.yaml \
        --set sft_adapter=$TA_ROOT/runs/sft/<run>/adapter
"""

from __future__ import annotations

import argparse
import json

from toolagent.common.overrides import apply_overrides
from toolagent.training.grpo import GRPORunConfig, load_grpo_config, run_grpo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = GRPORunConfig(**apply_overrides(load_grpo_config(args.config).model_dump(), args.set))
    print(
        json.dumps(
            {k: v for k, v in run_grpo(cfg).items() if k in ("status", "global_steps", "reward_preset")},
            default=str,
        )
    )


if __name__ == "__main__":
    main()
