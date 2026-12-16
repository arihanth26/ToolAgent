"""DPO from an SFT adapter (config-driven). Replaces the Phase-1 prototype.

    python scripts/train/train_dpo.py --config configs/training/dpo_qwen3_4b_beta0.1.yaml \
        --set sft_adapter=$TA_ROOT/runs/sft/<run>/adapter

``--set key=value`` overrides top-level or ``train.<key>`` fields (e.g. ``--set train.beta=0.05``).
"""

from __future__ import annotations

import argparse
import json

from toolagent.common.overrides import apply_overrides
from toolagent.training.dpo import DPORunConfig, load_dpo_config, run_dpo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = DPORunConfig(**apply_overrides(load_dpo_config(args.config).model_dump(), args.set))
    print(
        json.dumps(
            {k: v for k, v in run_dpo(cfg).items() if k in ("status", "global_steps", "eval")}, default=str
        )
    )


if __name__ == "__main__":
    main()
