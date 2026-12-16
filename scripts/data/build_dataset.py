"""Build a processed dataset + manifests from a dataset config.

Example:
    python scripts/data/build_dataset.py --config configs/datasets/glaive_v2.yaml
"""

from __future__ import annotations

import argparse

from toolagent.common.io import load_yaml, resolve_path
from toolagent.data.pipeline import build
from toolagent.models.config import load_model_config, load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-tokenizer", action="store_true", help="skip token-length analysis/filtering")
    args = ap.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    tok = None
    if not args.no_tokenizer and cfg.get("tokenizer", {}).get("model_config"):
        tok = load_tokenizer(load_model_config(cfg["tokenizer"]["model_config"]))
    m = build(resolve_path(args.config), tokenizer=tok)
    print(
        {"funnel": m["funnel"], "splits": m["splits"], "eval": m["eval_cases"], "leakage": m["leakage_audit"]}
    )


if __name__ == "__main__":
    main()
