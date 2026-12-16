#!/bin/bash
#SBATCH -J ta-verify
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
# Fresh-process adapter reload test. Args: --model <yaml> --adapter <dir> [--load-in-4bit]
source cluster/slurm/env.sh
python scripts/train/verify_adapter.py "$@"
