#!/bin/bash
#SBATCH -J ta-eval
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
# Args: forwarded to scripts/evaluate/run_eval.py (e.g. --model ... --eval ... --run-id ... [--adapter ...])
source cluster/slurm/env.sh
python scripts/evaluate/run_eval.py --out "$TOOLAGENT_RUNS/eval" "$@"
