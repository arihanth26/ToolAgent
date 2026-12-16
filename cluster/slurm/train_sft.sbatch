#!/bin/bash
#SBATCH -J ta-sft
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --signal=B:TERM@300
# Single-GPU LoRA/QLoRA SFT. Args: --config <yaml> [--run-name ID] [--max-steps N]
# SIGTERM 5 min before walltime -> trainer checkpoints and exits; resubmitting the same run resumes.
source cluster/slurm/env.sh
python scripts/train/train_sft.py "$@" &
PID=$!
trap 'echo "[sbatch] forwarding SIGTERM"; kill -TERM $PID' TERM
wait $PID; wait $PID
