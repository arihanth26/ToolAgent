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
# env.sh enables `set -e`; a trapped signal makes `wait` return >128, which would kill this shell (and the
# trainer) before it can checkpoint. Disable errexit and keep waiting until the trainer exits on its own.
set +e
trap 'echo "[sbatch] forwarding SIGTERM to trainer"; kill -TERM $PID' TERM
while kill -0 $PID 2>/dev/null; do wait $PID; done
wait $PID; exit $?
