#!/bin/bash
#SBATCH -J ta-ddp
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 02:00:00
#SBATCH --signal=B:TERM@300
# Multi-GPU (single node) data-parallel SFT for Experiment 5. Submit with: submit.sh ... --gpus 2
# Keep the *global* batch fixed when comparing to 1 GPU: per_device * grad_accum * n_gpus must match.
# Args: --config <yaml> [--run-name ID] [--max-steps N]
source cluster/slurm/env.sh
NGPU=$(nvidia-smi -L | wc -l)
echo "[ddp] launching on $NGPU GPUs"
torchrun --standalone --nproc_per_node="$NGPU" scripts/train/train_sft.py "$@" &
PID=$!
trap 'kill -TERM $PID' TERM
wait $PID; wait $PID
