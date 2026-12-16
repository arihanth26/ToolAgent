#!/bin/bash
#SBATCH -J ta-prof
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
# Short profiled training run (torch.profiler; set profile.enabled in the config).
# Optional Nsight Systems capture: NSYS=1 submit.sh cluster/slurm/profile.sbatch -- --config ...
source cluster/slurm/env.sh
if [[ "${NSYS:-0}" == "1" ]] && command -v nsys >/dev/null; then
  nsys profile -t cuda,nvtx,osrt -o "$TA_ROOT/logs/nsys-${SLURM_JOB_ID}" --force-overwrite true \
    python scripts/train/train_sft.py "$@" --max-steps 20
else
  python scripts/train/train_sft.py "$@"
fi
