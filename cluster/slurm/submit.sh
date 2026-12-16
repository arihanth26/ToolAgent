#!/bin/bash
# Usage: cluster/slurm/submit.sh <job.sbatch> [--gpus N] [--gpu-type T] [--time HH:MM:SS] [--cpu]
#                                [--dep JOBID (afterok)] [--dependency SPEC (raw, e.g. afterany:123)] -- [job args]
# Resource identity (account/QOS/partition/GPU type) comes from cluster/pace-ice.env, never the templates.
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/pace-ice.env
JOB=$1; shift
GPUS=1; GPU_TYPE=$TA_GPU_TYPE; TIME=""; CPU_ONLY=0; DEP=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpus) GPUS=$2; shift 2;;
    --gpu-type) GPU_TYPE=$2; shift 2;;
    --time) TIME=$2; shift 2;;
    --cpu) CPU_ONLY=1; shift;;
    --dep) DEP="afterok:$2"; shift 2;;
    --dependency) DEP=$2; shift 2;;
    --) shift; break;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
mkdir -p "$TA_ROOT/logs"
ARGS=(-A "$TA_ACCOUNT" -q "$TA_QOS" -o "$TA_ROOT/logs/%x-%j.out")
if [[ $CPU_ONLY == 1 ]]; then ARGS+=(-p "$TA_CPU_PARTITION"); else ARGS+=(-p "$TA_GPU_PARTITION" --gres="gpu:$GPU_TYPE:$GPUS"); fi
[[ -n $TIME ]] && ARGS+=(-t "$TIME")
[[ -n $DEP ]] && ARGS+=(--dependency="$DEP")
sbatch "${ARGS[@]}" "$JOB" "$@"
