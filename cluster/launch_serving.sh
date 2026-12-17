#!/bin/bash
# Usage (PACE ICE login node): nohup bash launch_serving.sh <commit> > serving_launch.log 2>&1 &
# Installs vLLM into $HOME, then submits the serving benchmark. Runs from its own git worktree, so the
# checkouts that other jobs read are never modified. Safe to leave running after the terminal closes.
set -euo pipefail
REV=$1
TA=${TA_ROOT:-$HOME/scratch/toolagent}
MAIN=$TA/repo
WT=$TA/repo-serving
git -C "$MAIN" fetch -q https://github.com/arihanth26/ToolAgent.git feature/phase2-alignment-evaluation-serving
if [[ -d $WT ]]; then git -C "$WT" checkout -q --detach "$REV"; else git -C "$MAIN" worktree add -q --detach "$WT" "$REV"; fi
cd "$WT"
bash cluster/install_vllm.sh
[[ ! -e $TA/runs/serving/vllm ]] || { echo "[launch] $TA/runs/serving/vllm already exists; not submitting"; exit 4; }
cluster/slurm/submit.sh cluster/slurm/serving_bench.sbatch --time 03:00:00 -- "$TA/runs/serving/vllm"
echo "[launch] done"
