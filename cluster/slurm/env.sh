#!/bin/bash
# Sourced by every job: activates the project venv, points caches at scratch, records the node.
set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "$REPO_DIR/cluster/pace-ice.env"
export TA_ROOT
export HF_HOME="$TA_ROOT/hf_cache"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TOOLAGENT_RUNS="$TA_ROOT/runs"
# shellcheck disable=SC1091
source "$TA_ROOT/venv/bin/activate"
cd "$REPO_DIR"
echo "[env] job=${SLURM_JOB_ID:-local} node=$(hostname) repo=$REPO_DIR commit=$(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
