#!/bin/bash
# Usage (PACE ICE login node): bash cluster/recover_wave2.sh [--submit]     (default: dry-run plan)
# Runs the recovery queue from a separate git worktree, so the checkout that running jobs read is never modified.
set -euo pipefail
TA=${TA_ROOT:-$HOME/scratch/toolagent}
MAIN=$TA/repo
WT=$TA/repo-recovery
git -C "$MAIN" fetch -q https://github.com/arihanth26/ToolAgent.git feature/phase2-alignment-evaluation-serving
REV=$(git -C "$MAIN" rev-parse FETCH_HEAD)
if [[ -d $WT ]]; then git -C "$WT" checkout -q --detach "$REV"; else git -C "$MAIN" worktree add -q --detach "$WT" "$REV"; fi
for d in processed raw; do
  mkdir -p "$MAIN/data/$d"
  [[ -e $WT/data/$d ]] || ln -s "$MAIN/data/$d" "$WT/data/$d"
done
cd "$WT"
source "$TA/venv/bin/activate"
export PYTHONPATH="$WT/src"
echo "[recover] commit $(git rev-parse --short HEAD)"
if [[ ${1:-} == --submit ]]; then
  python cluster/validate_queue.py submit --yes --queue cluster/waves/wave2_recovery.yaml
else
  python cluster/validate_queue.py plan --queue cluster/waves/wave2_recovery.yaml
fi
