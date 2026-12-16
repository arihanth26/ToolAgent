#!/bin/bash
#SBATCH -J ta-job
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --signal=B:TERM@300
# Generic queue job: run_python.sbatch <script.py> [args...]. Submitted by cluster/validate_queue.py, which sets
# -J/-t/--gres/-c/--mem/-p from cluster/experiment_queue.yaml and cluster/pace-ice.env. TA_NPROC>1 -> torchrun (DDP).
# Only allow-listed script directories may run (no arbitrary commands). SIGTERM 5 min before walltime is
# forwarded to the trainer, which checkpoints and exits; resubmitting the same job resumes.
source cluster/slurm/env.sh
SCRIPT=$1; shift
case "$SCRIPT" in
  scripts/train/*.py|scripts/evaluate/*.py|scripts/data/*.py|scripts/benchmark/*.py|scripts/experiments/*.py) ;;
  *) echo "refusing to run non-allow-listed script: $SCRIPT"; exit 2;;
esac
NPROC=${TA_NPROC:-1}
echo "[queue] job=${SLURM_JOB_ID:-local} name=${SLURM_JOB_NAME:-} script=$SCRIPT nproc=$NPROC"
if [[ "$NPROC" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="$NPROC" "$SCRIPT" "$@" &
else
  python "$SCRIPT" "$@" &
fi
PID=$!
set +e
trap 'echo "[sbatch] forwarding SIGTERM"; kill -TERM $PID' TERM
while kill -0 $PID 2>/dev/null; do wait $PID; done
wait $PID; exit $?
