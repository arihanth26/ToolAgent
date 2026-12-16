#!/bin/bash
#SBATCH -J ta-serving
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
# Experiment 6 on one GPU node: start vLLM (base + all *completed* adapters) from the dedicated vLLM venv,
# wait for health, run the concurrency sweep and the quality check, then stop the server. Repeats for fp8.
# Args: <out_dir>
source cluster/slurm/env.sh
OUT=${1:?out dir}
VENV_VLLM="$TA_ROOT/venv-vllm"
[[ -x "$VENV_VLLM/bin/vllm" ]] || { echo "vLLM venv missing: see cluster/README_RUNBOOK.md (setup_vllm_env.sh)"; exit 3; }
run_config () {
  local LABEL=$1; shift
  local CMD; CMD=$(python -m toolagent.serving.vllm_server --print "$@" | tail -1)
  echo "[serving] $LABEL: $CMD"
  ( source "$VENV_VLLM/bin/activate"; eval "$CMD" ) > "$OUT/vllm-$LABEL.log" 2>&1 &
  local SPID=$!
  for i in $(seq 1 180); do curl -sf localhost:8001/v1/models >/dev/null && break; sleep 5; done
  curl -sf localhost:8001/v1/models > "$OUT/models-$LABEL.json" || { kill $SPID; return 1; }
  MODELS=$(python -c "import json;print(' '.join('--models '+m['id'] for m in json.load(open('$OUT/models-$LABEL.json'))['data']))")
  MIXED=$(python -c "import json;ids=[m['id'] for m in json.load(open('$OUT/models-$LABEL.json'))['data'] if m['id']!='base'];print('--models '+','.join(ids) if len(ids)>1 else '')")
  python scripts/benchmark/serving_benchmark.py --url http://localhost:8001 --label "$LABEL" $MODELS $MIXED --out "$OUT/$LABEL"
  for m in $(python -c "import json;print(' '.join(m['id'] for m in json.load(open('$OUT/models-$LABEL.json'))['data']))"); do
    python scripts/evaluate/run_benchmark.py --policy openai --openai-base-url http://localhost:8001 --openai-model "$m" \
      --suites test --run-id "serving-$LABEL-$m" --out "$OUT/quality"
  done
  kill $SPID; wait $SPID 2>/dev/null || true
}
mkdir -p "$OUT"
run_config bf16
run_config fp8 --quantization fp8
python scripts/benchmark/report_serving.py --inputs "$OUT"/*/summary.json --out "$OUT/report"
