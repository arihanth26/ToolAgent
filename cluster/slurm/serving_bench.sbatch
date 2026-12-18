#!/bin/bash
#SBATCH -J ta-serving
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
# Experiment 6 on one GPU node: start vLLM (base + all *completed* adapters) from the dedicated vLLM venv,
# wait for health, run the concurrency sweep and the quality check, then stop the server. Repeats for fp8.
# Args: <out_dir> [<earlier_out_dir>]  (an earlier run whose finished throughput sweeps are reused, not repeated)
source cluster/slurm/env.sh
export PYTHONPATH="$REPO_DIR/src"   # the venv may hold an editable install of another checkout
OUT=${1:?out dir}
PRIOR=${2:-}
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
  if [[ -n $PRIOR && -s $PRIOR/$LABEL/summary.json ]]; then
    echo "[serving] $LABEL: reusing the finished sweep from $PRIOR"; cp -rn "$PRIOR/$LABEL" "$OUT/"
  else
    python scripts/benchmark/serving_benchmark.py --url http://localhost:8001 --label "$LABEL" $MODELS $MIXED --out "$OUT/$LABEL"
  fi
  for m in $(python -c "import json;print(' '.join(m['id'] for m in json.load(open('$OUT/models-$LABEL.json'))['data']))"); do
    python scripts/evaluate/run_benchmark.py --policy openai --openai-base-url http://localhost:8001 --openai-model "$m" \
      --concurrency 16 --suites test --run-id "serving-$LABEL-$m" --out "$OUT/quality" \
      || echo "[serving] quality check failed for $LABEL/$m"
  done
  if [[ $LABEL == bf16 ]]; then
    for m in $(python -c "import json;print(' '.join(m['id'] for m in json.load(open('$OUT/models-$LABEL.json'))['data']))"); do
      agent_load "$m" || echo "[serving] agent load test failed for $m"
    done
  fi
  kill $SPID; wait $SPID 2>/dev/null || true
}
agent_load () {
  # whole workflows (model and tool calls) through the HTTP API, against the running vLLM server
  TOOLAGENT_POLICY=openai TOOLAGENT_OPENAI_BASE_URL=http://localhost:8001 TOOLAGENT_OPENAI_MODEL="$1" \
    python -m uvicorn toolagent.serving.api:app --port 8000 > "$OUT/api-$1.log" 2>&1 &
  local APID=$! RC=0
  for i in $(seq 1 60); do curl -sf localhost:8000/health >/dev/null && break; sleep 2; done
  python scripts/benchmark/agent_load_test.py --api http://localhost:8000 --out "$OUT/agent_load-$1.json" || RC=1
  kill $APID; wait $APID 2>/dev/null || true
  return $RC
}
mkdir -p "$OUT"
report () { python scripts/benchmark/report_serving.py --inputs "$OUT"/*/summary.json --out "$OUT/report"; }
run_config bf16
report   # keep the bf16 results even if the quantized run fails or runs out of time
run_config fp8 --quantization fp8 || echo "[serving] fp8 run failed; the report covers bf16 only"
report
