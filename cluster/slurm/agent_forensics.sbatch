#!/bin/bash
#SBATCH -J ta-forensics
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:45:00
# Phase 3: traced end-to-end workflow runs on one GPU node. Starts vLLM (base + sft/dpo/grpo adapters), then for every
# model: provenance record, in-process agent runs, teacher-forced stepwise decisions, and the HTTP API path at
# concurrency 1, 4 and 16 with full per-attempt traces. Writes to a NEW directory; earlier results are never touched.
# Args: <out_dir>
source cluster/slurm/env.sh
export PYTHONPATH="$REPO_DIR/src"
OUT=${1:?out dir}
VENV_VLLM="$TA_ROOT/venv-vllm"
[[ -x "$VENV_VLLM/bin/vllm" ]] || { echo "vLLM venv missing"; exit 3; }
[[ -e $OUT ]] && { echo "refusing to reuse existing $OUT"; exit 4; }
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt" 2>/dev/null || true
CMD=$(python -m toolagent.serving.vllm_server --print | tail -1)
echo "[forensics] $CMD"
( source "$VENV_VLLM/bin/activate"; eval "$CMD" ) > "$OUT/vllm.log" 2>&1 &
SPID=$!
for i in $(seq 1 180); do curl -sf localhost:8001/v1/models >/dev/null && break; sleep 5; done
curl -sf localhost:8001/v1/models > "$OUT/models.json" || { kill $SPID; echo "vLLM did not start"; exit 5; }
MODELS=$(python -c "import json;print(' '.join(m['id'] for m in json.load(open('$OUT/models.json'))['data']))")
echo "[forensics] models: $MODELS"
ADAPTERS=$(python - <<'PY'
import os, yaml
cfg = yaml.safe_load(open("configs/serving/adapters.yaml"))
print(" ".join(f"--adapter {a['name']}={os.path.expandvars(a['path'])}" for a in cfg["adapters"]))
PY
)
python scripts/benchmark/agent_forensics.py meta --url http://localhost:8001 $ADAPTERS --out "$OUT/meta.json" || echo "[forensics] meta failed"
for m in $MODELS; do
  python scripts/benchmark/agent_forensics.py inproc --model "$m" --repeats 2 --out "$OUT/inproc-$m.jsonl" || echo "[forensics] inproc failed: $m"
  python scripts/benchmark/agent_forensics.py stepwise --model "$m" --out "$OUT/stepwise-$m.jsonl" || echo "[forensics] stepwise failed: $m"
  TOOLAGENT_POLICY=openai TOOLAGENT_OPENAI_BASE_URL=http://localhost:8001 TOOLAGENT_OPENAI_MODEL="$m" \
    python -m uvicorn toolagent.serving.api:app --port 8000 > "$OUT/api-$m.log" 2>&1 &
  APID=$!
  for i in $(seq 1 60); do curl -sf localhost:8000/health >/dev/null && break; sleep 2; done
  python scripts/benchmark/agent_load_test.py --api http://localhost:8000 --concurrency 1,4,16 --repeats 5 \
    --traces "$OUT/api-$m.jsonl" --out "$OUT/agent_load-$m.json" || echo "[forensics] api path failed: $m"
  kill $APID; wait $APID 2>/dev/null || true
done
kill $SPID; wait $SPID 2>/dev/null || true
echo "[forensics] done"
