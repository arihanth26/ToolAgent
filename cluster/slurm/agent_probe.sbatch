#!/bin/bash
#SBATCH -J ta-probe
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:30:00
# Phase 3 experiment: does an inference-time change fix the early-stop behaviour found in forensics-before?
# Conditions, identical for base/sft/dpo/grpo: system prompt "default" (unchanged) vs "continuation" (one added
# sentence), both with max_tokens 1024 (the 384 limit cut two base answers off). Suites: the 8 workflows (the cases
# the behaviour was found on, so a development set) and the 11 developer-authored probes (not used to design the
# change). Last, ONE regression pass over the sealed benchmark suites for the continuation variant, with the default prompt
# run through the same stack as its baseline; no further variants will be run on them.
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
( source "$VENV_VLLM/bin/activate"; eval "$CMD" ) > "$OUT/vllm.log" 2>&1 &
SPID=$!
for i in $(seq 1 180); do curl -sf localhost:8001/v1/models >/dev/null && break; sleep 5; done
curl -sf localhost:8001/v1/models > "$OUT/models.json" || { kill $SPID; echo "vLLM did not start"; exit 5; }
MODELS=$(python -c "import json;print(' '.join(m['id'] for m in json.load(open('$OUT/models.json'))['data']))")
F=scripts/benchmark/agent_forensics.py
for m in $MODELS; do
  for v in default continuation; do
    python $F inproc --model "$m" --variant $v --max-tokens 1024 --repeats 2 --suite workflows --out "$OUT/inproc-wf-$m-$v.jsonl" || echo "failed: wf $m $v"
    python $F inproc --model "$m" --variant $v --max-tokens 1024 --repeats 1 --suite probes --out "$OUT/inproc-probes-$m-$v.jsonl" || echo "failed: probes $m $v"
    python $F stepwise --model "$m" --variant $v --max-tokens 1024 --out "$OUT/stepwise-$m-$v.jsonl" || echo "failed: stepwise $m $v"
  done
done
for m in $MODELS; do
  for v in default continuation; do
    python scripts/evaluate/run_benchmark.py --policy openai --openai-base-url http://localhost:8001 --openai-model "$m" \
      --system-prompt $v --concurrency 16 --run-id "$v-$m" --out "$OUT/sealed" || echo "failed: sealed $v $m"
  done
done
kill $SPID; wait $SPID 2>/dev/null || true
echo "[probe] done"
