#!/bin/bash
#SBATCH -J ta-cont
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH --signal=B:TERM@600
# Phase 3B: ONE job on ONE A40. Does targeted multi-step continuation training reduce premature stopping?
#   0. record resources and the provenance of the starting adapter (never modified: its hash is checked after training)
#   1. rebuild the continuation data deterministically and verify it against the committed manifest; build both mixtures
#   2. preflight: a 2-step run of the treatment config (aborts the job early if the training code path is broken)
#   3. train treatment, then the matched control (same replay, same size, same hyperparameters, seed 42)
#   4. serve base + sft + treat + ctrl in one vLLM server (identical decoding for all) and evaluate, in priority order:
#      held-out multi-step workflows, teacher-forced decisions, original 7 workflows, 11 probes, sealed suites (once)
# Args: <tag>   (output: $TA_ROOT/runs/continuation/eval-<tag>)
source cluster/slurm/env.sh
export PYTHONPATH="$REPO_DIR/src"
TAG=${1:?tag}
RUNS="$TA_ROOT/runs/continuation"
OUT="$RUNS/eval-$TAG"
SFT_DIR="$TA_ROOT/runs/sft/w1-lora-r16-gds-s35"
VENV_VLLM="$TA_ROOT/venv-vllm"
[[ -x "$VENV_VLLM/bin/vllm" ]] || { echo "vLLM venv missing"; exit 3; }
[[ -e $OUT ]] && { echo "refusing to reuse existing $OUT"; exit 4; }
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"

echo "== 0. resources and provenance"
{ date; nvidia-smi; df -h "$TA_ROOT" "$HOME"; python --version; pip list 2>/dev/null | grep -iE "^(torch|transformers|peft|trl|vllm|datasets) "; } > "$OUT/resources-start.txt" 2>&1 || true
sha256sum "$SFT_DIR/adapter/adapter_model.safetensors" "$SFT_DIR/adapter/adapter_config.json" > "$OUT/sft-adapter.sha256"
cp "$SFT_DIR/summary.json" "$OUT/sft-summary.json" 2>/dev/null || true
cp "$SFT_DIR/run.json" "$OUT/sft-run.json" 2>/dev/null || true
cp data/processed/mixtures/gds_s35/manifest.json "$OUT/gds_s35-manifest.json" 2>/dev/null || true
HF_HUB_OFFLINE=1 python - <<'PY' > "$OUT/tokenizer-and-template.json"
import hashlib, json
from transformers import AutoTokenizer
from toolagent.models.config import load_model_config
from toolagent.data.formatting import DEFAULT_SYSTEM_PROMPT
m = load_model_config("configs/models/qwen3_4b_instruct_2507.yaml")
t = AutoTokenizer.from_pretrained(m.hf_id, revision=m.revision)
print(json.dumps({"hf_id": m.hf_id, "revision": m.revision, "chat_template_sha256": hashlib.sha256((t.chat_template or "").encode()).hexdigest(),
                  "vocab_size": len(t), "system_prompt_sha256": hashlib.sha256(DEFAULT_SYSTEM_PROMPT.encode()).hexdigest(),
                  "eval_decoding": "greedy temperature 0, max_tokens 1024, max_steps 8 (held-out) / 6 (original workflows)"}, indent=1))
PY
SFT_HASH_BEFORE=$(sha256sum "$SFT_DIR/adapter/adapter_model.safetensors" | cut -d' ' -f1)

echo "== 1. data"
python scripts/data/build_continuation.py --out data/processed/continuation --check-manifest
python scripts/data/build_continuation_mixtures.py --report "$OUT/mixtures.json"
# The real-tokenizer length/masking validation takes about 15 CPU minutes, so it was run once on the login node
# (same commit, same data hashes) and its report is copied here instead of burning GPU time on it.
if [[ -s "$TA_ROOT/runs/continuation-prep-tokenization.json" ]]; then
  cp "$TA_ROOT/runs/continuation-prep-tokenization.json" "$OUT/tokenization-check.json"
else
  HF_HUB_OFFLINE=1 python scripts/data/validate_continuation_tokenization.py --out "$OUT/tokenization-check.json"
fi
cp reports/reliability/continuation_data/{composition,leakage,manifest}.json "$OUT/"

echo "== 2. preflight (2 steps, treatment config)"
python scripts/train/train_sft.py --config configs/training/continuation/cont-treat.yaml --run-name "preflight-$TAG" --max-steps 2
python - <<PY
import json, sys
s = json.load(open("$RUNS/preflight-$TAG/summary.json"))
ok = s["status"] == "completed" and s["init_adapter"]["unchanged_after_training"] and set(s["eval_loss_by_group"]) == {"continuation", "replay"}
print("preflight", "OK" if ok else "FAILED", s["global_steps"], s["eval_loss_by_group"])
sys.exit(0 if ok else 5)
PY
cp "$RUNS/preflight-$TAG/summary.json" "$OUT/preflight-summary.json"

echo "== 3. training"
train() {
  python scripts/train/train_sft.py --config "$1" &
  local pid=$!
  set +e
  trap 'echo "[sbatch] forwarding SIGTERM to trainer"; kill -TERM $pid' TERM
  while kill -0 $pid 2>/dev/null; do wait $pid; done
  wait $pid; local rc=$?
  trap - TERM
  set -e
  return $rc
}
train configs/training/continuation/cont-treat.yaml
train configs/training/continuation/cont-ctrl.yaml
for a in treat ctrl; do
  cp "$RUNS/cont-$a-s42/summary.json" "$OUT/train-$a-summary.json"
  cp "$RUNS/cont-$a-s42/metrics.jsonl" "$OUT/train-$a-metrics.jsonl" 2>/dev/null || true
done
SFT_HASH_AFTER=$(sha256sum "$SFT_DIR/adapter/adapter_model.safetensors" | cut -d' ' -f1)
echo "sft adapter before=$SFT_HASH_BEFORE after=$SFT_HASH_AFTER" | tee "$OUT/sft-adapter-unchanged.txt"
[[ "$SFT_HASH_BEFORE" == "$SFT_HASH_AFTER" ]] || { echo "SFT ADAPTER CHANGED"; exit 6; }

echo "== 4. serving and evaluation"
CMD=$(python -m toolagent.serving.vllm_server --config configs/serving/adapters_continuation.yaml --print | tail -1)
( source "$VENV_VLLM/bin/activate"; eval "$CMD" ) > "$OUT/vllm.log" 2>&1 &
SPID=$!
for i in $(seq 1 180); do curl -sf localhost:8001/v1/models >/dev/null && break; sleep 5; done
curl -sf localhost:8001/v1/models > "$OUT/models.json" || { kill $SPID; echo "vLLM did not start"; exit 7; }
MODELS="base sft treat ctrl"
for m in $MODELS; do
  python -c "import json,sys;ids=[x['id'] for x in json.load(open('$OUT/models.json'))['data']];sys.exit(0 if '$m' in ids else 1)" || { kill $SPID; echo "model $m not served"; exit 8; }
done
F=scripts/benchmark/agent_forensics.py
H=scripts/benchmark/heldout_eval.py
for m in $MODELS; do
  python $H agent --model "$m" --split holdout --concurrency 16 --out "$OUT/agent-$m.jsonl" || echo "failed: agent $m"
done
for m in $MODELS; do
  python $H decisions --model "$m" --split holdout --concurrency 16 --out "$OUT/dec-$m.jsonl" || echo "failed: decisions $m"
done
for m in $MODELS; do
  python $F inproc --model "$m" --variant default --max-tokens 1024 --repeats 2 --suite workflows --out "$OUT/wf7-$m.jsonl" || echo "failed: wf7 $m"
  python $F inproc --model "$m" --variant default --max-tokens 1024 --repeats 1 --suite probes --out "$OUT/probes-$m.jsonl" || echo "failed: probes $m"
done
for m in $MODELS; do
  python scripts/evaluate/run_benchmark.py --policy openai --openai-base-url http://localhost:8001 --openai-model "$m" \
    --system-prompt default --concurrency 16 --run-id "default-$m" --out "$OUT/sealed" || echo "failed: sealed $m"
done
kill $SPID; wait $SPID 2>/dev/null || true
nvidia-smi --query-gpu=memory.used,memory.total --format=csv > "$OUT/resources-end.txt" 2>&1 || true

echo "== 5. analysis"
python scripts/benchmark/continuation_analyze.py "$OUT" --examples data/processed/continuation/eval_holdout.jsonl > "$OUT/analyze.log" 2>&1 || echo "analysis failed (raw files are intact)"
echo "[continuation] done: $OUT"
