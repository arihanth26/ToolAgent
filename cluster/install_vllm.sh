#!/bin/bash
# Installs vLLM into $HOME (scratch is near its quota) and links it where serving_bench.sbatch looks for it.
# Login-node script (needs internet); uses the training venv only for its Python interpreter.
set -euo pipefail
TA=${TA_ROOT:-$HOME/scratch/toolagent}
V=$HOME/venv-vllm
[[ ! -e $TA/venv-vllm || -L $TA/venv-vllm ]] || { echo "$TA/venv-vllm exists and is not a link; nothing done"; exit 3; }
"$TA/venv/bin/python" -m venv "$V"
"$V/bin/pip" install --no-cache-dir --upgrade pip
"$V/bin/pip" install --no-cache-dir vllm==0.35.0
test -x "$V/bin/vllm"
"$V/bin/pip" freeze > "$V/freeze.txt"
ln -sfn "$V" "$TA/venv-vllm"
du -sh "$V"
echo "[install] done"
