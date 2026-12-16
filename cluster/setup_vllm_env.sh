#!/bin/bash
# One-time: separate venv for vLLM so its torch pin cannot disturb the training venv. Run on a login node
# (CPU-only pip install). The exact versions installed are recorded in $TA_ROOT/venv-vllm/freeze.txt.
set -euo pipefail
source "$(dirname "$0")/pace-ice.env"
python3 -m venv "$TA_ROOT/venv-vllm"
source "$TA_ROOT/venv-vllm/bin/activate"
pip install --upgrade pip
pip install -e "$(dirname "$0")/..[serve]"      # vllm pinned in pyproject.toml ([serve] extra)
pip freeze > "$TA_ROOT/venv-vllm/freeze.txt"
