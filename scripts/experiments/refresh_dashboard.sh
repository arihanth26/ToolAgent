#!/bin/bash
# Refresh the experiment dashboard from PACE (read-only): wave status on the login node -> reports/ + site data.
# Usage: scripts/experiments/refresh_dashboard.sh <user>@login-ice.pace.gatech.edu [wave1]
set -euo pipefail
HOST=$1; WAVE=${2:-wave1}
ssh -o BatchMode=yes "$HOST" "cd ~/scratch/toolagent/repo && source cluster/slurm/env.sh >/dev/null 2>&1; python scripts/experiments/wave_status.py --queue cluster/waves/$WAVE.yaml --out \$TA_ROOT/runs/status/$WAVE.json"
scp -q "$HOST:scratch/toolagent/runs/status/$WAVE.json" "reports/experiments/${WAVE}_status.json"
sed -i.bak -E 's#/home/hice1/[^/]+/scratch/toolagent#$TA_ROOT#g' "reports/experiments/${WAVE}_status.json" && rm -f "reports/experiments/${WAVE}_status.json.bak"
cp "reports/experiments/${WAVE}_status.json" frontend/public/data/waves.json
python -c "import json;d=json.load(open('reports/experiments/${WAVE}_status.json'));print(d['counts'],'GPU-h',d['gpu_hours_used'])"
