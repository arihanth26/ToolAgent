#!/bin/bash
#SBATCH -J ta-agent
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
# Model-backed multi-step agent workflows (base vs adapter). Args: --model <yaml> --adapter <dir> --out <dir>
source cluster/slurm/env.sh
python scripts/evaluate/run_agent_workflows.py "$@"
