#!/bin/bash
#SBATCH -J ta-data
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
# CPU job: rebuild processed dataset + manifests from the pinned source revision.
source cluster/slurm/env.sh
python scripts/data/build_dataset.py --config "${1:-configs/datasets/glaive_v2.yaml}"
python scripts/data/build_internal_eval.py
