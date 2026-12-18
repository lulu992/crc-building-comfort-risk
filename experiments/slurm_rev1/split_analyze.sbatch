#!/bin/bash
#SBATCH -J rev1_split_an
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:59:00
#SBATCH -o logs/%x-%j.out
# Offline split-calibrated fallback analysis (rev1_split_analyze.py, no simulation). Partition given at submission
# (sharing when fewer than 4 own jobs are there, else short).
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python experiments/rev1_split_analyze.py ~/hcsg/rev1 ~/hcsg/rev1/ladder ~/hcsg/rev1/ladder/SPLIT_R1.json \
  ~/hcsg/rev1/ANALYSIS_R1.json
