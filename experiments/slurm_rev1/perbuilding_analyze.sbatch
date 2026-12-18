#!/bin/bash
#SBATCH -J rev1_pb_an
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
# Offline per-building calibration analysis (rev1_perbuilding_analyze.py, no simulation).
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export PYTHONDONTWRITEBYTECODE=1
R=~/hcsg/rev1; mkdir -p $R/perbuilding
python experiments/rev1_perbuilding_analyze.py $R $R/ladder $R/perbuilding/PERBUILDING_R1.json \
  $R/ANALYSIS_R1.json $R/ladder/SPLIT_R1.json
