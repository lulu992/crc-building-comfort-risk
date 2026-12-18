#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 04:00:00
# Option B analysis: corrected vs original SAC, counterfactual protocol. Usage: --export=ALL,CODE=<dir>
set -euo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python experiments/rev2_obsfix_analyze.py ~/hcsg/rev2/obsfix ~/hcsg/rev1 ~/hcsg/rev1/ladder ~/hcsg/rev2/OBSFIX_R2.json
