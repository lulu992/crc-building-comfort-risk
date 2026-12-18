#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
# Option B realised-state summary (no simulation). Usage: --export=ALL,CODE=<dir>,SET=<MT|M>,OUT=<json>
set -euo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python experiments/rev2_obsfix_rs_summary.py ~/hcsg/rev2/obsfix/chained ~/hcsg/rev1/chained_split_pb/raw $OUT $SET
