#!/bin/bash
#SBATCH -J rev1_ladder_an
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:59:00
# Offline fallback-ladder analysis (rev1_ladder_analyze.py, no simulation). Partition and -o given at submission
# (sharing when fewer than 4 own jobs are there, else short). Usage: --export=ALL,LAD=<ladder dir>,OUTF=<json>
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HOME/hcsg/code_rev1/experiments
python ${CODE:-experiments}/rev1_ladder_analyze.py ~/hcsg/rev1 $LAD $OUTF ~/hcsg/rev1/ANALYSIS_R1.json
