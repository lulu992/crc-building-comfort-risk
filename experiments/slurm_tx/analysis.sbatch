#!/bin/bash
#SBATCH -J x_txan
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Analysis of setting T into results_tx/ANALYSIS.json; headline summary next to M (read-only use of results_rolling).
# Check that the generalised analyze_rolling.py reproduces M: rerun it on a COPY of results_rolling and compare.
set -e
cd ~/hcsg/code_tx; source ~/hcsg/envs/cl/bin/activate
python experiments/analyze_rolling.py ~/hcsg/results_tx > ~/hcsg/results_tx/analysis_stdout.txt
python experiments/summarize_tx.py ~/hcsg/results_rolling ~/hcsg/results_tx > /dev/null
CHK=~/hcsg/check_M_reanalysis; rm -rf $CHK; mkdir -p $CHK
cp ~/hcsg/results_rolling/rolling_*.json ~/hcsg/results_rolling/lagrangian_M_seed*.json ~/hcsg/results_rolling/ablation_noop_*.json $CHK/
mkdir -p $CHK/lagr_sens; cp ~/hcsg/results_rolling/lagr_sens/*.json $CHK/lagr_sens/ 2>/dev/null || true
python experiments/analyze_rolling.py $CHK > /dev/null
python - <<'PY'
import json, os
a = json.load(open(os.path.expanduser("~/hcsg/results_rolling/ANALYSIS.json")))
b = json.load(open(os.path.expanduser("~/hcsg/check_M_reanalysis/ANALYSIS.json")))
print("M/X re-analysis identical to existing ANALYSIS.json:", a == b)
PY
