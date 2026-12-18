#!/bin/bash
#SBATCH -J x_cha
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Analysis: uniform T (analyze_rolling on results_tx_nm, Lagrangian merged from results_tx_nomonth) and chained runs
set -e
cd ~/hcsg/code_chain; source ~/hcsg/envs/cl/bin/activate
python experiments/merge_lagr_nomonth_tx.py ~/hcsg/results_tx_nomonth ~/hcsg/results_tx_nm
cp -n ~/hcsg/results_tx/WEATHER.json ~/hcsg/results_tx_nm/ 2>/dev/null || true
python experiments/analyze_rolling.py ~/hcsg/results_tx_nm > ~/hcsg/results_tx_nm/analysis_stdout.txt
python experiments/analyze_chained.py ~/hcsg/results_chained ~/hcsg/results_rolling/ANALYSIS.json > ~/hcsg/results_chained/analysis_stdout.txt
tail -3 ~/hcsg/results_chained/analysis_stdout.txt
