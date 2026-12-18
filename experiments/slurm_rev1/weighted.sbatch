#!/bin/bash
#SBATCH -J rev1_weighted
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Covariate-shift weighted CRC (offline, no simulation): covariates, then the analysis.
# Usage: --export=ALL,NB=<n_boot or empty>,OUT=<json>
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; O=$R/weighted; mkdir -p $O
[ -f $O/COVARIATES.json ] || python experiments/rev1_weighted_covariates.py $R/prep $R/offline/WEATHER_LOAD.json \
  $O/COVARIATES.json 2>&1 | grep -v "^INFO"
python experiments/rev1_weighted_analyze.py $R $O/COVARIATES.json $R/offline/WEATHER_LOAD.json $R/ANALYSIS_R1.json \
  $OUT ${NB:-}
echo DONE
