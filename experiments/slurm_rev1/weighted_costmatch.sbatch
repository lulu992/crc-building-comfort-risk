#!/bin/bash
#SBATCH -J rev1_wcostm
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Cost-matched comparison of the covariate CRC rules (rev1_weighted_costmatch.py, offline).
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
R=~/hcsg/rev1; O=$R/weighted
python experiments/rev1_weighted_costmatch.py $R $O/COVARIATES.json $R/offline/WEATHER_LOAD.json $O/WEIGHTED_COSTMATCH_R1.json
echo DONE
