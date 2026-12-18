#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# Fit the cooling-load estimator and the ARX twin of one setting on June. Usage: --export=ALL,S=<M|T>
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
python experiments/rev1_prep.py --setting $S --out_dir ~/hcsg/rev1/prep 2>&1 | grep -v "^INFO"
