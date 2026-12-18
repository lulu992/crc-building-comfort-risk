#!/bin/bash
#SBATCH -J x_txa
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -e
cd ~/hcsg/code_tx; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
python experiments/ablation_noop_tx.py --output_dir ~/hcsg/results_tx 2>&1 | grep -v "^INFO"
