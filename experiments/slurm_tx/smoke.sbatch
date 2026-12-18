#!/bin/bash
#SBATCH -J x_txsm
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Smoke test for setting T: building selection, then 1 seed with 12-day periods (SAC needs >= batch_size 256 steps before exploration ends) and 2 training episodes.
set -e
cd ~/hcsg/code_tx; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
python experiments/select_tx_buildings.py
OUT=~/hcsg/smoke_tx; mkdir -p $OUT
python experiments/rolling_eval_tx.py --seed 0 --train_episodes 2 --days 12 --output_dir $OUT 2>&1 | grep -v "^INFO"
python experiments/ablation_noop_tx.py --output_dir $OUT 2>&1 | grep -v "^INFO"
python experiments/lagrangian_eval_tx.py --seed 0 --train_episodes 2 --days 12 --thresholds 0.1 --output_dir $OUT 2>&1 | grep -v "^INFO"
python experiments/smoke_report_tx.py $OUT
