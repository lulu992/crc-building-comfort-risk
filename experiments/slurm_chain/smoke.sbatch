#!/bin/bash
#SBATCH -J x_chsm
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Mechanics-only smoke test (discarded): 24-day periods (one 7-day week after a 14-day window), 2 training episodes
set -e
cd ~/hcsg/code_chain; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
O=~/hcsg/smoke_chain; rm -rf $O; mkdir -p $O
python experiments/chained_eval.py --setting M --seed 0 --train_episodes 2 --days 24 --output_dir $O 2>&1 | grep -v "^INFO"
python experiments/rolling_eval_tx_nm.py --seed 0 --n_buildings 3 --train_episodes 2 --days 24 --output_dir $O --chained_dir $O 2>&1 | grep -v "^INFO"
python experiments/analyze_chained.py $O | tail -20
