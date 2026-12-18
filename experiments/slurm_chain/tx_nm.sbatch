#!/bin/bash
#SBATCH -J x_txu
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 1-12:00:00
#SBATCH --array=0-9
#SBATCH -o logs/%x-%A_%a.out
# Setting T, uniform no-month protocol + chained deployment (docs/PLAN_T_texas.md amendment 4, docs/PLAN_chained.md)
set -e
cd ~/hcsg/code_chain; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
SEED=$SLURM_ARRAY_TASK_ID
[ -f ~/hcsg/results_chained/chained_T_seed${SEED}.json ] && { echo exists; exit 0; }
python experiments/rolling_eval_tx_nm.py --seed $SEED --n_buildings 20 --train_episodes 25 \
  --output_dir ~/hcsg/results_tx_nm --chained_dir ~/hcsg/results_chained 2>&1 | grep -v "^INFO"
