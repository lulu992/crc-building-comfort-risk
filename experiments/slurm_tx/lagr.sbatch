#!/bin/bash
#SBATCH -J x_txl
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 1-12:00:00
#SBATCH --array=0-9
#SBATCH -o logs/%x-%A_%a.out
set -e
cd ~/hcsg/code_tx; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
SEED=$SLURM_ARRAY_TASK_ID; OUT=~/hcsg/results_tx; NB=${NB:-20}
[ -f $OUT/lagrangian_T_seed${SEED}.json ] && { echo exists; exit 0; }
python experiments/lagrangian_eval_tx.py --seed $SEED --n_buildings $NB --train_episodes 25 --output_dir $OUT 2>&1 | grep -v "^INFO"
