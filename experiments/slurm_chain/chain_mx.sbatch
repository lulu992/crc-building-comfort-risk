#!/bin/bash
#SBATCH -J x_chmx
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH --array=0-19
#SBATCH -o logs/%x-%A_%a.out
# Chained deployment, settings M (tasks 0-9) and X/M3 (tasks 10-19), docs/PLAN_chained.md
set -e
cd ~/hcsg/code_chain; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
SETS=(M X); S=${SETS[$((SLURM_ARRAY_TASK_ID / 10))]}; SEED=$((SLURM_ARRAY_TASK_ID % 10)); OUT=~/hcsg/results_chained
[ -f $OUT/chained_${S}_seed${SEED}.json ] && { echo exists; exit 0; }
python experiments/chained_eval.py --setting $S --seed $SEED --train_episodes 25 --output_dir $OUT 2>&1 | grep -v "^INFO"
