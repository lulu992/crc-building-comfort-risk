#!/bin/bash
#SBATCH -J x_txnm
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 16:00:00
#SBATCH --array=0-29
#SBATCH -o logs/%x-%A_%a.out
# Setting T no-month diagnostic (analysis-plan amendment 3): task = 10 * arm + seed,
# arm 0 = comfort-weighted SAC, 1 = Lagrangian SAC tau 0.1, 2 = Lagrangian SAC tau 0.2.
set -e
cd ~/hcsg/code_tx_nomonth; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
ARMS=(cw_sac lagr_0.1 lagr_0.2)
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID / 10))]}; SEED=$((SLURM_ARRAY_TASK_ID % 10)); OUT=~/hcsg/results_tx_nomonth
[ -f $OUT/nomonth_T_${ARM}_seed${SEED}.json ] && { echo exists; exit 0; }
python experiments/nomonth_eval_tx.py --arm $ARM --seed $SEED --train_episodes 25 --output_dir $OUT 2>&1 | grep -v "^INFO"
