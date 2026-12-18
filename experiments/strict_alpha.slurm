#!/bin/bash
#SBATCH --job-name=hcin-strict
#SBATCH --partition=dg50
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-17%2            # strict alpha demo: ours {marginal,conditional} x 3 alphas x 3 seeds
#SBATCH --output=/data$HOME/hcin-smartgrid/logs/%x_%A_%a.out

set -euo pipefail
ROOT=/data$HOME/hcin-smartgrid
PY="$ROOT/envs/cl/bin/python"
CONDF=("" "--conditional")            # idx 0-8 marginal, 9-17 conditional
ALPHAS=(0.03 0.05 0.075); SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
vi=$(( i / 9 )); rem=$(( i % 9 )); ai=$(( rem / 3 )); si=$(( rem % 3 ))
COND=${CONDF[$vi]}; ALPHA=${ALPHAS[$ai]}; SEED=${SEEDS[$si]}

echo "[$i] ours$COND seed=$SEED alpha=$ALPHA host=$(hostname) $(date)"
"$PY" -u "$ROOT/code/experiments/train_eval.py" \
    --algo ours --seed "$SEED" --schema citylearn_challenge_2023_phase_1 \
    --alpha "$ALPHA" --train_episodes 25 --n_lambda 21 $COND \
    --output_dir "$ROOT/results_strict"
