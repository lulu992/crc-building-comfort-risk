#!/bin/bash
#SBATCH --job-name=hcin-stress
#SBATCH --partition=dg50
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-14%2            # stress scenario: 5 methods x 3 seeds, alpha=0.1
#SBATCH --output=/data$HOME/hcin-smartgrid/logs/%x_%A_%a.out

set -euo pipefail
ROOT=/data$HOME/hcin-smartgrid
PY="$ROOT/envs/cl/bin/python"
ALGOS=(sac lagrangian demand_follow ours ours)
CONDF=("" "" "" "" "--conditional")
SEEDS=(0 1 2)
i=$SLURM_ARRAY_TASK_ID
ai=$(( i / 3 )); SEED=${SEEDS[$(( i % 3 ))]}
ALGO=${ALGOS[$ai]}; COND=${CONDF[$ai]}

echo "[$i] algo=$ALGO$COND seed=$SEED STRESS host=$(hostname) $(date)"
"$PY" -u "$ROOT/code/experiments/train_eval.py" \
    --algo "$ALGO" --seed "$SEED" --schema citylearn_challenge_2023_phase_1 \
    --alpha 0.1 --train_episodes 25 --n_lambda 11 --stress $COND \
    --output_dir "$ROOT/results_stress"
