#!/bin/bash
#SBATCH --job-name=hcin-safe
#SBATCH --partition=dg50
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-9%2             # safe-RL baselines: {lagrangian, shielding} x 5 seeds
#SBATCH --output=/data$HOME/hcin-smartgrid/logs/%x_%A_%a.out

set -euo pipefail
ROOT=/data$HOME/hcin-smartgrid
PY="$ROOT/envs/cl/bin/python"
BASE=(lagrangian shielding); SEEDS=(0 1 2 3 4)
i=$SLURM_ARRAY_TASK_ID
ALGO=${BASE[$(( i / 5 ))]}; SEED=${SEEDS[$(( i % 5 ))]}

echo "[$i] algo=$ALGO seed=$SEED host=$(hostname) $(date)"
"$PY" -u "$ROOT/code/experiments/train_eval.py" \
    --algo "$ALGO" --seed "$SEED" --schema citylearn_challenge_2023_phase_1 \
    --alpha 0.1 --train_episodes 25 --output_dir "$ROOT/results_grid"
