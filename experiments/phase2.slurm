#!/bin/bash
#SBATCH --job-name=hcin-p2
#SBATCH --partition=dg50
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-24%2            # 5 methods x 5 seeds on phase_2 (cross-climate test), alpha=0.1
#SBATCH --output=/data$HOME/hcin-smartgrid/logs/%x_%A_%a.out

set -euo pipefail
ROOT=/data$HOME/hcin-smartgrid
PY="$ROOT/envs/cl/bin/python"
ALGOS=(sac lagrangian demand_follow ours ours)
CONDF=("" "" "" "" "--conditional")
SEEDS=(0 1 2 3 4)
i=$SLURM_ARRAY_TASK_ID
ai=$(( i / 5 )); SEED=${SEEDS[$(( i % 5 ))]}
ALGO=${ALGOS[$ai]}; COND=${CONDF[$ai]}

echo "[$i] algo=$ALGO$COND seed=$SEED schema=phase_2 host=$(hostname) $(date)"
"$PY" -u "$ROOT/code/experiments/train_eval.py" \
    --algo "$ALGO" --seed "$SEED" \
    --schema citylearn_challenge_2023_phase_2_local_evaluation \
    --alpha 0.1 --train_episodes 25 --n_lambda 11 $COND \
    --output_dir "$ROOT/results_phase2"
