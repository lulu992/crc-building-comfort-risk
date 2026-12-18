#!/bin/bash
#SBATCH --job-name=hcin-p1
#SBATCH --partition=dg50
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-29%2            # 15 base (rbc/demand_follow/sac x5 seeds) + 15 ours (5 seeds x 3 alphas)
#SBATCH --output=/data$HOME/hcin-smartgrid/logs/%x_%A_%a.out

set -euo pipefail
ROOT=/data$HOME/hcin-smartgrid
PY="$ROOT/envs/cl/bin/python"
BASE=(rbc demand_follow sac); SEEDS=(0 1 2 3 4); ALPHAS=(0.1 0.15 0.2)
i=$SLURM_ARRAY_TASK_ID

if [ "$i" -lt 15 ]; then
    ALGO=${BASE[$(( i / 5 ))]}; SEED=${SEEDS[$(( i % 5 ))]}; ALPHA=0.1
else
    j=$(( i - 15 )); ALGO=ours; SEED=${SEEDS[$(( j / 3 ))]}; ALPHA=${ALPHAS[$(( j % 3 ))]}
fi

echo "[$i] algo=$ALGO seed=$SEED alpha=$ALPHA host=$(hostname) $(date)"
"$PY" -u "$ROOT/code/experiments/train_eval.py" \
    --algo "$ALGO" --seed "$SEED" --schema citylearn_challenge_2023_phase_1 \
    --alpha "$ALPHA" --train_episodes 25 --n_lambda 11 \
    --output_dir "$ROOT/results_grid"
