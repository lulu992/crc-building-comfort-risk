#!/bin/bash
#SBATCH --job-name=hcin-marl
#SBATCH --partition=dg50
#SBATCH --gres=gpu:1              # dg50 QOS REQUIRES a GPU or job stays PENDING (QOSMinGRES)
#SBATCH --cpus-per-task=2         # SAC is light; small request schedules faster on a busy cluster
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-59%6            # 4 algos x 5 seeds x 3 schemas = 60 runs, <=6 concurrent
#SBATCH --output=/data$HOME/hcin-smartgrid/logs/%x_%A_%a.out

set -euo pipefail
ROOT=/data$HOME/hcin-smartgrid
mkdir -p "$ROOT/logs" "$ROOT/results"
PY="$ROOT/envs/cl/bin/python"

ALGOS=(rbc demand_follow sac ours)
SEEDS=(0 1 2 3 4)
SCHEMAS=(citylearn_challenge_2023_phase_1 \
         citylearn_challenge_2023_phase_2_local_evaluation \
         citylearn_challenge_2023_phase_3_1)

i=$SLURM_ARRAY_TASK_ID
n_seeds=${#SEEDS[@]}; n_algos=${#ALGOS[@]}
schema_idx=$(( i / (n_algos * n_seeds) ))
rem=$(( i % (n_algos * n_seeds) ))
algo_idx=$(( rem / n_seeds ))
seed_idx=$(( rem % n_seeds ))
ALGO=${ALGOS[$algo_idx]}; SEED=${SEEDS[$seed_idx]}; SCHEMA=${SCHEMAS[$schema_idx]}

echo "[$i] algo=$ALGO seed=$SEED schema=$SCHEMA host=$(hostname) $(date)"
"$PY" -u "$ROOT/code/experiments/train_eval.py" \
    --algo "$ALGO" --seed "$SEED" --schema "$SCHEMA" \
    --alpha 0.1 --train_episodes "${TRAIN_EPISODES:-30}" \
    --output_dir "$ROOT/results"
