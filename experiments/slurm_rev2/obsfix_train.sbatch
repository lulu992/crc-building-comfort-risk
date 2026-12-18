#!/bin/bash
#SBATCH -p short
#SBATCH -c 20
#SBATCH --mem=60G
#SBATCH -t 2-00:00:00
# Option B: train the grid SAC with the observation correction for seeds 0-9 of one setting (10 processes, 2 threads
# each). Existing models are skipped. Usage: --export=ALL,S=<M|T>,CODE=<dir>
set -euo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
M=~/hcsg/rev2/models_obsfix; L=~/hcsg/rev2/obsfix/logs; mkdir -p $M $L
echo "code $CODE_COMMIT setting $S host $(hostname)"
pids=()
for SEED in 0 1 2 3 4 5 6 7 8 9; do
  [ -f $M/${S}_seed${SEED}_grid.json ] && { echo "skip seed $SEED"; continue; }
  python experiments/rev2_obsfix_train.py --setting $S --seed $SEED --kind grid --model_dir $M > $L/train_${S}_${SEED}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|obs_fix recorded\|Error\|Traceback" $L/train_${S}_*.log || true
exit $rc
