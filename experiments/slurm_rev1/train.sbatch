#!/bin/bash
#SBATCH -p short
#SBATCH -c 24
#SBATCH --mem=48G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out
# Train the six controllers of one (setting, seed) in parallel: grid, cost, lagrdi0.05/0.10/0.20/0.30.
# Usage: sbatch -J r1tr_<S><seed> --export=ALL,S=<M|T>,SEED=<n> train.sbatch
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
M=~/hcsg/rev1/models; mkdir -p $M ~/hcsg/logs/rev1
pids=()
for K in grid cost lagrdi0.05 lagrdi0.10 lagrdi0.20 lagrdi0.30; do
  if [ -f $M/${S}_seed${SEED}_${K}.json ]; then echo "skip $K (done)"; continue; fi
  python experiments/rev1_train.py --setting $S --seed $SEED --kind $K --model_dir $M \
    > ~/hcsg/logs/rev1/train_${S}_${SEED}_${K}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|error" ~/hcsg/logs/rev1/train_${S}_${SEED}_*.log | grep -v "^INFO" || true
exit $rc
