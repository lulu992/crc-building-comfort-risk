#!/bin/bash
#SBATCH -p short
#SBATCH -c 48
#SBATCH --mem=200G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out
# All evaluations of one (setting, seed) in parallel processes: the counterfactual rollouts, and the eight
# realised-state chained configurations with one process per target alpha (8 x 5 = 40 processes).
# Usage: --export=ALL,S=<M|T>,SEED=<n>
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=~/hcsg/logs/rev1; mkdir -p $L
COMMON="--setting $S --seed $SEED --model_dir $R/models --prep_dir $R/prep"
pids=()
if [ ! -f $R/counterfactual/cf_${S}_seed${SEED}.json ]; then
  OMP_NUM_THREADS=4 python experiments/rev1_counterfactual.py $COMMON --output_dir $R/counterfactual \
    > $L/cf_${S}_${SEED}.log 2>&1 &
  pids+=($!)
fi
for CFG in "sac exact ideal" "sac arx ideal" "sac arxnoise ideal" "sac exact est" "sac arx est" "sac arxnoise est" \
           "lagrdi exact ideal" "cost exact ideal"; do
  set -- $CFG
  for A in 0.10 0.15 0.20 0.25 0.30; do
    TAG=${S}_seed${SEED}_$1_$2_$3_a$A
    if [ -f $R/chained/rs_${TAG}.json ]; then echo "skip $TAG (done)"; continue; fi
    python experiments/rev1_chained.py $COMMON --family $1 --twin $2 --anchor $3 --alphas $A --output_dir $R/chained \
      > $L/rs_${TAG}.log 2>&1 &
    pids+=($!)
  done
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/cf_${S}_${SEED}.log $L/rs_${S}_seed${SEED}_*.log | grep -v "^INFO" || true
exit $rc
