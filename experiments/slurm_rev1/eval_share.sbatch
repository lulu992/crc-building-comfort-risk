#!/bin/bash
#SBATCH -p sharing
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Evaluations of several seeds of one setting on the sharing partition (1-hour limit): every counterfactual group and
# every (chained configuration, target) is its own single-thread process, each well under one hour. Outputs that
# already exist are skipped, so a rerun only does what is missing. Usage: --export=ALL,S=<M|T>,SEEDS="0 1 2"
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=~/hcsg/logs/rev1; mkdir -p $L
pids=()
for SEED in $SEEDS; do
  COMMON="--setting $S --seed $SEED --model_dir $R/models --prep_dir $R/prep"
  for G in lam est est085 est115 estnoop cost lagrdi; do
    [ -f $R/counterfactual/cf_${S}_seed${SEED}_${G}.json ] && continue
    timeout 58m python experiments/rev1_counterfactual.py $COMMON --only $G --output_dir $R/counterfactual \
      > $L/cf_${S}_${SEED}_${G}.log 2>&1 &
    pids+=($!)
  done
  for CFG in "sac exact ideal" "sac arx ideal" "sac arxnoise ideal" "sac exact est" "sac arx est" "sac arxnoise est" \
             "lagrdi exact ideal" "cost exact ideal"; do
    set -- $CFG
    for A in 0.10 0.15 0.20 0.25 0.30; do
      TAG=${S}_seed${SEED}_$1_$2_$3_a$A
      [ -f $R/chained/rs_${TAG}.json ] && continue
      timeout 58m python experiments/rev1_chained.py $COMMON --family $1 --twin $2 --anchor $3 --alphas $A \
        --output_dir $R/chained > $L/rs_${TAG}.log 2>&1 &
      pids+=($!)
    done
  done
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "processes: ${#pids[@]}, rc=$rc"
grep -l "Traceback" $L/*_${S}_*.log 2>/dev/null | head || true
exit $rc
