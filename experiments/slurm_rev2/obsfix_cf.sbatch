#!/bin/bash
#SBATCH -p short
#SBATCH -c 40
#SBATCH --mem=120G
#SBATCH -t 2-00:00:00
# Option B: counterfactual rollouts of the corrected SAC blend (groups lam, est, est085, est115) for seeds 0-9 of one
# setting, one single-thread process per (seed, group). Existing outputs are skipped. Usage: --export=ALL,S=<M|T>,CODE=<dir>
set -euo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
O=~/hcsg/rev2/obsfix/counterfactual; L=~/hcsg/rev2/obsfix/logs; mkdir -p $O $L
pids=()
for SEED in 0 1 2 3 4 5 6 7 8 9; do for G in lam est est085 est115; do
  [ -f $O/cf_${S}_seed${SEED}_${G}.json ] && continue
  python experiments/rev2_obsfix_counterfactual.py --setting $S --seed $SEED --model_dir ~/hcsg/rev2/models_obsfix \
    --prep_dir ~/hcsg/rev1/prep --output_dir $O --only $G > $L/cf_${S}_${SEED}_${G}.log 2>&1 &
  pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/cf_${S}_*.log | tail -45 || true
exit $rc
