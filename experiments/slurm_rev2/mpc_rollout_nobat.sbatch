#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 02:00:00
# Cooling-only MPC family (rev2_mpc_rollout.py --no_battery --tag _nobat): battery idle, as in the anchor. One
# single-thread process per theta. Existing outputs are skipped.
# Usage: sbatch -o <log> --export=ALL,S=<M|T>,OUT=<dir> experiments/slurm_rev2/mpc_rollout_nobat.sbatch
set -euo pipefail
cd ~/hcsg/code_rev2_mpc; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
pids=()
for TH in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do
  f=$OUT/mpc_${S}_eval_mpc_th${TH}_nobat.json
  [ -f $f ] && { echo "skip $f"; continue; }
  python experiments/rev2_mpc_rollout.py --setting $S --theta $TH --no_battery --tag _nobat --prep_dir $R/prep \
    --cf_dir $R/counterfactual --output_dir $OUT > $L/mpc_${S}_th${TH}_nobat.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/mpc_${S}_*_nobat.log || true
exit $rc
