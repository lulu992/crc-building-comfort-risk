#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
# Realised-state chained MPC family with district CRC (rev2_mpc_chained.py), exact twin, alpha = 0.20, anchor
# {ideal, est}, one single-thread process each. Existing outputs are skipped.
# Usage: sbatch -o <log> --export=ALL,S=<M|T>,OUT=<dir> experiments/slurm_rev2/mpc_chained.sbatch
set -euo pipefail
cd ~/hcsg/code_rev2_mpc; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
pids=()
for AN in ideal est; do
  f=$OUT/rsmpc_${S}_${AN}_a0.20.json
  [ -f $f ] && { echo "skip $f"; continue; }
  python experiments/rev2_mpc_chained.py --setting $S --anchor $AN --alpha 0.2 --prep_dir $R/prep \
    --cf_dir $R/counterfactual --output_dir $OUT > $L/rsmpc_${S}_${AN}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/rsmpc_${S}_*.log || true
exit $rc
