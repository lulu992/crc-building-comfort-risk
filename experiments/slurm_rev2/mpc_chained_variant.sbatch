#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
# Realised-state chained MPC variant (rev2_mpc_chained.py), exact twin, alpha = 0.20, anchor {ideal, est}.
# FC = perfect | persistence; NB = 1 leaves the battery idle. Existing outputs are skipped. EXPECT_COMMIT must equal
# the snapshot's COMMIT file.
# Usage: sbatch -o <log> --export=ALL,S=<M|T>,FC=<perfect|persistence>,NB=<0|1>,OUT=<dir>,EXPECT_COMMIT=<sha> mpc_chained_variant.sbatch
set -euo pipefail
cd ~/hcsg/code_rev2_mpc; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
TAG=""; [ $FC = persistence ] && TAG=_fc
X=""; [ $NB = 1 ] && { TAG=${TAG}_nobat; X=--no_battery; }
V=${FC}$([ $NB = 1 ] && echo _nobat || echo _bat)      # unique log prefix per variant
[ "$(cat COMMIT)" = "${EXPECT_COMMIT:?set EXPECT_COMMIT}" ] || { echo "snapshot COMMIT differs from EXPECT_COMMIT"; exit 1; }
pids=()
for AN in ideal est; do
  f=$OUT/rsmpc_${S}_${AN}_a0.20${TAG}.json
  [ -f $f ] && { echo "skip $f"; continue; }
  python experiments/rev2_mpc_chained.py --setting $S --anchor $AN --alpha 0.2 --forecast $FC $X --prep_dir $R/prep \
    --cf_dir $R/counterfactual --output_dir $OUT > $L/rsmpc_${S}_${V}_${AN}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/rsmpc_${S}_${V}_*.log || true
exit $rc
