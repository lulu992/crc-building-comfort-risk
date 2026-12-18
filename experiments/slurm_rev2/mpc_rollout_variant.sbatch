#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 02:00:00
# MPC family variant (rev2_mpc_rollout.py), one setting, theta in {0, 0.25, ..., 1.5}, one single-thread process each.
# FC = perfect | persistence (src/mpc_forecast.py); NB = 1 leaves the battery idle. Output tag: _fc for persistence,
# then _nobat (no tag: perfect forecasts with battery). Existing outputs are skipped. EXPECT_COMMIT must equal the
# snapshot's COMMIT file, so that every variant is run from one code version.
# Usage: sbatch -o <log> --export=ALL,S=<M|T>,FC=<perfect|persistence>,NB=<0|1>,OUT=<dir>,EXPECT_COMMIT=<sha> mpc_rollout_variant.sbatch
set -euo pipefail
cd ~/hcsg/code_rev2_mpc; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
TAG=""; [ $FC = persistence ] && TAG=_fc
X=""; [ $NB = 1 ] && { TAG=${TAG}_nobat; X=--no_battery; }
V=${FC}$([ $NB = 1 ] && echo _nobat || echo _bat)      # unique log prefix per variant
[ "$(cat COMMIT)" = "${EXPECT_COMMIT:?set EXPECT_COMMIT}" ] || { echo "snapshot COMMIT differs from EXPECT_COMMIT"; exit 1; }
pids=()
for TH in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do
  f=$OUT/mpc_${S}_eval_mpc_th${TH}${TAG}.json
  [ -f $f ] && { echo "skip $f"; continue; }
  B=""; [ $TH = 0.50 ] && [ $FC = perfect ] && [ $NB = 0 ] && B="--bench_sac --model_dir $R/models"
  python experiments/rev2_mpc_rollout.py --setting $S --theta $TH --forecast $FC $X $B --tag "$TAG" --prep_dir $R/prep \
    --cf_dir $R/counterfactual --output_dir $OUT > $L/mpc_${S}_${V}_th${TH}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/mpc_${S}_${V}_th*.log || true
exit $rc
