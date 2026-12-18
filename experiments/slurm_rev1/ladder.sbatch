#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Fallback-ladder anchor rollouts (rev1_ladder.py) of one (setting, seed): one single-thread process per anchor source
# (ideal, est, est085, est115), then the merge into ladder_<S>_seed<n>.json. Existing per-source outputs are skipped.
# Usage: --export=ALL,S=<M|T>,SEED=<n>[,DAYS=<d>][,OUT=<dir>,LOGD=<dir>]   (DAYS: smoke test, no merge;
# OUT/LOGD: output and log directories, default ~/hcsg/rev1/ladder and ~/hcsg/logs/rev1)
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; O=${OUT:-$R/ladder}; L=${LOGD:-~/hcsg/logs/rev1}; mkdir -p $L $O
DAYS=${DAYS:-}
EXTRA=""; TAG=""
if [ -n "$DAYS" ]; then EXTRA="--days $DAYS"; TAG="_smoke${DAYS}d"; fi
pids=()
for SRC in ideal est est085 est115; do
  [ -f $O/ladder_${S}_seed${SEED}_${SRC}${TAG}.json ] && { echo "skip $SRC (done)"; continue; }
  python experiments/rev1_ladder.py --setting $S --seed $SEED --sources $SRC $EXTRA --prep_dir $R/prep \
    --cf_dir $R/counterfactual --output_dir $O > $L/ladder_${S}_${SEED}_${SRC}${TAG}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "check\|SAVED\|Error\|Traceback" $L/ladder_${S}_${SEED}_*${TAG}.log || true
if [ $rc -eq 0 ] && [ -z "$DAYS" ]; then
  python experiments/rev1_ladder.py --merge --setting $S --seed $SEED --output_dir $O || rc=1
fi
exit $rc
