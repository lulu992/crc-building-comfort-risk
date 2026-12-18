#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 03:00:00
# Realised-state chained runs with the per-building split-calibrated fallback (rev1_chained_split_pb.py) of one
# (setting, seed), one single-thread process each: anchor {ideal, est, est085, est115} x alpha {0.2, 0.3}.
# Existing outputs are skipped. Give -o at submission. Usage: --export=ALL,S=<M|T>,SEED=<n>,OUT=<dir>
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$(dirname $OUT)/logs; mkdir -p $OUT $L
A="--model_dir $R/models --prep_dir $R/prep --cf_dir $R/counterfactual --output_dir $OUT"
pids=()
for AN in ideal est est085 est115; do for AL in 0.20 0.30; do
  tag=${S}_seed${SEED}_pb_split_${AN}_a${AL}
  [ -f $OUT/cspb_${tag}.json ] && { echo "skip $tag"; continue; }
  python experiments/rev1_chained_split_pb.py --setting $S --seed $SEED --anchor $AN --alphas $AL $A > $L/cspb_${tag}.log 2>&1 &
  pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|mechanics\|Error\|Traceback" $L/cspb_${S}_seed${SEED}_*.log || true
exit $rc
