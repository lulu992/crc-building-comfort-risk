#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 04:00:00
# Realised-state per-building split fallback with the Chronos-2 anchor source (rev1_chained_split_pb_chronos.py) of one
# (setting, seed): alpha {0.2, 0.3}, one single-thread process each. Existing outputs are skipped. Give -o at submission.
# Usage: --export=ALL,S=<M|T>,SEED=<n>,OUT=<dir>[,DAYS=<n> for a smoke run]
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$(dirname $OUT)/logs; mkdir -p $OUT $L
A="--model_dir $R/models --prep_dir $R/prep --cf_dir $R/counterfactual --output_dir $OUT"
C="--chronos_json $R/tsfm/chronos_${S}.json --method e"
D=""; SFX=""; if [ -n "${DAYS:-}" ]; then D="--days $DAYS"; SFX="_smoke${DAYS}d"; fi
pids=()
for AL in 0.20 0.30; do
  tag=${S}_seed${SEED}_pb_split_chronos_a${AL}${SFX}
  [ -f $OUT/cspb_${tag}.json ] && { echo "skip $tag"; continue; }
  python experiments/rev1_chained_split_pb_chronos.py $C --setting $S --seed $SEED --anchor chronos --alphas $AL $D $A \
    > $L/cspb_${tag}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|mechanics\|Error\|Traceback" $L/cspb_${S}_seed${SEED}_pb_split_chronos_*${SFX}.log || true
exit $rc
