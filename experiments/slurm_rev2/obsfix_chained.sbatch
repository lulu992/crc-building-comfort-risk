#!/bin/bash
#SBATCH -p short
#SBATCH -c 20
#SBATCH --mem=80G
#SBATCH -t 2-00:00:00
# Option B: realised-state per-building split fallback (exact twin, alpha 0.2) with the corrected SAC, anchor ideal and
# est, seeds 0-9 of one setting. Outputs r2_*_obsfix.json. Usage: --export=ALL,S=<M|T>,CODE=<dir>
set -uo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
O=~/hcsg/rev2/obsfix/chained; L=~/hcsg/rev2/obsfix/logs; mkdir -p $O $L
A="--model_dir $HOME/hcsg/rev2/models_obsfix --prep_dir $HOME/hcsg/rev1/prep --cf_dir $HOME/hcsg/rev2/obsfix/counterfactual --output_dir $O"
pids=()
for SEED in 0 1 2 3 4 5 6 7 8 9; do for AN in ideal est; do
  [ -f $O/r2_${S}_seed${SEED}_pb_${AN}_a0.20_obsfix.json ] && continue
  python experiments/rev2_chained_pb.py --setting $S --seed $SEED --mode pb_split --anchor $AN --alpha 0.2 --tag pb_$AN \
    --obs_fix $A > $L/rs_${S}_${SEED}_${AN}.log 2>&1 &
  pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|mechanics\|Error\|Traceback" $L/rs_${S}_*.log | tail -45 || true
exit $rc
