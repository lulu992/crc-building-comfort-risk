#!/bin/bash
#SBATCH -J rev1_pb_detail
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
# Size/origin of fresh-rollout vs stored-record differences (rev1_perbuilding_check_detail.py), settings M and T.
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; O=$R/perbuilding; L=~/hcsg/logs/rev1; mkdir -p $O $L
SEED=${SEED:-0}
pids=()
for S in M T; do
  OMP_NUM_THREADS=4 python experiments/rev1_perbuilding_check_detail.py --setting $S --seed $SEED --model_dir $R/models \
    --cf_dir $R/counterfactual --output_dir $O > $L/pb_detail_${S}_${SEED}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -v -i warn $L/pb_detail_M_${SEED}.log $L/pb_detail_T_${SEED}.log
exit $rc
