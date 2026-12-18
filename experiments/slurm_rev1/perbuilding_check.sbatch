#!/bin/bash
#SBATCH -J rev1_pb_check
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Independence check for per-building calibration (rev1_perbuilding_check.py): settings M and T, seed SEED (default 0),
# one single-thread process each.
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; O=$R/perbuilding; L=~/hcsg/logs/rev1; mkdir -p $O $L
SEED=${SEED:-0}
pids=()
for S in M T; do
  python experiments/rev1_perbuilding_check.py --setting $S --seed $SEED --model_dir $R/models --prep_dir $R/prep \
    --cf_dir $R/counterfactual --output_dir $O > $L/pb_check_${S}_${SEED}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
cat $L/pb_check_M_${SEED}.log $L/pb_check_T_${SEED}.log
exit $rc
