#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 02:00:00
# MPC reference family (experiments/rev2_mpc_rollout.py), one setting: theta in {0, 0.25, ..., 1.5} on July-August, one
# single-thread process per theta; theta = 0.5 also times the SAC policy. Existing outputs are skipped.
# Usage: sbatch -o <log> --export=ALL,S=<M|T>,OUT=<dir> experiments/slurm_rev2/mpc_rollout.sbatch
set -euo pipefail
cd ~/hcsg/code_rev2_mpc; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
pids=()
for TH in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do
  f=$OUT/mpc_${S}_eval_mpc_th${TH}.json
  [ -f $f ] && { echo "skip $f"; continue; }
  B=""; [ $TH = 0.50 ] && B="--bench_sac --model_dir $R/models"
  python experiments/rev2_mpc_rollout.py --setting $S --theta $TH --prep_dir $R/prep --cf_dir $R/counterfactual \
    --output_dir $OUT $B > $L/mpc_${S}_th${TH}.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|Error\|Traceback" $L/mpc_${S}_*.log || true
exit $rc
