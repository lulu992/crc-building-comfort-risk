#!/bin/bash
#SBATCH -p short
#SBATCH -c 19
#SBATCH --mem=80G
#SBATCH -t 04:00:00
#SBATCH -o logs/rev1/chained_split/%x-%j.out
# Realised-state chained runs (rev1_chained_split.py) of one (setting, seed), one single-thread process each:
# split_fb x {ideal, est, est085, est115} x alpha {0.1, 0.2, 0.3}; baseline x {est085, est115} x {0.1, 0.2, 0.3};
# baseline est alpha 0.2 (reproduction check of rev1_chained.py). Existing outputs are skipped.
# Usage: --export=ALL,S=<M|T>,SEED=<n>[,OUT=<dir>]
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; O=${OUT:-$R/chained_split}; L=$(dirname $O)/logs_chained_split; [ -z "${OUT:-}" ] && L=~/hcsg/logs/rev1/chained_split
mkdir -p $O $L
A="--model_dir $R/models --prep_dir $R/prep --cf_dir $R/counterfactual --output_dir $O"
pids=()
run() {  # mode anchor alpha
  local tag=${S}_seed${SEED}_$1_$2_a$3
  [ -f $O/cs_${tag}.json ] && { echo "skip $tag"; return; }
  python experiments/rev1_chained_split.py --setting $S --seed $SEED --mode $1 --anchor $2 --alphas $3 $A \
    > $L/cs_${tag}.log 2>&1 &
  pids+=($!)
}
for AN in ideal est est085 est115; do for AL in 0.10 0.20 0.30; do run split_fb $AN $AL; done; done
for AN in est085 est115; do for AL in 0.10 0.20 0.30; do run baseline $AN $AL; done; done
run baseline est 0.20
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
grep -h "SAVED\|mechanics\|Error\|Traceback" $L/cs_${S}_seed${SEED}_*.log || true
exit $rc
