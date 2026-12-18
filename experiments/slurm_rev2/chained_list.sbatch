#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 08:00:00
# Runs rev2_chained_pb.py once per line of the job list LIST (arguments after the common ones), at most 8 processes at a
# time, one thread each. A line whose output file exists is skipped. Usage:
#   sbatch -o <log> --export=ALL,LIST=<file>,CODE=<code dir>,OUT=<dir> chained_list.sbatch
set -euo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
A="--model_dir $R/models --prep_dir $R/prep --cf_dir $R/counterfactual --output_dir $OUT"
echo "code $CODE_COMMIT list $LIST host $(hostname)"
rc=0; n=0
while read -r line; do
  [ -z "$line" ] && continue

  out=$(echo $line | python3 -c "import sys;a=sys.stdin.read().split();g=lambda k:a[a.index(k)+1];print(f\"r2_{g('--setting')}_seed{g('--seed')}_{g('--tag')}_a{float(g('--alpha')):.2f}.json\")")
  [ -f $OUT/$out ] && { echo "skip $out"; continue; }
  python experiments/rev2_chained_pb.py $line $A > $L/${out%.json}.log 2>&1 &
  n=$((n+1))
  if [ $n -ge 8 ]; then wait -n || rc=1; n=$((n-1)); fi
done < $LIST
while [ $n -gt 0 ]; do wait -n || rc=1; n=$((n-1)); done
grep -h "SAVED\|mechanics\|Error\|Traceback" $L/*.log | tail -40 || true
exit $rc
