#!/bin/bash
#SBATCH -p sharing
#SBATCH -t 01:00:00
# Sharing-partition runner (1-hour limit) for rev2_chained_pb.py: runs the lines of CHUNK in parallel, one thread
# each, every process limited to 58 minutes. Outputs that exist are skipped; a run cut by the limit leaves no output
# (atomic write) and is resubmitted by relay_share.sh. Usage: --export=ALL,CHUNK=<file>,CODE=<dir>,OUT=<dir>
set -uo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
R=~/hcsg/rev1; L=$OUT/logs; mkdir -p $OUT $L
A="--model_dir $R/models --prep_dir $R/prep --cf_dir $R/counterfactual --output_dir $OUT"
echo "code $CODE_COMMIT chunk $CHUNK host $(hostname) cpus $SLURM_CPUS_PER_TASK"
while read -r line; do
  [ -z "$line" ] && continue
  out=$(echo $line | python3 -c "import sys;a=sys.stdin.read().split();g=lambda k:a[a.index(k)+1];print(f\"r2_{g('--setting')}_seed{g('--seed')}_{g('--tag')}_a{float(g('--alpha')):.2f}.json\")")
  [ -f $OUT/$out ] && continue
  timeout 58m python experiments/rev2_chained_pb.py $line $A > $L/${out%.json}.share.log 2>&1 &
done < $CHUNK
wait
echo done
