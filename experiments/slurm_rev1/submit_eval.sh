#!/bin/bash
# (Re)submit the eval jobs of one setting after a gate job (smoke test) and the prep/train jobs that are still queued
# or running. Usage: bash submit_eval.sh <S> <gate_jobid> [extra dependency job ids, colon-separated]
set -euo pipefail
cd ~/hcsg/code_rev1
S=$1; GATE=$2; EXTRA=${3:-}
for SEED in 0 1 2 3 4 5 6 7 8 9; do
  DEP=$GATE
  TR=$(squeue -u $USER -h -n r1tr_${S}${SEED} -o %i | head -1)
  [ -n "$TR" ] && DEP=$DEP:$TR
  [ -n "$EXTRA" ] && DEP=$DEP:$EXTRA
  EV=$(sbatch --parsable -J r1ev_${S}${SEED} --dependency=afterok:$DEP --kill-on-invalid-dep=yes \
       --export=ALL,S=$S,SEED=$SEED experiments/slurm_rev1/eval.sbatch)
  echo "$S seed$SEED eval $EV after $DEP"
done
