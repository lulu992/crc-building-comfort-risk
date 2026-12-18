#!/bin/bash
# Submit the full first-revision run from the cluster login node: prep (M, T), train (2 x 10), eval (2 x 10) with
# dependencies. Usage: bash experiments/slurm_rev1/submit_all.sh [settings, default "M T"]
set -euo pipefail
cd ~/hcsg/code_rev1
D=experiments/slurm_rev1
SETS=${1:-M T}
declare -A PREP
for S in $SETS; do
  PREP[$S]=$(sbatch --parsable -J r1prep_$S --export=ALL,S=$S $D/prep.sbatch)
done
for S in $SETS; do
  for SEED in 0 1 2 3 4 5 6 7 8 9; do
    TR=$(sbatch --parsable -J r1tr_${S}${SEED} --export=ALL,S=$S,SEED=$SEED $D/train.sbatch)
    EV=$(sbatch --parsable -J r1ev_${S}${SEED} --dependency=afterok:$TR:${PREP[$S]} --kill-on-invalid-dep=yes --export=ALL,S=$S,SEED=$SEED $D/eval.sbatch)
    echo "$S seed$SEED train $TR eval $EV"
  done
done
for S in $SETS; do echo "prep $S ${PREP[$S]}"; done
