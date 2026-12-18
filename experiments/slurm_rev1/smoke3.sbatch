#!/bin/bash
#SBATCH -J rev1_smoke3
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Smoke test of the first-revision scripts on truncated periods (settings M and T): code runs, checks pass, files
# have the expected keys. Numbers are meaningless.
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
O=~/hcsg/rev1_smoke; rm -rf $O/prep $O/cf $O/chained
for S in M T; do
  D=25   # days: enough for W=14 calibration + one 7-day week
  for K in grid cost lagrdi0.05 lagrdi0.10 lagrdi0.20 lagrdi0.30; do
    [ -f $O/models/${S}_seed0_${K}.json ] && continue
    python experiments/rev1_train.py --setting $S --seed 0 --kind $K --train_episodes 2 --days 12 --model_dir $O/models 2>&1 | grep -v "^INFO"
  done
  python experiments/rev1_prep.py --setting $S --days 10 --out_dir $O/prep 2>&1 | grep -v "^INFO"
  python experiments/rev1_counterfactual.py --setting $S --seed 0 --days $D --model_dir $O/models --prep_dir $O/prep --output_dir $O/cf --n_lambda 3 2>&1 | grep -v "^INFO"
  for F in sac lagrdi; do
    python experiments/rev1_chained.py --setting $S --seed 0 --family $F --twin exact --anchor ideal --alphas 0.2 --days $D --model_dir $O/models --prep_dir $O/prep --output_dir $O/chained 2>&1 | grep -v "^INFO"
  done
  python experiments/rev1_chained.py --setting $S --seed 0 --family sac --twin arxnoise --anchor est --alphas 0.2 --days $D --model_dir $O/models --prep_dir $O/prep --output_dir $O/chained 2>&1 | grep -v "^INFO"
done
echo SMOKE_DONE
