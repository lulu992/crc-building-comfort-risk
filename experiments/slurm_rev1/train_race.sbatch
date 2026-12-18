#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# Extra copy of one training run on another node; the first copy to finish supplies the model.
# Usage: sbatch -J r1race_<S><seed>_<tag> --export=ALL,S=<M|T>,SEED=<n>,K=<kind>,TAG=<tag> train_race.sbatch
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
M=~/hcsg/rev1/models; D=~/hcsg/rev1/models_race_$TAG; mkdir -p $D ~/hcsg/logs/rev1
B=${S}_seed${SEED}_${K}
[ -f $M/$B.json ] && { echo "already done"; exit 0; }
python experiments/rev1_train.py --setting $S --seed $SEED --kind $K --model_dir $D \
  > ~/hcsg/logs/rev1/train_${S}_${SEED}_${K}_race$TAG.log 2>&1
if [ ! -f $M/$B.json ]; then
  cp $D/$B.pkl $M/$B.pkl.tmp && mv $M/$B.pkl.tmp $M/$B.pkl && cp $D/$B.json $M/$B.json
  echo "race $TAG supplied $B"; scancel -n r1tr_${S}${SEED}b -u $USER || true
else
  echo "race $TAG finished second"
fi
