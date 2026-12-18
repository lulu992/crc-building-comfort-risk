#!/bin/bash
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
# Smoke tests of the observation correction (option B): rev2_obsfix_check.py, then a 12-day / 2-episode training of the
# grid SAC with the correction for M and T seed 0, a 3-day counterfactual rollout of the blend family, and a 22-day
# realised-state per-building run in M (one deployment week, mechanics check). Outputs under OUT (not the full dirs).
# Smoke-only training length: CityLearn's SAC ends exploration at episode_time_steps of its construction env while its
# time step keeps counting across episodes, and it normalises its inputs only once the replay buffer holds batch_size =
# 256 transitions. With episodes shorter than 257 steps the post-exploration prediction of episode 2 runs before
# normalisation and asserts, however many episodes are run. The smoke trainings therefore use 12-day episodes (as the
# first-revision smoke) and the 22-day one; the full training (720-step June episodes) is unchanged.
# Usage: sbatch -o <log> --export=ALL,CODE=<code dir>,OUT=<dir> obsfix_smoke.sbatch
set -euo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CODE_COMMIT=$(cat COMMIT)
mkdir -p $OUT/models $OUT/cf $OUT/chained
echo "code $CODE_COMMIT host $(hostname)"
python experiments/rev2_obsfix_check.py $OUT/OBSFIX_CHECK.json
for S in M T; do
  python experiments/rev2_obsfix_train.py --setting $S --seed 0 --kind grid --days 12 --train_episodes 2 --model_dir $OUT/models
  python experiments/rev2_obsfix_counterfactual.py --setting $S --seed 0 --days 3 --model_dir $OUT/models \
    --prep_dir ~/hcsg/rev1/prep --output_dir $OUT/cf --only lam
done
python experiments/rev2_obsfix_train.py --setting M --seed 0 --kind grid --days 22 --train_episodes 2 --model_dir $OUT/models22
python experiments/rev2_obsfix_counterfactual.py --setting M --seed 0 --days 22 --model_dir $OUT/models22 \
  --prep_dir ~/hcsg/rev1/prep --output_dir $OUT/cf22 --only lam
python experiments/rev2_chained_pb.py --setting M --seed 0 --mode pb_split --anchor ideal --alpha 0.2 --days 22 \
  --tag pb_ideal_obsfix --obs_fix --model_dir $OUT/models22 --prep_dir ~/hcsg/rev1/prep --cf_dir $OUT/cf22 --output_dir $OUT/chained
echo SMOKE DONE
