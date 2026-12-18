#!/bin/bash
#SBATCH -J x_txnms
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Mechanics check for the no-month diagnostic (12-day periods, 2 episodes, all three arms); results discarded.
set -e
cd ~/hcsg/code_tx_nomonth; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
OUT=~/hcsg/smoke_tx_nomonth; mkdir -p $OUT
for ARM in cw_sac lagr_0.1; do
  python experiments/nomonth_eval_tx.py --arm $ARM --seed 0 --train_episodes 2 --days 12 --output_dir $OUT 2>&1 | grep -v "^INFO"
done
python - <<'PY'
import json, glob, os
for f in sorted(glob.glob(os.path.expanduser("~/hcsg/smoke_tx_nomonth/*.json"))):
    r = json.load(open(f))
    print(os.path.basename(f), "month in obs:", "month" in r["obs_eval"]["active_observations"],
          "n_obs:", len(r["obs_eval"]["active_observations"]), "obs_dim:", r["obs_eval"]["obs_dim"], "train s:", round(r["train_seconds"]))
PY
