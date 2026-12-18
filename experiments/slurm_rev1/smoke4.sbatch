#!/bin/bash
#SBATCH -J rev1_smoke4
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Chained smoke test with two week boundaries (32 days), so the mechanics check compares a mid-episode deepcopy
# (snapshot day 7) with a fresh rollout, in M and T. Uses the smoke models and prep files.
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
O=~/hcsg/rev1_smoke; rm -rf $O/chained4
for S in M T; do
  [ -f $O/prep/prep_$S.pkl ] || python experiments/rev1_prep.py --setting $S --days 10 --out_dir $O/prep 2>&1 | grep -v "^INFO"
  for CFG in "sac exact ideal" "lagrdi exact ideal" "sac arxnoise est"; do
    set -- $CFG
    python experiments/rev1_chained.py --setting $S --seed 0 --family $1 --twin $2 --anchor $3 --alphas 0.2 --days 32 \
      --model_dir $O/models --prep_dir $O/prep --output_dir $O/chained4 2>&1 | grep -v "^INFO"
  done
done
python - <<'PY'
import glob, json
for f in sorted(glob.glob("rev1_smoke/chained4/*.json")):
    r = json.load(open(f)); print(f.split("/")[-1], r.get("mechanics_check"))
PY
echo SMOKE_DONE
