#!/bin/bash
#SBATCH -J x_txua
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Do-nothing ablation of T in the no-month environment; needs results_tx_nm/rolling_T_seed0.json (submit afterok)
set -e
cd ~/hcsg/code_chain; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CODE_COMMIT=$(cat COMMIT)
python experiments/ablation_noop_tx_nm.py --output_dir ~/hcsg/results_tx_nm 2>&1 | grep -v "^INFO"
python - <<'PY'
import json, os
a = json.load(open(os.path.expanduser("~/hcsg/results_tx/ablation_noop_T.json")))["runs"]["E"]
b = json.load(open(os.path.expanduser("~/hcsg/results_tx_nm/ablation_noop_T.json")))["runs"]["E"]
same = all(a[k]["daily"] == b[k]["daily"] for k in a)
print("no-month ablation identical to the original:", same)
PY
