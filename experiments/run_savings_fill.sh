#!/bin/bash
# Targeted fill for the per-household FAIRNESS (Mondrian) result: bump the
# under-powered phase-2 schemas from n=9 to n=15 so Mondrian per-group coverage
# resolves cleanly to >=0.90. Runs ours (a=0.1) + rbc into results_savings.
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate cl
source /etc/network_turbo 2>/dev/null || true
cd /root/autodl-tmp/hcin-smartgrid-safe-marl
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PARALLEL="${PARALLEL:-8}"
OUT=results_savings
mkdir -p "$OUT" logs_sav

run_one(){
  local algo=$1 s=$2 seed=$3
  local schema="citylearn_challenge_2023_phase_2_online_evaluation_${s}"
  local aflag=""; [ "$algo" = ours ] && aflag="--alpha 0.1"
  local f="$OUT/${algo}_${schema}_seed${seed}_a0.1.json"
  [ -f "$f" ] && { echo "SKIP $f"; return 0; }
  if python experiments/train_eval.py --algo "$algo" $aflag --seed "$seed" \
       --schema "$schema" --train_episodes 25 --n_lambda 11 --output_dir "$OUT" \
       > "logs_sav/${algo}_p2_${s}_${seed}.log" 2>&1; then echo "OK $f"; else echo "FAIL $f"; fi
}
export -f run_one; export OUT

echo "=== savings fill: phase2 schemas {1,2,3} x seeds {2,3} x {ours,rbc} ($(date)) ==="
for algo in rbc ours; do for s in 1 2 3; do for seed in 2 3; do
  echo "$algo $s $seed"
done; done; done | xargs -P "$PARALLEL" -I{} bash -c 'run_one {}'
echo "=== DONE $(date) ==="
