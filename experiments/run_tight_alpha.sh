#!/bin/bash
# Tight-alpha sweep for `ours` (marginal + conditional) on CityLearn 2023 phase-2.
# Decisive go/no-go: does conformal hold coverage (realized_test_risk <= alpha) at
# tight alpha, and at what cost vs the existing lagrangian baseline in results_p0/.
# Robust for AutoDL: github-accel proxy for CityLearn data + thread caps (avoid
# oversubscription on cgroup-limited containers) + resume (skip existing json).
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate cl
source /etc/network_turbo 2>/dev/null || true   # accelerate CityLearn's GitHub data pulls
cd /root/autodl-tmp/hcin-smartgrid-safe-marl

# CityLearn env stepping is ~1.5-2 cores/run. On a 25-core box, going wider than
# ~P=8 oversubscribes (load>>cores) and each run crawls. Keep P modest.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PARALLEL="${PARALLEL:-8}"
SCHEMAS="${SCHEMAS:-1}"   # schema 2/3 blocked by CityLearn reward-config mismatch; fix separately
OUT=results_p0
mkdir -p "$OUT" logs_tight

run_one(){
  local s=$1 seed=$2 a=$3 mode=$4
  local flag="" sfx=""
  [ "$mode" = cond ] && { flag="--conditional"; sfx="_cond"; }
  local schema="citylearn_challenge_2023_phase_2_online_evaluation_${s}"
  local f="$OUT/ours${sfx}_${schema}_seed${seed}_a${a}.json"
  if [ -f "$f" ]; then echo "SKIP exists $f"; return 0; fi
  if python experiments/train_eval.py --algo ours $flag --seed "$seed" --alpha "$a" \
       --schema "$schema" --train_episodes 25 --n_lambda 11 --output_dir "$OUT" \
       > "logs_tight/ours${sfx}_s${s}_${seed}_a${a}.log" 2>&1; then
    echo "OK $f"
  else
    echo "FAIL $f (see logs_tight/ours${sfx}_s${s}_${seed}_a${a}.log)"
  fi
}
export -f run_one; export OUT

echo "=== SWEEP schemas='$SCHEMAS' parallel=$PARALLEL (seed0 first) ($(date)) ==="
# seed outermost so seed-0's full alpha x mode set finishes first -> fast first signal.
for seed in 0 1 2; do for s in $SCHEMAS; do for a in 0.01 0.02 0.05; do for mode in marg cond; do
  echo "$s $seed $a $mode"
done; done; done; done | xargs -P "$PARALLEL" -I{} bash -c 'run_one {}'

echo "=== ALL_DONE $(date) ==="
