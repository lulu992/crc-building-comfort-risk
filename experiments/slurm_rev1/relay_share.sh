#!/bin/bash
# Login-node relay for the sharing partition (at most 4 queued+running jobs per user): keeps submitting
# eval_share.sbatch for groups of seeds until every output file of every group exists. A group is submitted only when
# all six models of its seeds exist. At most 4 attempts per group. Light: one squeue and a few ls per minute.
# Usage: setsid nohup bash relay_share.sh <S> "<g1 seeds>" "<g2 seeds>" ... > relay_<S>.log 2>&1 < /dev/null &
S=$1; shift
cd ~/hcsg/code_rev1
R=~/hcsg/rev1
declare -A tries
complete() {
  for SEED in $1; do
    for G in lam est est085 est115 estnoop cost lagrdi; do [ -f $R/counterfactual/cf_${S}_seed${SEED}_${G}.json ] || return 1; done
    n=$(ls $R/chained 2>/dev/null | grep -c "^rs_${S}_seed${SEED}_.*_a0\.[0-9]*\.json$")
    [ "$n" -ge 40 ] || return 1
  done
  return 0
}
trained() {
  for SEED in $1; do
    n=$(ls $R/models 2>/dev/null | grep -c "^${S}_seed${SEED}_.*\.json$"); [ "$n" -ge 6 ] || return 1
  done
  return 0
}
while true; do
  all=1
  for GRP in "$@"; do
    name="r1sh_${S}$(echo $GRP | tr -d ' ')"
    if complete "$GRP"; then continue; fi
    all=0
    squeue -u $USER -h -o %j | grep -qx "$name" && continue
    trained "$GRP" || continue
    [ "${tries[$GRP]:-0}" -ge 4 ] && { echo "$(date +%H:%M) $name: 4 attempts, giving up"; continue; }
    nshare=$(squeue -u $USER -h -p sharing | wc -l)
    [ "$nshare" -ge 4 ] && continue
    ns=$(echo $GRP | wc -w); c=$((48 * ns)); m=$((110 * ns))
    j=$(sbatch --parsable -J $name -c $c --mem=${m}G --export=ALL,S=$S,SEEDS="$GRP" experiments/slurm_rev1/eval_share.sbatch)
    tries[$GRP]=$(( ${tries[$GRP]:-0} + 1 ))
    echo "$(date +%H:%M) submitted $name job $j (attempt ${tries[$GRP]})"
  done
  [ $all = 1 ] && { echo "$(date +%H:%M) all groups complete"; break; }
  sleep 60
done
