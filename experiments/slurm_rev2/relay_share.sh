#!/bin/bash
# Login-node relay: keeps up to 4 sharing jobs (48 cores each) busy with the lines of ALL (one rev2_chained_pb.py
# argument line each) whose output does not exist and that no live job has claimed. Light: squeue + ls per minute.
# Usage: setsid nohup bash relay_share.sh <ALL lines file> <code dir> <out dir> [partition] [max jobs] > relay.log 2>&1 < /dev/null &
# partition sharing (default, at most 4 jobs per user, 1 h) or short (QOS: 1024 cores, 50 jobs per user). Several relays
# may share one claims directory.
ALL=$1; CODE=$2; OUT=$3; P=${4:-sharing}; MAXJ=${5:-4}; C=48
D=$(dirname $ALL)/claims; mkdir -p $D
name_of() { echo "$1" | python3 -c "import sys;a=sys.stdin.read().split();g=lambda k:a[a.index(k)+1];print(f\"r2_{g('--setting')}_seed{g('--seed')}_{g('--tag')}_a{float(g('--alpha')):.2f}.json\")"; }
while true; do
  live=$(squeue -u $USER -h -o %i)
  for f in $D/*.claim; do [ -e "$f" ] || continue; j=$(basename $f .claim); echo "$live" | grep -qx $j || rm -f $f; done
  claimed=$(cat $D/*.claim 2>/dev/null)
  todo=(); while read -r line; do [ -z "$line" ] && continue; o=$(name_of "$line"); [ -f $OUT/$o ] && continue
    echo "$claimed" | grep -qxF -- "$line" && continue; todo+=("$line"); done < $ALL
  if [ ${#todo[@]} -eq 0 ] && [ -z "$claimed" ]; then echo "$(date +%H:%M) all done"; break; fi
  nshare=$(squeue -u $USER -h -p $P -n share_list.sbatch | wc -l)
  if [ ${#todo[@]} -gt 0 ] && [ $nshare -lt $MAXJ ]; then
    ch=$(mktemp $D/chunk.XXXX); printf "%s\n" "${todo[@]:0:$C}" > $ch
    j=$(sbatch --parsable -p $P -c $C --mem=150G -o $OUT/logs/share_%j.out --export=ALL,CHUNK=$ch,CODE=$CODE,OUT=$OUT \
        $CODE/experiments/slurm_rev2/share_list.sbatch) && cp $ch $D/$j.claim && echo "$(date +%H:%M) job $j: $(wc -l < $ch) lines"
  fi
  sleep 60
done
