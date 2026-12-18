#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 06:00:00
# Level 2 of REPRODUCE.md: regenerates the first-revision result summaries from the per-run files with the code
# snapshot CODE, compares each with the copy committed in results_rev1/ (experiments/compare_json.py) and then runs
# experiments/verify_tables.py on the regenerated summaries.
#   SOURCE=archive (default): the per-run files are taken from the archive committed in results_rev1/raw/ (what a
#                             reader of the repository has); SOURCE=cluster: from the cluster directories ~/hcsg/rev1.
# Usage: sbatch -o <log> --export=ALL,CODE=<code dir>[,SOURCE=cluster] verify_summaries.sbatch
set -uo pipefail
cd $CODE; source ~/hcsg/envs/cl/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
SOURCE=${SOURCE:-archive}
O=$(mktemp -d /tmp/verify_rev1.XXXX); U=$(mktemp -d /tmp/verify_raw.XXXX); TXNM=$(mktemp -d /tmp/verify_txnm.XXXX)
echo "code $(cat COMMIT) source $SOURCE out $O host $(hostname)"
if [ "$SOURCE" = archive ]; then
  (cd results_rev1/raw && cat rev1_raw_results.tar.gz.part* | sha256sum | cut -d' ' -f1 | grep -qx "$(head -1 SHA256SUMS | cut -d' ' -f1)") \
    || { echo "archive parts do not match SHA256SUMS"; exit 1; }
  cat results_rev1/raw/rev1_raw_results.tar.gz.part* | tar xz -C $U
  R=$U/rev1; PB=$U/raw/chained_split_pb_runs; PBC=$U/raw/chained_split_pb_chronos_runs
  cp results_tx_nm/*.json $TXNM/; tar xzf results_tx_nm/raw_T_nm_results.tar.gz -C $TXNM; ROLL=results_rolling
else
  R=~/hcsg/rev1; PB=$R/chained_split_pb/raw; PBC=$R/cspb_chronos; TXNM=~/hcsg/results_tx_nm; ROLL=~/hcsg/results_rolling
fi
fail=0
run() { echo "+ $*"; "$@" > $O/$(basename $2 .py).stdout 2>&1 || { echo "FAILED: $*"; tail -5 $O/$(basename $2 .py).stdout; fail=1; }; }
run python experiments/rev1_analyze.py $R $O/ANALYSIS_R1.json
run python experiments/rev1_offline.py $ROLL $TXNM $R/offline/WEATHER_LOAD.json $O
run python experiments/rev1_ladder_analyze.py $R $R/ladder $O/LADDER_R1.json $O/ANALYSIS_R1.json
run python experiments/rev1_split_analyze.py $R $R/ladder $O/SPLIT_R1.json $O/ANALYSIS_R1.json
run python experiments/rev1_chained_split_summary.py $R $R/chained_split $O/CHAINED_SPLIT_R1.json
run python experiments/rev1_perbuilding_analyze.py $R $R/ladder $O/PERBUILDING_R1.json $O/ANALYSIS_R1.json $O/SPLIT_R1.json
run python experiments/rev1_chained_split_pb_summary.py $R $R/chained_split $PB $O/CHAINED_SPLIT_PB_R1.json
run python experiments/rev1_chained_split_pb_chronos_summary.py $PB $PBC $O/CHAINED_SPLIT_PB_CHRONOS_R1.json
echo; echo "== comparison with results_rev1/"
for f in ANALYSIS_R1 OFFLINE_R1 LADDER_R1 SPLIT_R1 CHAINED_SPLIT_R1 PERBUILDING_R1 CHAINED_SPLIT_PB_R1 CHAINED_SPLIT_PB_CHRONOS_R1; do
  if [ -f $O/$f.json ]; then python experiments/compare_json.py $O/$f.json results_rev1/$f.json || fail=1
  else echo "MISSING regenerated $f.json"; fail=1; fi
done
echo; echo "== tables from the regenerated summaries"
V=$(mktemp -d /tmp/verify_repo.XXXX); cp -r . $V/repo; cp $O/*.json $V/repo/results_rev1/
(cd $V/repo && python experiments/verify_tables.py) || fail=1
rm -rf $U $V
echo "RESULT fail=$fail"; exit $fail
