#!/bin/bash
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -J tfm_timesfm
#SBATCH --constraint=cascadelake|broadwell|haswell|skylake_avx512
#SBATCH -o rev1/tsfm/logs/tsfm_%x_%j.log
# usage: sbatch --export=ALL,SETTING=M tsfm_timesfm_localenv.sbatch
# The TimesFM venv is built on node-local disk for each job (scratch NFS is too slow for the many small torch files);
# pinned: torch 2.5.1 (CPU wheel), timesfm from the clone at ~/hcsg/tsfm_src/timesfm (commit in timesfm_commit.txt).
set -euo pipefail
export HF_HOME=/scratch/$USER/hf_timesfm
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export JAX_PLATFORMS=cpu
export PIP_NO_CACHE_DIR=1
L=/tmp/${USER}_tfm_${SLURM_JOB_ID}
mkdir -p $L/tmp; export TMPDIR=$L/tmp
trap "rm -rf $L" EXIT
echo "start $(date) host $(hostname) setting $SETTING"
grep -q avx2 /proc/cpuinfo || { echo "no AVX2 on $(hostname) (jaxlib needs it)"; exit 3; }
python3.12 -m venv $L/venv
P=$L/venv/bin/pip
$P install -q --upgrade pip
$P install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
$P install -q pandas "$HOME/hcsg/tsfm_src/timesfm[torch,xreg]"
$P freeze > ~/hcsg/rev1/tsfm/logs/pip_freeze_${SETTING}_${SLURM_JOB_ID}.txt
echo "env ready $(date)"
cd ~/hcsg/code_rev1
$L/venv/bin/python -u experiments/rev1_tsfm_timesfm.py --stage tsfm --setting $SETTING --out_dir ~/hcsg/rev1/tsfm
echo "end $(date)"
