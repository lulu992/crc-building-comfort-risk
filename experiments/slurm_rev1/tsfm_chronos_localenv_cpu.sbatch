#!/bin/bash
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -J tsfm_chronos_cpu
#SBATCH -o rev1/tsfm/logs/tsfm_%x_%j.log
# usage: sbatch --export=ALL,SETTING=M tsfm_chronos_localenv_cpu.sbatch (CPU twin of tsfm_chronos_localenv.sbatch, same protocol)
# Venv built on node-local disk per job (home over quota, scratch too slow); HF cache on scratch.
# Runs a smoke test (pipeline check only) and, if it passes, the full comparison.
set -euo pipefail
export HF_HOME=/scratch/$USER/hf_chronos
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
L=/tmp/${USER}_chr_${SLURM_JOB_ID}
mkdir -p $L/tmp; export TMPDIR=$L/tmp
trap "rm -rf $L" EXIT
echo "start $(date) host $(hostname) setting $SETTING"
lscpu | grep "Model name"
python3.12 -m venv $L/venv
P=$L/venv/bin/pip
$P install -q --upgrade pip
$P install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
$P install -q pandas "chronos-forecasting==2.3.2"
$P freeze > ~/hcsg/rev1/tsfm/logs/pip_freeze_chronos_cpu_${SETTING}_${SLURM_JOB_ID}.txt
$L/venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"amazon/chronos-2\"))"
echo "env ready $(date)"
cd $L/tmp
PY="$L/venv/bin/python -u $HOME/hcsg/code_rev1/experiments/rev1_tsfm_chronos.py chronos --setting $SETTING --out_dir $HOME/hcsg/rev1/tsfm --device cpu --tag _cpu"
$PY --smoke
echo "smoke ok $(date)"
$PY
echo "end $(date)"
