#!/bin/bash
#SBATCH -p gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -J tsfm_chronos
#SBATCH -o rev1/tsfm/logs/tsfm_%x_%j.log
# usage: sbatch --export=ALL,SETTING=M tsfm_chronos_localenv.sbatch
# Venv built on node-local disk per job (home over quota, scratch too slow); HF cache on scratch.
# Runs a smoke test (pipeline check only) and, if it passes, the full comparison.
set -euo pipefail
export HF_HOME=/scratch/$USER/hf_chronos
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
L=/tmp/${USER}_chr_${SLURM_JOB_ID}
mkdir -p $L/tmp; export TMPDIR=$L/tmp
trap "rm -rf $L" EXIT
echo "start $(date) host $(hostname) setting $SETTING"
nvidia-smi --query-gpu=name,driver_version --format=csv
python3.12 -m venv $L/venv
P=$L/venv/bin/pip
$P install -q --upgrade pip
$P install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
$P install -q pandas "chronos-forecasting==2.3.2"
$P freeze > ~/hcsg/rev1/tsfm/logs/pip_freeze_chronos_${SETTING}_${SLURM_JOB_ID}.txt
$L/venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"amazon/chronos-2\"))"
echo "env ready $(date)"
cd $L/tmp
PY="$L/venv/bin/python -u $HOME/hcsg/code_rev1/experiments/rev1_tsfm_chronos.py chronos --setting $SETTING --out_dir $HOME/hcsg/rev1/tsfm"
$PY --smoke
echo "smoke ok $(date)"
$PY
echo "end $(date)"
