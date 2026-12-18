#!/bin/bash
#SBATCH -J x_txnma
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
set -e
cd ~/hcsg/code_tx_nomonth; source ~/hcsg/envs/cl/bin/activate
python experiments/analyze_nomonth_tx.py ~/hcsg/results_tx ~/hcsg/results_tx_nomonth
