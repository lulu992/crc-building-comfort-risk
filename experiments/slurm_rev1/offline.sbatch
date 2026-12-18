#!/bin/bash
#SBATCH -J rev1_offline
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Offline first-revision analyses of the stored rolling records (no simulation): weather/load table, then
# LTT/plug-in/CRC comparison, dependence-preserving bootstrap, paired comparisons and load strata.
set -euo pipefail
cd ~/hcsg/code_rev1; source ~/hcsg/envs/cl/bin/activate
O=~/hcsg/rev1/offline; mkdir -p $O
python experiments/rev1_weather.py $O/WEATHER_LOAD.json
python experiments/rev1_offline.py ~/hcsg/results_rolling ~/hcsg/results_tx_nm $O/WEATHER_LOAD.json $O
