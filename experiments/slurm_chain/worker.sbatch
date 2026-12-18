#!/bin/bash
#SBATCH -J x_chw
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# 1) the planned analysis (experiments/slurm_chain/analysis.sbatch, code ~/hcsg/code_chain at the plan commit);
# 2) then serve manuscript builds: each time ~/hcsg/code_paper/BUILD_REQUEST appears, regenerate tables/figures from
#    the ~/hcsg results and compile paper_ere (log build_<n>.log, marker BUILD_DONE_<n>); stop on ~/hcsg/code_paper/STOP.
set -e
bash ~/hcsg/code_chain/experiments/slurm_chain/analysis.sbatch && touch ~/hcsg/code_paper/ANALYSIS_DONE || touch ~/hcsg/code_paper/ANALYSIS_FAILED
set +e
export PATH=$HOME/bin:$PATH
source ~/hcsg/envs/cl/bin/activate
n=0
while [ ! -f ~/hcsg/code_paper/STOP ]; do
  if [ -f ~/hcsg/code_paper/BUILD_REQUEST ]; then
    rm -f ~/hcsg/code_paper/BUILD_REQUEST; n=$((n+1))
    bash ~/hcsg/code_paper/experiments/slurm_chain/paper.sbatch > ~/hcsg/code_paper/build_$n.log 2>&1
    echo "rc=$?" >> ~/hcsg/code_paper/build_$n.log; touch ~/hcsg/code_paper/BUILD_DONE_$n
  fi
  sleep 20
done
