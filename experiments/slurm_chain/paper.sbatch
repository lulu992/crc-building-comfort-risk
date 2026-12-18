#!/bin/bash
#SBATCH -J x_chp
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Regenerate tables/figures from ~/hcsg results (M/X rolling, uniform no-month T, chained) and build the manuscript
set -e
export PATH=$HOME/bin:$PATH
source ~/hcsg/envs/cl/bin/activate
cd ~/hcsg/code_paper
python experiments/make_tables_v2.py ~/hcsg/results_rolling paper_ere/tables
python experiments/make_figures_v2.py ~/hcsg/results_rolling paper_ere/figures
cd paper_ere
pdflatex -interaction=nonstopmode main.tex > build.log; bibtex main >> build.log; pdflatex -interaction=nonstopmode main.tex >> build.log; pdflatex -interaction=nonstopmode main.tex >> build.log
grep -E "^!|Overfull|undefined" main.log | sort | uniq -c || true
python -c "import fitz; d=fitz.open('main.pdf'); print('Pages:', len(d)); [p.get_pixmap(dpi=70).save(f'pg-{i+1:02d}.png') for i,p in enumerate(d)]"
echo PAPER_OK
