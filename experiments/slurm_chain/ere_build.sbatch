#!/bin/bash
# ERE manuscript (paper_ere/) from ~/hcsg/code_paper: controller comparison (offline, stored results), tables, figures, PDF.
export PATH=$HOME/bin:$PATH
source ~/hcsg/envs/cl/bin/activate
cd ~/hcsg/code_paper
set -e
[ "${SKIP_ANALYSIS:-0}" = 1 ] || python experiments/compare_controllers.py ~/hcsg/results_rolling ~/hcsg/results_tx_nm ~/hcsg/results_compare
python experiments/make_tables_v2.py ~/hcsg/results_rolling paper_ere/tables
python experiments/make_figures_v2.py ~/hcsg/results_rolling paper_ere/figures
python experiments/make_fig_pipeline.py   # data-flow diagram (TikZ -> PDF)
set +e
cd paper_ere
rm -f main.aux main.bbl main.blg main.out
pdflatex -interaction=nonstopmode main.tex > build.log; bibtex main >> build.log; for k in 1 2 3; do pdflatex -interaction=nonstopmode main.tex >> build.log; done
echo "== paper_ere"; grep -E "^!|Overfull|Underfull .hbox. .badness 10000|undefined|Rerun" main.log | sort | uniq -c
grep -i "warning" main.blg | head -5
python -c "import pymupdf; d=pymupdf.open(\"main.pdf\"); print(\"Pages:\", len(d)); print(\"meta:\", d.metadata)"
echo PAPER_OK
