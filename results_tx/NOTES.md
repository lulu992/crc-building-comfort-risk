# Setting T (Texas) run notes

Analysis plan: docs/PLAN_T_texas.md (commit a30fa81, before any run; amendments in 7e1ec1c after the smoke
tests, before any full run). Code on the cluster: a separate checkout (code_tx) (COMMIT file), results results_tx.

Smoke tests (the cluster `short`, 4 cores): 11208772 failed (7-day episode < SAC batch of 256, smoke-only issue);
11208880 failed (CityLearn first-step capacity assertion for house ...224341 at 00:00 July 1, see amendment 2);
11209239 / 11209466 diagnostics (experiments/check_tx_first_step.py: no selected house fails the first-step check
at hour 3624 or 4320, one fails at 4344); 11215581 passed (report in smoke_report.txt). Building selection:
100/100 houses eligible, 20 sampled (configs/tx_buildings.json). Smoke mechanics: equipment identical in training and
evaluation env, action space [-1, 0] for the HVAC action, comfort band 2.0, anchor (g=0.9 in the 12-day smoke) keeps
pooled risk 0.016, risk falls monotonically with lambda, no-control reference risk 0. Extrapolated per seed: main run
10.1 h, Lagrangian 8.7 h (< 16 h, so N = 20 stays and Lagrangian SAC is run).

## Full runs (2026-10-19)

Jobs on `short`, 4 cores each: rolling array 11216495 (10 seeds, 7.1-13.7 h each), Lagrangian array 11216496
(10 seeds, 6.1-9.5 h), do-nothing ablation 11216497 (0.3 h), analysis 11216498. About 670 core-hours in total
(sacct ElapsedRaw x AllocCPUS). Code commit 1007ac7 (experiment code identical to 7e1ec1c). Raw per-seed files are
in raw_T_results.tar.gz; ANALYSIS.json and SUMMARY_T_vs_M.md come from analyze_rolling.py / summarize_tx.py. The
analysis job also re-ran the generalised analyze_rolling.py on a copy of results_rolling and got an ANALYSIS.json
identical to the existing M/X one.

Points to check before using T in the manuscript. (1) T's observation set is the dataset default and includes
`month`, which M's does not; every learned policy is trained on June only, so July-August presents an unseen month
value. All learned controllers are near 0.93-0.96 deployed risk on T, and the Lagrangian SAC meets its threshold on
its own June month (0.066 for tau=0.1, 0.120 for tau=0.2) and then sits at 0.93-0.94 in deployment. How much of that
collapse is the month input rather than the weather shift has not been tested. (2) The anchor at g=0.9 is much
better on T (floor 0.031) than on M (floor about 0.15), so certification is easy on T and the SAC blend only ever
certifies at lambda 0.9-1.0; the learned controller adds nothing, as on M. (3) Cost on T is grid-import energy
(flat tariff), not CityLearn's price-weighted cost.

## No-month diagnostic (2026-10-20, analysis-plan amendment 3, commit b584aad)

Jobs on `short`, 4 cores: smoke 11252740 (mechanics only, discarded), array 11252742 (30 tasks = 3 arms x 10 seeds,
3.2-3.9 h each), analysis 11252743. Code a separate checkout (code_tx_nomonth) (COMMIT b584aad), results results_tx_nomonth;
repo results_tx_nomonth/{ANALYSIS_nomonth.json, analysis_stdout.txt, raw_T_nomonth_results.tar.gz}. `month` was
absent from the training and evaluation observations of all 30 runs (obs_check in ANALYSIS_nomonth.json).
Outcome (planned reading: August risk < 0.6 for all three arms => artefact of the month input): comfort-weighted
SAC August risk 0.951 -> 0.280; Lagrangian SAC tau 0.1: June 0.067, August 0.945 -> 0.380; tau 0.2: June 0.122,
August 0.939 -> 0.441; 0% of deployment weeks meet tau in every case. So the 0.93-0.96 was an observation artefact,
and the manuscript uses the no-month runs as the T comparison for these controllers. Grid-only SAC, shielded SAC and
the SAC inside the CRC blend were not rerun and still see `month`.
