# Analysis plan: chained (state-continuous) rolling deployment, 2026-10-20

Written and committed before any run of this experiment (smoke tests included). It answers an external review point
on the ERE manuscript: in the rolling evaluation each lambda has its own continuous trajectory over the evaluation
period, and a deployment week is scored on the trajectory of the lambda selected for that week, so the week starts
from the building state that always running that lambda would have left. A real rolling deployment switches lambda
at every week boundary, and the indoor temperature, the battery state of charge and the hot-water tank state carry
over from the lambda that actually ran the previous week. The question is whether the certificate and the other
rolling results survive when the state carries over.

## Grid (selection rule)

Settings: M (phase_3_1, 6 buildings), M3 (the 3 stress-test buildings rolled within record R2, i.e. setting X's
evaluation period E = July-August of phase_2_online_evaluation_1; R1 is not used here) and T (Texas, 20 houses,
`month` removed from every observation, see amendment 4 of docs/PLAN_T_texas.md). Seeds 0-9 in each setting.
Targets: all seven alphas of the main tables, {0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30}. Calibration window:
W = 14 days only, the window of the headline rolling results (table tab:rolling); 7 and 28 days are not run, to keep
the CPU budget at about one day of wall clock. Deployment weeks: H = 7 days, non-overlapping, starting on evaluation
days 14, 21, 28, 35, 42 and 49 (six weeks per seed; days 56-61 do not make a full week and are not scored). Selection:
pooled CRC on the monotone envelope with abstention, i.e. `analyze_rolling.select`, unchanged. The per-building
variant, the plug-in rules and the savings floors are not part of this experiment.

## Procedure (experiments/chained_eval.py; for T inside experiments/rolling_eval_tx_nm.py)

Per setting and seed: (1) train the grid-only SAC on June and choose the anchor gain on June, exactly as
rolling_eval.py (rolling_eval_tx_nm.py for T); (2) roll out every lambda of the 11-value grid once over the evaluation
period. These are the counterfactual calibration rollouts, exactly as in the existing rolling evaluation; (3) at each
week boundary s, select lambda_hat on calibration days [s-14, s) of those rollouts for each alpha (abstention: the
anchor runs, no certificate); (4) run ONE continuous simulation of the evaluation period in which days [0, 14) run
the anchor (no calibration window exists yet, which is what an abstaining deployment runs) and week k runs
lambda_hat_k from the state the previous week left. In T the unscored lead-in day runs the anchor too. Schedules that
coincide across alphas are simulated once. Mechanics check in every job: the chained machinery with a constant
lambda = 0.5 schedule must reproduce the independent lambda = 0.5 rollout exactly; any difference is reported.

The SAC is retrained in these jobs. CityLearn's SAC samples its replay buffer with Python's `random`, which the
original runs did not seed, so retraining does not reproduce the stored policies; the new jobs also seed `random`.
The comparison chained vs independent is therefore made within each job, on the same trained SAC and the same
counterfactual record (paired, same weeks, same selected lambda). For M and M3 the fresh records are also scored with
the manuscript's sliding-window evaluation (W = 14, slide 1 day) next to the stored results, to show how far
retraining moves the headline numbers; the manuscript's existing M/M3 tables are not replaced by the fresh runs.
For T the fresh records are the uniform no-month T results of amendment 4.

What still needs a simulator: step (2). The calibration losses are counterfactual (every lambda on the same past
days), and here, as in the manuscript, the calibration window of week k is cut from always-lambda trajectories that
start at the beginning of the evaluation period, not re-simulated from the realised state at the start of the window.
Only the deployment (step 4) is made state-continuous. The paper will say this explicitly.

## Analysis (experiments/analyze_chained.py) and what is reported, whatever it shows

For each setting and alpha, over 10 seeds x 6 weeks = 60 weeks, for the chained deployment and for the
independent-trajectory scoring of the same weeks with the same lambda_hat: certification rate (identical by
construction), E[L 1{cert}] (the quantity the proposition bounds), E[L | cert], share of certified weeks with risk
at most alpha, deployed risk (anchor during abstentions), share of certified weeks in which some building exceeds
alpha, cost ratio and mean daily saving relative to the no-control reference over certified weeks; and the paired
chained-minus-independent differences (mean, mean absolute, largest absolute, on the first day of the week and on
days 2-7), the number of certified weeks that change from hit to miss and from miss to hit, and the share of weeks in
which lambda changed at the boundary.

Primary reading, fixed now: "the certificate holds in chained deployment" for a configuration if the chained
E[L 1{cert}] is at most alpha; reported as k/21 (3 settings x 7 alphas) with the largest excess, whatever it is.
Secondary reading: if the mean absolute paired difference in weekly risk is below 0.01 in every setting, the
independent-trajectory scoring is reported as a good approximation of chained deployment; otherwise the differences
are reported as they are and the manuscript's rolling results are qualified accordingly. With 60 weeks per
configuration the hit rates have a binomial standard error of up to about 0.065; the manuscript will say so.

## Compute

the cluster `short`, 4 cores per job, at most 20 jobs at once. M and M3: one job per seed (training about 1 h and 0.5 h,
11 + at most 8 rollouts of 36 s and 20 s). T: one job per seed together with amendment 4 (training of two SACs about
6.5 h, 18 + at most 8 rollouts of about 2 min). Expected total about 550 core-hours; the actual total from sacct is
reported.
