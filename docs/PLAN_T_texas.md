# Analysis plan: setting T (second, independent dataset), 2026-10-19

Written and committed before any simulation of this setting was run (the only things looked at beforehand were the
dataset's schema and input CSV files, to check that the protocol can be applied). Purpose: answer three reviewer
objections to the ERE manuscript (six physical buildings, one location/climate, one season) with a dataset that
shares no buildings, weather or equipment with the 2023 CityLearn challenge data used by M, M3 and X.
The manuscript (paper_ere/) is not changed by this experiment; the user decides afterwards.

## Dataset and periods

CityLearn 2.5.0 `tx_travis_county_neighborhood`: 100 ResStock single-family houses in Travis County, Texas,
8760 hourly steps of one calendar year, LSTM indoor-temperature dynamics (`LSTMDynamicsBuilding`), one weather file.
Setting name **T**. Training period: June, hours [3624, 4344) (720 h, as M). Evaluation period: July-August,
hours [4344, 5832) (1488 h = 62 days, as M). Fixed split: calibrate on July (days 0-30), deploy on August
(days 31-61), as M. Rolling: calibrate on W in {7, 14, 28} consecutive days, deploy on the next 7 days, slide by one
day, as M. The simulation window is the full year so that CityLearn's autosizing (heat pumps, battery, PV) sees the
whole year and the equipment is identical in the training and evaluation environments; only the episode is
restricted to the period. Device sizes and sampled device parameters derive from the dataset's own random seed in
CityLearn 2.5.0, not from our seed.

## Buildings

Eligibility (computed from the input files only, by `experiments/select_tx_buildings.py`): the schema gives the
building a cooling device; its EnergyPlus ideal cooling load is positive in at least one June-August hour; and its
`hvac_mode` permits cooling (1 or 3) in every June-August hour. The eligible names are sorted and permuted with
`numpy.random.RandomState(20261019)`; the first N of that permutation are used, N = 20. N is set by CPU time:
M (6 buildings) takes about 2 h per seed on 4 CPU cores, so 20 buildings should take roughly 7 h per seed and the
whole setting fits in one day of wall clock with 10 seeds in parallel. The only allowed change: if the smoke test
(1 seed, 7-day periods, 2 training episodes) extrapolates to more than 16 h per seed for the main run, N is cut
to 12 (the first 12 of the same permutation). This decision uses timing only, never any comfort or cost number.
Seeds: 0-9.

## Actions

The dataset has a single HVAC action, `cooling_or_heating_device` in [-1, 1]. CityLearn 2.5.0
`Building.apply_actions` sets `cooling_device_action = abs(min(a, 0))` and `heating_device_action = abs(max(a, 0))`,
so a < 0 cools. In summer every controller is restricted to cooling: the upper bound of that action in each
building's action space is set to 0 (so SAC's squashed output and its exploration lie in [-1, 0]); the anchor and the
rule-based controller send minus the cooling fraction. Battery (and DHW storage where the building has one) as in M.

## Controllers and baselines (as M)

Grid-only SAC (`SolarPenaltyReward`) and comfort-weighted SAC (`SolarPenaltyAndComfortReward`, weights 1:1), each
trained 25 episodes on June; shielded SAC; demand-follow anchor at gains {0.8, 0.9, 1.0, 1.1, 1.2}, the gain with the
lowest occupied-hour violation rate on the June training period is used (calibration and deployment play no part);
SAC blend a(lambda) = (1 - lambda) a_SAC + lambda a_anchor on 11 lambda values; do-nothing ablation
a(lambda) = lambda a_anchor (seed-0 environment, no training); plug-in selection on the envelope and on the raw loss
(computed in the analysis). Rule-based baseline: CityLearn's BasicRBC maps `cooling_or_heating_device` to heating at
night (it was written for the heating season), so T uses BasicRBC's own `cooling_device` hour map (0.8 of nominal
power from 09 to 21 h, 0.4 otherwise) sent as a negative action, with BasicRBC's storage map, i.e. what M's BasicRBC
does on a cooling-only building. Primal-dual Lagrangian SAC (tau in {0.1, 0.2}, dual step 10, 25 episodes, 10 seeds)
is run only if its smoke-extrapolated wall time lets it finish within 24 h of the first full submission while the
main runs use the remaining slots of a 20-job cap; otherwise it is reported as not run.

## Loss, cost, analysis

Comfort loss per building-day: fraction of occupied hours (occupant_count > 0) with |T_in - T_cool,set| > comfort
band, exactly as M. In this dataset the cooling and heating set points are equal in every June-August hour, so this is
also CityLearn's own discomfort definition. The dataset has no price or carbon file (CityLearn prices every hour at
zero), so cost is grid-import energy (net consumption clipped at zero, kWh), i.e. a flat tariff, and the reference is
the same quantity for CityLearn's no-control building (ideal load, no storage), as for M. Ideal summer heating load
exists in a few hours for most houses; a cooling-only controller cannot serve it, which can only raise the floor.

Analysis: the unchanged `experiments/analyze_rolling.py` (generalised only so that setting T uses M's fixed split and
picks up `lagrangian_T_*` files), alpha grid {0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30}, savings alphas
{0.05, 0.10, 0.20}, deployed alpha 0.20, results in `results_tx/` with their own `ANALYSIS.json`; M's files are not
touched. `experiments/summarize_tx.py` puts the headline numbers next to M's.

## What counts as "the certificate holds"

Primary: for each of the 21 rolling configurations (3 windows x 7 alphas), the mean over all seeds and window
positions of (deployed-week risk) x 1{certificate issued} is at most alpha. The result is reported as k/21 together
with the largest excess, whatever it is. Reported without a pass/fail threshold: certificate (non-abstention) rate,
per-week hit rate of certified deployments by margin bin (alpha minus window floor: 0-0.05, 0.05-0.10, 0.10-0.15,
>= 0.15), the worst building (pooled CRC, fixed split and rolling), per-building CRC, savings floors and their
coverage, Lagrangian and comfort-weighted SAC deployment risk, and whether the do-nothing ablation reaches the same
certified points as the SAC blend (fixed split and W = 14). If the dynamics or the action mapping misbehave in the
smoke test (for example the anchor cannot keep any building near its set point), the setting is stopped and the
reason documented instead of being tuned.

## Amendments made after the smoke test and before any full run

2026-10-19 (1). The smoke test uses 12-day periods, not 7: CityLearn's SAC ends exploration after one episode but
only normalises (and can act) once its buffer holds a 256-sample batch, so a 168-step episode crashes. Smoke only.

2026-10-19 (2). Evaluation episodes start one day early (hour 4320, June 30); that lead-in day is simulated under
the same controller but not recorded, so the recorded period is still July-August, 62 days. Reason: CityLearn 2.5.0
books the ideal load of an episode's first step at reset() and again when the first action is applied, so the first
step only has nominal power minus load/COP of heat-pump capacity left. One selected house (...224341) has a 15.5 kWh
ideal cooling load at 00:00 on July 1 and fails CityLearn's capacity assertion at that step. A check of all 20
selected houses (2 x load/COP <= nominal at the first step) passes for starts 3624 (June training, unchanged) and
4320, and fails only that house at 4344. A side effect is that the 13 LSTM warm-up hours (ideal load) fall on the
lead-in day rather than on July 1. M has no lead-in; its first evaluation day contains the warm-up. Nothing else
changes.

## Amendment 3 (2026-10-20): no-month diagnostic, written and committed before these runs

Why. After the full T runs every learned controller sits at 0.93-0.96 deployed risk on T (the Lagrangian SAC meets
its threshold on its own June month, 0.066 and 0.120, and then reaches 0.93-0.94 in July-August), against 0.34-0.52
on M. T's default observation set contains `month`; M's does not. `month` is the only calendar observation T has
and M lacks (`hour` and `day_type` are in both; checked against the two schema files). Every learned policy is
trained on June only, so in July-August it receives a month value it never saw. Before the T controller results are
interpreted as evidence about the new climate, this confound is tested. The manuscript will not claim that the
Lagrangian SAC's deployment failure on M generalises to T until this diagnostic is in.

What is run. `experiments/nomonth_eval_tx.py`: the comfort-weighted SAC arm and the primal-dual Lagrangian SAC arm
(threshold 0.1 and 0.2, dual step 10), each trained 25 episodes on June and rolled out deterministically on
July-August (with the one-day lead-in of amendment 2) and on June, exactly as in the main T runs except that `month`
is switched off (`active = false`) in the schema of every environment, training and evaluation. Same 20 houses,
same seeds 0-9, same code otherwise; one Slurm task per arm and seed (30 tasks, `experiments/slurm_tx/nomonth.sbatch`,
`short`, 4 cores). Results go to a separate directory (`results_tx_nomonth`, repo `results_tx_nomonth/`);
the original T files are not touched. A mechanics-only smoke run (12-day periods, 2 episodes) precedes the array and
is discarded. Grid-only SAC, the shielded SAC and the SAC used inside the CRC blend are not rerun (the CRC blend
certifies only at lambda 0.9-1.0 on T, i.e. essentially the anchor).

What is reported, whatever it shows (`experiments/analyze_nomonth_tx.py`): for each arm, with and without `month`,
the mean over seeds of the June (training-month) risk, the July and August risk, the worst house in August, the
August cost ratio, the mean risk of the W = 14 deployment weeks and the share of those weeks at or below the
threshold. Reading fixed in advance: if the mean August risk of all three arms without `month` falls below 0.6
(the top of M's range, 0.34-0.52, plus a margin), the 0.93-0.96 is reported as an artefact of the unseen month input
and the no-month numbers become the T controller comparison in the manuscript; if it stays above 0.8 for all three,
the high risk is reported as not explained by the month input; anything else is reported arm by arm as it is.

## Amendment 4 (2026-10-20): uniform no-month setting T, written and committed before these runs

Why. An external review pointed out that after amendment 3 the comparison in setting T is not uniform: the
comfort-weighted SAC and the Lagrangian SACs were rerun without `month`, but the grid-only SAC inside the CRC blend
(and therefore every CRC result on T), the shielded SAC and the grid-only SAC baseline still observe `month` while
being trained on June only. All T numbers in the manuscript are to come from one environment in which no learned
controller observes the month.

What is run. `experiments/rolling_eval_tx_nm.py`: the main T protocol of `rolling_eval_tx.py` (same 20 houses,
seeds 0-9, 25 training episodes, grid-only and comfort-weighted SAC, anchor-gain rule on June, 11-value lambda grid,
anchor gains, summer BasicRBC, shielded SAC, one-day lead-in), with `month` switched off in every environment through
`nomonth_eval_tx.make_env`, and Python's `random` seeded in addition to numpy and torch. The same job then runs the
chained deployment of docs/PLAN_chained.md with the same grid-only SAC. The Lagrangian SACs are not retrained: the
no-month runs of amendment 3 (same seeds, same budget, same environment builder) are copied unchanged into the
uniform directory by `experiments/merge_lagr_nomonth_tx.py`. The do-nothing ablation runs no learned controller, so it
cannot depend on the observation; it is rerun in the no-month environment (`experiments/ablation_noop_tx_nm.py`)
only so that every T file comes from the same builder, and compared with the original file (expected identical).
Results: `results_tx_nm` (repo `results_tx_nm/`), analysed with the unchanged `analyze_rolling.py`;
`results_tx/` and `results_tx_nomonth/` are not touched. A mechanics-only smoke run (12-day periods, 2 episodes)
precedes the array and is discarded.

What is reported. Everything listed under "What counts as the certificate holds" above, from the uniform runs:
k/21 rolling configurations with E[L 1{cert}] <= alpha and the largest excess, certificate rates, per-week hit rates
(also by margin bin), worst house and per-building CRC, savings floors and coverage, the controller comparison
(comfort-weighted SAC from the uniform run; Lagrangian SAC from amendment 3), and the do-nothing ablation comparison.
The manuscript's T numbers will all come from these runs; the runs with `month` (results_tx/) are kept only as the
documented diagnostic of amendment 3 (table tab:nomonth). The comfort-weighted SAC of the uniform run is a new
training run (it is trained after the grid-only SAC in the same process, as in rolling_eval_tx.py) and will not
coincide with the amendment-3 diagnostic run; both are reported.
