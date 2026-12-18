# Conformal risk control for learned building-energy controllers: code and results

This repository accompanies the Letter *Calibrating learned building-energy controllers for a stated
comfort risk: what conformal risk control guarantees and what a learned controller adds* by Danqing Ma and Xiaoming Ma (Northeastern University), accepted
in *Electronics Letters* (manuscript ELL-2026-10-0563, 2026), and its Supplementary Material. It contains the code of every experiment, the per-run result files, the result summaries behind every
number, table and figure, the scripts that regenerate the tables and figures from them, and the job scripts of the
cluster runs. The CityLearn data sets are not redistributed; CityLearn 2.5.0 downloads them on first use.

**Start with [`REPRODUCE.md`](REPRODUCE.md).** It gives the environment, a map from every table and figure of the
Letter and the Supplementary Material to its summary file and generator, and three levels of checks:

```bash
python experiments/verify_tables.py      # 1. every table and number macro regenerates byte for byte from the summaries
                                         # 2. summaries from the per-run files: REPRODUCE.md, "Level 2"
                                         # 3. per-run files by simulation: REPRODUCE.md, "Level 3"
```

## Layout

| Path | Content |
|---|---|
| `src/citylearn_env.py`, `src/conformal.py`, `src/comfort_fallback.py`, `src/lagrangian_reward.py` | CityLearn environments and daily comfort records; CRC with abstention (unit tests in `src/test_conformal.py`); demand-following anchor; Lagrangian reward |
| `src/rev1_tools.py` | Cost reward, demand-informed SAC, ridge cooling-load estimate, ARX twin, state-estimation noise (first revision) |
| `src/mpc_controller.py` | Model predictive control reference (second revision) |
| `experiments/rolling_eval*.py`, `lagrangian_eval*.py`, `chained_eval.py`, `ablation_noop*.py`, `nomonth_eval_tx.py` | Experiments of the submitted analysis (counterfactual rolling protocol, settings M, X/M3 and T) |
| `experiments/analyze_*.py`, `compare_controllers.py`, `anchor_hotcold.py`, `weather_summary_tx.py` | Their offline analyses |
| `experiments/rev1_*.py` | First revision: training, counterfactual controls, realised-state calibration with exact and ARX twins, split-calibrated and per-building fallbacks, load forecasters, and their analyses |
| `experiments/rev2_*.py` | Second revision: realised-state sweeps of load bias, forecast noise, twin and state errors and calibration length; offline analyses; MPC reference |
| `experiments/make_tables_*.py`, `make_figures_v2.py` | Generators of every table, number macro and data figure |
| `experiments/verify_tables.py`, `compare_json.py`, `dump_config.py` | Verification of the tables and summaries; dump of the effective configuration |
| `experiments/slurm_*/` | Slurm job scripts and job lists of the cluster runs |
| `configs/effective_config.json` | Every parameter the code uses, written from the code by `dump_config.py`; `configs/tx_buildings.json`: the 20 houses of setting T |
| `docs/PLAN_T_texas.md`, `docs/PLAN_chained.md` | Analysis plans of setting T and of the chained deployment of the submitted analysis |
| `results_rolling/`, `results_tx*/`, `results_compare/`, `results_chained/` | Per-run files (raw runs of setting T and of the chained deployment as `raw_*.tar.gz`) and summaries of the submitted analysis |
| `results_rev1/` | Summaries of the first revision; per-run files in `results_rev1/raw/` (archive in two parts) |
| `results_rev2/` | Summaries of the second revision |
| `tables_reference/` | The table and macro files that the manuscript's LaTeX source inputs, against which `verify_tables.py` compares |

Paths of the original compute directory inside the result files are written relative to the repository root.
Figures 1 and 2 of the Supplementary Material are schematics and are not generated from data.

## License

MIT (see [`LICENSE`](LICENSE)). The CityLearn data sets keep their own licence.
