"""Daily covariates for covariate-shift weighted CRC (rev1_weighted_analyze.py). No simulation (no rollout).

Per setting (M, T) and recorded evaluation day d (July 1 + d, the lead-in day of T excluded, as Setting.window_losses):
  temp       daily mean outdoor dry-bulb temperature, read from the evaluation environment; checked against
             WEATHER_LOAD.json (rev1_weather.py) to 1e-6
  est_load   per building (sorted name order, as analyze_rolling.arr): daily sum of the June-fitted ridge estimate of
             the cooling load (rev1_tools.DemandEstimator from prep_<S>.pkl), i.e. the same prediction the estimated
             anchor reads. Inputs are weather, calendar and occupancy only; the actual weather of each day is used
             (perfect weather forecast for the deployment week)
  ideal_load per building: daily sum of the dataset's ideal cooling load (cooling_demand_without_control), for the
             R^2 of the daily estimate only

The estimate does not depend on the seed (exogenous features); seed 0 environments are used.

Run: python experiments/rev1_weighted_covariates.py <prep_dir> <weather_load_json> <out_json>
"""
import json
import pickle
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev1_common as rc  # noqa: E402
import rev1_tools as rt  # noqa: E402


def daily_sum(x, h0, n_days):
    x = np.asarray(x, float)[h0:h0 + 24 * n_days]
    if len(x) != 24 * n_days:
        raise ValueError(f"series too short: {len(x)} < {24 * n_days}")
    return x.reshape(n_days, 24).sum(1)


def main():
    prep_d, wl_f, out_f = sys.argv[1:4]
    wl = json.load(open(wl_f))
    out = {"note": "temp: daily mean outdoor temperature; est_load/ideal_load: per building (sorted names) daily sums "
                   "(kWh); day 0 = July 1", "settings": {}}
    for S_name in ("M", "T"):
        S = rc.Setting(S_name)
        env = S.eval_env(0)
        env.reset()
        h0 = S.lead_in(env)
        n_days = len(wl[S_name]["daily_eval"]["temp"])
        est = pickle.load(open(os.path.join(prep_d, f"prep_{S_name}.pkl"), "rb"))["estimator"]
        pred = est.predict_env(env)
        blds = sorted(env.buildings, key=lambda b: b.name)
        To = np.asarray(blds[0].weather.outdoor_dry_bulb_temperature, float)
        temp = daily_sum(To, h0, n_days) / 24
        ref = np.asarray(wl[S_name]["daily_eval"]["temp"], float)
        dmax = float(np.abs(temp - ref).max())
        if dmax > 1e-6:
            raise RuntimeError(f"{S_name}: daily temperature differs from WEATHER_LOAD.json by {dmax}")
        est_load = np.stack([daily_sum(pred[b.name], h0, n_days) for b in blds])
        ideal = np.stack([daily_sum(rt._series(b, "cooling_demand_without_control"), h0, n_days) for b in blds])
        r2 = []
        for b in range(len(blds)):
            y, yh = ideal[b], est_load[b]
            r2.append(float(1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        corr_temp = [float(np.corrcoef(est_load[b], temp)[0, 1]) for b in range(len(blds))]
        out["settings"][S_name] = {"buildings": [b.name for b in blds], "lead_in_hours": h0, "n_days": n_days,
                                   "temp_check_max_abs_diff": dmax, "temp": temp.tolist(),
                                   "est_load": est_load.tolist(), "ideal_load": ideal.tolist(),
                                   "daily_r2_est_vs_ideal": r2, "corr_est_load_temp": corr_temp}
        print(f"{S_name}: {len(blds)} buildings, {n_days} days, lead-in {h0} h, temp check {dmax:.2e}, "
              f"daily R2 est median {np.median(r2):.3f}, corr(est, temp) median {np.median(corr_temp):.3f}", flush=True)
    os.makedirs(os.path.dirname(out_f), exist_ok=True)
    json.dump(out, open(out_f, "w"), indent=1)
    print("written", out_f)


if __name__ == "__main__":
    main()
