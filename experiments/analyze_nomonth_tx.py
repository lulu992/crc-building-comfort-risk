"""Aggregate the setting-T no-month diagnostic (nomonth_eval_tx.py) next to the original T runs (with `month`).

For each arm (comfort-weighted SAC, Lagrangian SAC tau = 0.1 / 0.2) and each variant (with month = the original
results_tx files, no month = results_tx_nomonth), mean over seeds of: deterministic risk on the June training month,
risk on July (days 0-30) and August (days 31-61), worst building in August, August cost ratio (grid-import kWh over the
no-control reference), mean risk of the deployment weeks used in the paper (W = 14 window starts, 7-day weeks) and the
share of those weeks at or below 0.1 / 0.2. Same loss and cost functions as analyze_rolling.py.

Run: python experiments/analyze_nomonth_tx.py ~/hcsg/results_tx ~/hcsg/results_tx_nomonth
     -> <nomonth dir>/ANALYSIS_nomonth.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from analyze_rolling import HORIZON, arr, cost_ratio, losses  # noqa: E402

ARMS = {"cw_sac": "comfort_weighted_sac", "lagr_0.1": "lagrangian_sac_0.1", "lagr_0.2": "lagrangian_sac_0.2"}
W = 14


def summarise(recs, key):
    rows = []
    for r in recs:
        nd = arr(r, "E", key, "occ").shape[1]
        weeks = [float(losses(r, "E", key, st + W, st + W + HORIZON).mean()) for st in range(0, nd - W - HORIZON + 1)]
        aug = losses(r, "E", key, 31, nd)
        row = {"seed": r["seed"], "risk_july": float(losses(r, "E", key, 0, 31).mean()), "risk_aug": float(aug.mean()),
               "worst_bldg_aug": float(aug.mean(1).max()), "cost_aug": cost_ratio(r, "E", key, 31, nd),
               "week_risk_mean": float(np.mean(weeks)),
               "week_share_le_0.1": float(np.mean(np.asarray(weeks) <= 0.1 + 1e-12)),
               "week_share_le_0.2": float(np.mean(np.asarray(weeks) <= 0.2 + 1e-12))}
        if "T" in r["runs"] and key in r["runs"]["T"]:
            row["risk_train_det"] = float(losses(r, "T", key, 0, None).mean())
        dh = r.get("dual_history", {})
        thr = key.rsplit("_", 1)[-1]
        if key.startswith("lagrangian") and thr in dh and dh[thr]:
            row["train_final_rate"] = float(np.mean(dh[thr][-1]["violation_rate"]))
            row["train_final_mu"] = float(np.mean(dh[thr][-1]["mu"]))
        rows.append(row)
    keys = [k for k in rows[0] if k != "seed"]
    mean = {k: float(np.mean([x[k] for x in rows if k in x])) for k in keys}
    rng = {k: [float(min(x[k] for x in rows if k in x)), float(max(x[k] for x in rows if k in x))] for k in keys}
    return {"n_seeds": len(rows), "seeds": sorted(x["seed"] for x in rows), "mean": mean, "range": rng, "per_seed": rows}


def main():
    d_month, d_nomonth = sys.argv[1], sys.argv[2]
    with_month = {"cw_sac": [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d_month, "rolling_T_seed*.json")))]}
    lg = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d_month, "lagrangian_T_seed*.json")))]
    with_month["lagr_0.1"] = with_month["lagr_0.2"] = lg
    out = {"window_W": W, "horizon": HORIZON, "with_month": {}, "no_month": {}, "obs_check": {}}
    for arm, key in ARMS.items():
        if with_month[arm]:
            out["with_month"][arm] = summarise(with_month[arm], key)
        recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d_nomonth, f"nomonth_T_{arm}_seed*.json")))]
        if recs:
            out["no_month"][arm] = summarise(recs, key)
            out["obs_check"][arm] = {"month_absent_all": all("month" not in r["obs_eval"]["active_observations"]
                                                             and "month" not in r["obs_train"]["active_observations"]
                                                             for r in recs),
                                     "obs_dim": sorted({r["obs_eval"]["obs_dim"] for r in recs}),
                                     "n_active_observations": sorted({len(r["obs_eval"]["active_observations"]) for r in recs}),
                                     "git_commits": sorted({r["git_commit"] for r in recs})}
    path = os.path.join(d_nomonth, "ANALYSIS_nomonth.json")
    json.dump(out, open(path, "w"), indent=1)
    for v in ("with_month", "no_month"):
        for arm, s in out[v].items():
            m = s["mean"]
            print(f"{v:10s} {arm:9s} n={s['n_seeds']:2d} june={m.get('risk_train_det', float('nan')):.3f} "
                  f"july={m['risk_july']:.3f} aug={m['risk_aug']:.3f} worst={m['worst_bldg_aug']:.3f} "
                  f"cost={m['cost_aug']:.3f} weeks={m['week_risk_mean']:.3f} <=0.1:{m['week_share_le_0.1']:.2f} "
                  f"<=0.2:{m['week_share_le_0.2']:.2f}")
    print("SAVED", path)


if __name__ == "__main__":
    main()
