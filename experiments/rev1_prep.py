"""Fit the cooling-load estimator and the ARX calibration twin of one setting, on the TRAINING month only.

Cooling-load estimator (rev1_tools.DemandEstimator): ridge regression of the ideal cooling load on outdoor weather,
calendar and occupancy, per building, fitted on June. Reported: R^2, normalised MAE and bias on June and on
July-August (the latter is not used for anything but the report).

ARX twin (rev1_tools.ArxTwin): per building, T_t - T_{t-1} regressed on the previous indoor temperature, weather,
occupancy, delivered cooling and hour, from June rollouts of the plant (CityLearn's LSTM building) under excitation
controllers: the ideal-load anchor at gains 0.5, 0.7, 1.1, 1.3 and two random piecewise-constant scalings of it. Held
out for validation: the anchor at gain 1.0 and a third random scaling. Reported: one-step RMSE and the RMSE of 24-hour
open-loop simulations started from the plant state at midnight, on the held-out June rollouts and on July-August under
the anchor (gain 1.0).

Run: python experiments/rev1_prep.py --setting M --out_dir ~/hcsg/rev1/prep
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import rev1_common as rc
import rev1_tools as rt
from citylearn_env import rollout

FIT_GAINS, VAL_GAIN = (0.5, 0.7, 1.1, 1.3), 1.0
FIT_RANDOM, VAL_RANDOM = (1, 2), 3


def random_scaled_anchor(S, env, seed, hold=4, lo=0.3, hi=1.5):
    rng = np.random.default_rng(seed)
    n = env.time_steps
    u = np.repeat(rng.uniform(lo, hi, size=(len(env.buildings), n // hold + 2)), hold, axis=1)
    def dem(e, bi):
        return rt.ideal_demand(e, bi) * float(u[bi, int(e.time_step)])
    return S.anchor(env, 1.0, dem)


def run(S, seed, make_policy):
    env = S.train_env(seed)
    rollout(env, make_policy(env))
    return env


def open_loop_rmse(twin, env, h0, skip_days=1):
    """24-h open-loop runs of the twin from the plant's state at each midnight, plant inputs; RMSE per building."""
    n_days = (env.time_steps - 1 - h0) // 24     # the last hour of an episode is never stepped
    out = {}
    for b in env.buildings:
        T = np.asarray(b.energy_simulation.indoor_dry_bulb_temperature, float)
        err = []
        for d in range(skip_days, n_days):
            t0 = h0 + 24 * d
            sim = twin.free_run(b, t0, t0 + 24)
            err.append(sim - T[t0:t0 + 24])
        e = np.concatenate(err)
        out[b.name] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mean_err": float(e.mean()),
                       "p95_abs": float(np.quantile(np.abs(e), 0.95))}
    return out


def summary(d):
    vals = [v for v in d.values()]
    keys = [k for k in vals[0] if isinstance(vals[0][k], (int, float)) and vals[0][k] is not None]
    return {k: {"mean": float(np.mean([v[k] for v in vals])), "max": float(np.max([v[k] for v in vals])),
                "min": float(np.min([v[k] for v in vals]))} for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    rep = {"setting": args.setting, "seed": args.seed, "git_commit": rc.git_commit(), "train_period": list(S.train_period)}
    t_all = time.time()

    # cooling-load estimator -------------------------------------------------------------------------------------
    env_tr = S.train_env(args.seed); env_tr.reset()
    est = rt.DemandEstimator().fit(env_tr)
    env_ev = S.eval_env(args.seed); env_ev.reset()
    rep["demand_estimator"] = {"train": est.fit_report, "eval": est.report_env(env_ev, h0=S.lead_in(env_ev)),
                               "train_summary": summary(est.fit_report),
                               "eval_summary": summary(est.report_env(env_ev, h0=S.lead_in(env_ev)))}

    # ARX twin ---------------------------------------------------------------------------------------------------
    h_skip = 24          # LSTM warm-up hours (dataset temperatures) are not used
    fit_envs = [run(S, args.seed, lambda e, g=g: S.anchor(e, g)) for g in FIT_GAINS]
    fit_envs += [run(S, args.seed, lambda e, r=r: random_scaled_anchor(S, e, r)) for r in FIT_RANDOM]
    rows = {}
    for e in fit_envs:
        for b in e.buildings:
            rows.setdefault(b.name, []).append(rt.arx_dataset(b, h_skip, e.time_steps - 1))
    twin = rt.ArxTwin().fit(rows)
    val_envs = {"anchor_g1.0": run(S, args.seed, lambda e: S.anchor(e, VAL_GAIN)),
                "random_scaled": run(S, args.seed, lambda e: random_scaled_anchor(S, e, VAL_RANDOM))}
    rep["arx"] = {"names": list(rt.ARX_NAMES), "fit": twin.report, "validation_june": {}, "eval_julaug": {}}
    for k, e in val_envs.items():
        one = {}
        for b in e.buildings:
            X, y = rt.arx_dataset(b, h_skip, e.time_steps - 1)
            one[b.name] = {"one_step_rmse": float(np.sqrt(np.mean((X @ twin.theta[b.name] - y) ** 2)))}
        ol = open_loop_rmse(twin, e, 0)
        rep["arx"]["validation_june"][k] = {"one_step": summary(one), "open_loop_24h": summary(ol), "per_building": ol}
    env_jul = S.eval_env(args.seed)
    rollout(env_jul, S.anchor(env_jul, VAL_GAIN))
    ol = open_loop_rmse(twin, env_jul, S.lead_in(env_jul))
    rep["arx"]["eval_julaug"]["anchor_g1.0"] = {"open_loop_24h": summary(ol), "per_building": ol}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"prep_{args.setting}.pkl"), "wb") as f:
        pickle.dump({"estimator": est, "twin": twin}, f)
    rep["wall_seconds"] = time.time() - t_all
    json.dump(rep, open(os.path.join(args.out_dir, f"prep_{args.setting}.json"), "w"), indent=1)
    print(json.dumps({"demand_eval": rep["demand_estimator"]["eval_summary"],
                      "arx_val": {k: v["open_loop_24h"] for k, v in rep["arx"]["validation_june"].items()},
                      "arx_julaug": rep["arx"]["eval_julaug"]["anchor_g1.0"]["open_loop_24h"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
