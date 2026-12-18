"""Cooling-load estimation: ridge estimators versus the TimesFM time-series foundation model (reviewer request).

The demand-following anchor needs the current-hour ideal cooling load D_t of every building. We compare, on
July-August of settings M and T, per building and pooled (RMSE, MAE, R^2 against the ideal load):

  (a)    ridge     the existing estimator rev1_tools.DemandEstimator (exogenous features only, fitted on June).
  (b)    ridge_lag (a) + metered-load features: load at t-24 h and the mean of the previous 24 h (t-24..t-1).
  (b_da) ridge_lag_da  day-ahead variant of (b): load at t-24 h and the mean of the previous calendar day, i.e. only
                   information available at 00:00 of the forecast day (same information set as (c)/(d)).
  (c)    timesfm_cov  TimesFM 2.5 (200M), zero-shot, rolling: each day at 00:00 forecast the next 24 h from the previous
                   C days of load, with covariates through forecast_with_covariates (in-context XReg linear model):
                   outdoor temperature, humidity, direct and diffuse solar, occupant count, cooling set-point
                   (numerical) and hour of day (categorical). Covariates over the forecast day are the ACTUAL values,
                   i.e. weather and occupancy are treated as a perfect forecast.
  (d)    timesfm      as (c) without covariates.
  (e)    timesfm_cov_1h / timesfm_1h  supplementary: (c)/(d) rolled every hour with horizon 1 (load metered up to t-1),
                   the same information set as (b); settings (C, mode) taken from the daily selection, no new selection.

(b)-(e) assume that the past hourly cooling load of each building is metered; (a) does not. The ideal load is the
dataset column `cooling_demand` (EnergyPlus ideal load), which CityLearn copies into
energy_simulation.cooling_demand_without_control (the estimator target of rev1_tools) and into cooling_demand before
any action; it is read here directly from the building CSV files and checked against the reset environments.

Protocol: nothing is fitted or selected on July-August. The ridge models are fitted on June. TimesFM settings
(context length C in days, XReg mode) are chosen by pooled RMSE on the last June week (validation forecast days),
from a grid fixed before any run: C in {7, 14, 21} days for M (June is the first month of the M data, so at most 23
days of history exist before the validation week) and C in {7, 14, 21, 28, 56} days for T; mode in
{"xreg + timesfm", "timesfm + xreg"}. July-August is forecast once with the selected settings.

Two stages, two environments:
  --stage data  (CityLearn venv)   reproduces (a) through the prep pipeline, checks it against prep_<S>.json, checks the
                                   CSV series against the environments, fits (a), (b), (b_da); writes data_<S>.npz.
  --stage tsfm  (TimesFM venv)     runs (c)-(e), computes all metrics, writes timesfm_<S>.json.

Run:
  CODE_COMMIT=... ~/hcsg/envs/cl/bin/python experiments/rev1_tsfm_timesfm.py --stage data --setting M --out_dir ~/hcsg/rev1/tsfm
  ~/hcsg/envs/tsfm_timesfm/bin/python experiments/rev1_tsfm_timesfm.py --stage tsfm --setting M --out_dir ~/hcsg/rev1/tsfm
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")
PREP_DIR = os.path.expanduser("~/hcsg/rev1/prep")
RIDGE = 1e-2                      # as rev1_tools.DemandEstimator
COV_NUM = ("outdoor_dry_bulb_temperature", "outdoor_relative_humidity", "direct_solar_irradiance",
           "diffuse_solar_irradiance", "occupant_count", "indoor_dry_bulb_temperature_cooling_set_point")
GRID_C = {"M": (7, 14, 21), "T": (7, 14, 21, 28, 56)}
MODES = ("xreg + timesfm", "timesfm + xreg")
VAL_DAYS = 7                      # last June week


# ----------------------------------------------------------------------------------------------------------------
# periods and raw series
# ----------------------------------------------------------------------------------------------------------------
def periods(setting):
    """(dataset, june, julaug) as dataset row ranges [start, end)."""
    if setting == "M":
        return "citylearn_challenge_2023_phase_3_1", (0, 720), (720, 2208)
    return "tx_travis_county_neighborhood", (3624, 4344), (4344, 5832)


def building_names(setting):
    if setting == "M":
        return [f"Building_{i}" for i in range(1, 7)]
    sel = json.load(open(os.path.join(HERE, "..", "configs", "tx_buildings.json")))["selected"]
    return list(sel[:20])


def raw_series(setting):
    """Full-length dataset series per building: dict name -> DataFrame with load, covariates and hour."""
    ds, _, _ = periods(setting)
    root = os.path.join(CACHE, ds)
    schema = json.load(open(os.path.join(root, "schema.json")))
    out = {}
    for name in building_names(setting):
        bs = schema["buildings"][name]
        e = pd.read_csv(os.path.join(root, bs["energy_simulation"]))
        w = pd.read_csv(os.path.join(root, bs["weather"]))
        if len(e) != len(w):
            raise ValueError(f"{name}: {len(e)} energy rows, {len(w)} weather rows")
        df = pd.DataFrame({"load": e["cooling_demand"].astype(float),
                           "hour": e["hour"].astype(int) % 24,
                           "day_type": e["day_type"].astype(int)})
        for c in COV_NUM:
            df[c] = (w[c] if c in w.columns else e[c]).astype(float)
        out[name] = df
    return out


# ----------------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------------
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss = float(((y - y.mean()) ** 2).sum())
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "r2": float(1 - (e ** 2).sum() / ss) if ss > 0 else None,
            "nmae": float(np.abs(e).sum() / max(np.abs(y).sum(), 1e-9)),
            "bias": float(e.sum() / max(y.sum(), 1e-9))}


def summarise(y_by_b, p_by_b):
    per = {b: metrics(y_by_b[b], p_by_b[b]) for b in y_by_b}
    names = list(y_by_b)
    pooled = metrics(np.concatenate([y_by_b[b] for b in names]), np.concatenate([p_by_b[b] for b in names]))
    r2 = [per[b]["r2"] for b in names]
    worst = names[int(np.argmin(r2))]
    return {"per_building": per, "pooled": pooled,
            "mean_building": {k: float(np.mean([per[b][k] for b in names])) for k in ("rmse", "mae", "r2", "nmae")},
            "worst_building": {"name": worst, "r2": per[worst]["r2"], "rmse": per[worst]["rmse"]}}


# ----------------------------------------------------------------------------------------------------------------
# stage 1: ridge estimators (CityLearn venv)
# ----------------------------------------------------------------------------------------------------------------
def ridge_fit(X, y, ridge=RIDGE):
    """Exactly the procedure of rev1_tools.DemandEstimator.fit (standardised columns, intercept not penalised)."""
    n = len(y)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    mu[0], sd[0] = 0.0, 1.0
    Z = (X - mu) / sd
    A = Z.T @ Z + ridge * n * np.eye(Z.shape[1])
    A[0, 0] -= ridge * n
    w = np.linalg.solve(A, Z.T @ y)
    return lambda Xn: np.clip(((Xn - mu) / sd) @ w, 0.0, None)


def lag_features(load, rows, day_ahead):
    """Metered-load features for dataset rows `rows`: load[t-24] and the mean of the previous 24 h (t-24..t-1) or,
    day_ahead, the mean of the previous calendar day (requires rows to start at midnight-aligned dataset rows)."""
    t = np.asarray(rows)
    if t.min() < 24:
        raise ValueError("lag features need 24 h of history")
    l24 = load[t - 24]
    if not day_ahead:
        m24 = np.array([load[s - 24:s].mean() for s in t])
    else:
        d0 = (t // 24) * 24                                  # midnight of the row's day (dataset rows start at 00:00)
        m24 = np.array([load[s - 24:s].mean() for s in d0])
    return np.column_stack([l24, m24])


def stage_data(args):
    import rev1_common as rc
    import rev1_tools as rt

    S = rc.Setting(args.setting)
    ds, june, julaug = periods(args.setting)
    raw = raw_series(args.setting)
    names = building_names(args.setting)

    env_tr = S.train_env(args.seed); env_tr.reset()
    env_ev = S.eval_env(args.seed); env_ev.reset()
    h0 = S.lead_in(env_ev)
    tr_start = env_tr.episode_tracker.episode_start_time_step if args.setting == "T" else june[0]
    ev_start = env_ev.episode_tracker.episode_start_time_step if args.setting == "T" else julaug[0]
    checks = {"train_episode_start_row": int(tr_start), "eval_episode_start_row": int(ev_start), "eval_lead_in": h0}
    if sorted(b.name for b in env_tr.buildings) != sorted(names) or \
            [b.name for b in env_tr.buildings] != [b.name for b in env_ev.buildings]:
        raise ValueError("building sets of the environments differ from the dataset list")
    names = [b.name for b in env_tr.buildings]           # environment order (as prep_<S>.json)

    # CSV series against the reset environments (target and covariates)
    max_dev = {}
    for env, start in ((env_tr, tr_start), (env_ev, ev_start)):
        n = env.time_steps
        for b in env.buildings:
            df = raw[b.name]
            pairs = {"load": rt._series(b, "cooling_demand_without_control")[:n]}
            for c in COV_NUM:
                pairs[c] = rt._series(b, c)[:n]
            for k, v in pairs.items():
                ref = df["load" if k.startswith("load") else k].to_numpy()[start:start + n]
                d = float(np.max(np.abs(v - ref)))
                max_dev[k] = max(max_dev.get(k, 0.0), d)
    checks["max_abs_dev_csv_vs_env"] = max_dev
    if max_dev["load"] > 1e-4:
        raise ValueError(f"CSV load differs from the environment: {max_dev}")

    # (a) reproduce the prep estimator
    est = rt.DemandEstimator().fit(env_tr)
    rep_a = est.report_env(env_ev, h0=h0)
    prep = json.load(open(os.path.join(PREP_DIR, f"prep_{args.setting}.json")))["demand_estimator"]["eval"]
    dev = max(abs(rep_a[b]["r2"] - prep[b]["r2"]) for b in names)
    checks["prep_r2_max_abs_dev"] = dev
    checks["prep_r2_mean"] = float(np.mean([prep[b]["r2"] for b in names]))
    if dev > 1e-6:
        raise ValueError(f"(a) does not reproduce prep_{args.setting}.json: max |dR2| = {dev}")
    pred_a = est.predict_env(env_ev)

    # (b) and (b_da): same features + metered-load lags, same ridge, fitted on June
    n_tr, n_ev = env_tr.time_steps, env_ev.time_steps
    rows_tr = np.arange(tr_start, tr_start + n_tr)
    rows_ev = np.arange(ev_start, ev_start + n_ev)
    keep_tr = rows_tr >= 24                                  # M: the first June day has no history
    checks["june_rows_used_for_lag_models"] = int(keep_tr.sum())
    eval_rows = np.arange(julaug[0], julaug[1])
    sl = slice(h0, h0 + len(eval_rows))
    if not np.array_equal(rows_ev[sl], eval_rows):
        raise ValueError("evaluation rows misaligned")
    out = {"rows": eval_rows, "names": np.array(names)}
    for bi, b in enumerate(env_tr.buildings):
        load = raw[b.name]["load"].to_numpy()
        Xtr = rt.demand_features(b, n_tr)
        Xev = rt.demand_features(env_ev.buildings[bi], n_ev)
        ytr = load[rows_tr]
        out[f"y/{b.name}"] = load[eval_rows]
        out[f"ridge/{b.name}"] = pred_a[b.name][sl]
        for key, da in (("ridge_lag", False), ("ridge_lag_da", True)):
            Ltr = lag_features(load, rows_tr[keep_tr], da)
            Lev = lag_features(load, rows_ev, da)
            f = ridge_fit(np.column_stack([Xtr[keep_tr], Ltr]), ytr[keep_tr])
            out[f"{key}/{b.name}"] = f(np.column_stack([Xev, Lev]))[sl]
        if np.max(np.abs(out[f"y/{b.name}"] - rt._series(env_ev.buildings[bi],
                                                          "cooling_demand_without_control")[sl])) > 1e-4:
            raise ValueError(f"{b.name}: evaluation target misaligned")
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, f"data_{args.setting}.npz"), **out)
    json.dump(checks, open(os.path.join(args.out_dir, f"data_{args.setting}_checks.json"), "w"), indent=1)
    print(json.dumps(checks, indent=1))
    ys = {b: out[f"y/{b}"] for b in names}
    for k in ("ridge", "ridge_lag", "ridge_lag_da"):
        s = summarise(ys, {b: out[f"{k}/{b}"] for b in names})
        print(k, "pooled", s["pooled"], "mean_r2", s["mean_building"]["r2"], "worst", s["worst_building"], flush=True)


# ----------------------------------------------------------------------------------------------------------------
# stage 2: TimesFM (TimesFM venv)
# ----------------------------------------------------------------------------------------------------------------
class TimesFMRunner:
    """Two compiled copies of TimesFM 2.5: a batched one for plain forecasts and a batch-1 one for
    forecast_with_covariates. The XReg linear model of TimesFM is ONE regression over all series passed in a call
    (xreg_lib.BatchedInContextXRegLinear concatenates the contexts), so covariate forecasts are made one task per call:
    each building and forecast origin gets its own in-context regression on its own past only (batching origins would
    fit the regression on later contexts and leak July-August load into earlier forecasts)."""

    def __init__(self, max_context, max_horizon=24, batch=64):
        import torch
        import timesfm
        torch.set_float32_matmul_precision("high")
        self.cfg = dict(max_context=int(max_context), max_horizon=int(max_horizon), normalize_inputs=True,
                        use_continuous_quantile_head=True, force_flip_invariance=True,
                        infer_is_positive=True, fix_quantile_crossing=True)
        self.models = {}
        # return_backcast is required by forecast_with_covariates; it must be off for plain forecast(), whose point
        # output would otherwise start with the backcast instead of the forecast.
        for key, bs, back in (("plain", batch, False), ("cov", 1, True)):
            m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch",
                                                               force_download=False)
            m.compile(timesfm.ForecastConfig(per_core_batch_size=bs, return_backcast=back, **self.cfg))
            self.models[key] = m
        self.max_context = self.models["plain"].forecast_config.max_context
        self.compiled = {k: dataclass_dict(m.forecast_config) for k, m in self.models.items()}

    def run(self, tasks, horizon, use_cov, mode):
        """tasks: list of (context_load, cov_num dict name->array(len ctx+h), hour array(len ctx+h)).
        Returns array (len(tasks), horizon) clipped at 0."""
        for c, _, _ in tasks:
            if len(c) > self.max_context:
                raise ValueError(f"context {len(c)} above compiled max_context {self.max_context}")
        if not use_cov:
            m = self.models["plain"]
            point, _ = m.forecast(horizon=horizon, inputs=[np.asarray(c, np.float32) for c, _, _ in tasks])
            out = np.asarray(point)[:, :horizon]
        else:
            m = self.models["cov"]
            rows = []
            for c, cv, h in tasks:
                if len(h) != len(c) + horizon:
                    raise ValueError("covariate length != context + horizon")
                point, _ = m.forecast_with_covariates(
                    inputs=[np.asarray(c, np.float32)],
                    dynamic_numerical_covariates={k: [np.asarray(cv[k], float)] for k in COV_NUM},
                    dynamic_categorical_covariates={"hour": [np.asarray(h, int)]},
                    xreg_mode=mode, normalize_xreg_target_per_input=True, ridge=0.0, force_on_cpu=True)
                rows.append(np.asarray(point[0])[:horizon])
            out = np.stack(rows)
        if out.shape != (len(tasks), horizon) or not np.all(np.isfinite(out)):
            raise ValueError(f"bad TimesFM output {out.shape}")
        return np.clip(out, 0.0, None)


def dataclass_dict(x):
    import dataclasses
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(x).items()}


def make_tasks(raw, names, starts, C, horizon):
    """Forecast tasks: for each building and each forecast origin s (dataset row), context rows [s - 24 C, s),
    covariates over [s - 24 C, s + horizon). Returns tasks and their (building, origin) keys."""
    tasks, keys = [], []
    for b in names:
        df = raw[b]
        load = df["load"].to_numpy()
        cov = {k: df[k].to_numpy() for k in COV_NUM}
        hour = df["hour"].to_numpy()
        for s in starts:
            lo = s - 24 * C
            if lo < 0:
                raise ValueError(f"context of {C} days before row {s} starts before the data")
            tasks.append((load[lo:s], {k: v[lo:s + horizon] for k, v in cov.items()}, hour[lo:s + horizon]))
            keys.append((b, s))
    return tasks, keys


def forecast_rows(runner, raw, names, rows, C, use_cov, mode, hourly, chunk=2048):
    """Predictions for dataset rows `rows` (contiguous, midnight-aligned) per building."""
    horizon = 1 if hourly else 24
    starts = list(rows) if hourly else list(range(rows[0], rows[-1] + 1, 24))
    tasks, keys = make_tasks(raw, names, starts, C, horizon)
    preds = []
    t0 = time.time()
    for i in range(0, len(tasks), chunk):
        preds.append(runner.run(tasks[i:i + chunk], horizon, use_cov, mode))
        if len(tasks) > chunk:
            print(f"  {min(i + chunk, len(tasks))}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    P = np.concatenate(preds)
    out = {b: np.empty(len(rows)) for b in names}
    r0 = rows[0]
    for (b, s), p in zip(keys, P):
        out[b][s - r0:s - r0 + horizon] = p
    return out


def stage_tsfm(args):
    import torch
    import jax                                               # fail fast if the XReg backend cannot load
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    import importlib.metadata as im
    ds, june, julaug = periods(args.setting)
    raw = raw_series(args.setting)
    data = np.load(os.path.join(args.out_dir, f"data_{args.setting}.npz"))
    names = [str(n) for n in data["names"]]
    eval_rows = data["rows"]
    if not (eval_rows[0] == julaug[0] and eval_rows[-1] == julaug[1] - 1):
        raise ValueError("data npz rows differ from the setting")
    for b in names:
        if np.max(np.abs(data[f"y/{b}"] - raw[b]["load"].to_numpy()[eval_rows])) > 1e-9:
            raise ValueError(f"{b}: npz target differs from CSV")
    ys = {b: data[f"y/{b}"] for b in names}

    t_all = time.time()
    max_c = max(GRID_C[args.setting]) * 24
    runner = TimesFMRunner(max_context=max_c, max_horizon=24)
    rep = {"setting": args.setting, "dataset": ds, "june_rows": list(june), "julaug_rows": list(julaug),
           "buildings": names,
           "model": "google/timesfm-2.5-200m-pytorch (TimesFM 2.5, 200M), torch backend, zero-shot",
           "timesfm_package": im.version("timesfm"),
           "timesfm_git_commit": open(os.path.expanduser("~/hcsg/tsfm_src/timesfm_commit.txt")).read().strip(),
           "torch": torch.__version__, "device": "cpu", "forecast_config": runner.compiled,
           "covariates": {"numerical": list(COV_NUM), "categorical": ["hour"],
                          "assumption": "actual weather/occupancy/set-point over the forecast day (perfect forecast)"},
           "information": {"ridge": "exogenous features only, no load history",
                           "ridge_lag": "+ metered load at t-24 and mean of t-24..t-1 (hour-ahead information)",
                           "ridge_lag_da": "+ metered load at t-24 and mean of the previous day (day-ahead information)",
                           "timesfm_cov / timesfm": "metered load up to 00:00 of the day, 24-h horizon (day-ahead)",
                           "timesfm_cov_1h / timesfm_1h": "metered load up to t-1, 1-h horizon (hour-ahead)"},
           "selection": {}, "timing_s": {}}

    # ---- selection on the last June week -------------------------------------------------------------------------
    val_rows = np.arange(june[1] - 24 * VAL_DAYS, june[1])
    yv = {b: raw[b]["load"].to_numpy()[val_rows] for b in names}
    val = {}
    t0 = time.time()
    for C in GRID_C[args.setting]:
        p = forecast_rows(runner, raw, names, val_rows, C, False, None, hourly=False)
        val[f"nocov|C={C}"] = summarise(yv, p)["pooled"]
        for mode in MODES:
            p = forecast_rows(runner, raw, names, val_rows, C, True, mode, hourly=False)
            val[f"cov|{mode}|C={C}"] = summarise(yv, p)["pooled"]
        print("val C", C, {k: round(v["rmse"], 4) for k, v in val.items() if k.endswith(f"C={C}")}, flush=True)
    rep["timing_s"]["selection"] = time.time() - t0
    best_cov = min((k for k in val if k.startswith("cov|")), key=lambda k: val[k]["rmse"])
    best_nocov = min((k for k in val if k.startswith("nocov|")), key=lambda k: val[k]["rmse"])
    cov_mode, cov_C = best_cov.split("|")[1], int(best_cov.split("C=")[1])
    nocov_C = int(best_nocov.split("C=")[1])
    rep["selection"] = {"validation_rows": [int(val_rows[0]), int(val_rows[-1]) + 1], "criterion": "pooled RMSE",
                        "grid_C_days": list(GRID_C[args.setting]), "modes": list(MODES), "validation": val,
                        "timesfm_cov": {"C_days": cov_C, "mode": cov_mode},
                        "timesfm": {"C_days": nocov_C}}
    print("selected", rep["selection"]["timesfm_cov"], rep["selection"]["timesfm"], flush=True)

    # ---- July-August, once ---------------------------------------------------------------------------------------
    preds = {k: {b: data[f"{k}/{b}"] for b in names} for k in ("ridge", "ridge_lag", "ridge_lag_da")}
    runs = (("timesfm_cov", cov_C, True, cov_mode, False), ("timesfm", nocov_C, False, None, False),
            ("timesfm_cov_1h", cov_C, True, cov_mode, True), ("timesfm_1h", nocov_C, False, None, True))
    for key, C, use_cov, mode, hourly in runs:
        t0 = time.time()
        preds[key] = forecast_rows(runner, raw, names, eval_rows, C, use_cov, mode, hourly)
        rep["timing_s"][key] = time.time() - t0
        print(key, round(rep["timing_s"][key], 1), "s", summarise(ys, preds[key])["pooled"], flush=True)

    rep["metrics_julaug"] = {k: summarise(ys, v) for k, v in preds.items()}
    rep["timing_s"]["total"] = time.time() - t_all
    rep["labels"] = {"ridge": "(a)", "ridge_lag": "(b)", "ridge_lag_da": "(b) day-ahead variant",
                     "timesfm_cov": "(c)", "timesfm": "(d)", "timesfm_cov_1h": "(c) hourly 1-step, suppl.",
                     "timesfm_1h": "(d) hourly 1-step, suppl."}
    json.dump(rep, open(os.path.join(args.out_dir, f"timesfm_{args.setting}_metrics.json"), "w"), indent=1)
    rep["hourly_predictions_julaug"] = {"rows": [int(r) for r in eval_rows], "ideal_load": {b: ys[b].tolist() for b in names},
                                        **{k: {b: np.round(v[b], 6).tolist() for b in names} for k, v in preds.items()}}
    json.dump(rep, open(os.path.join(args.out_dir, f"timesfm_{args.setting}.json"), "w"))
    tab = {k: {"pooled_r2": v["pooled"]["r2"], "pooled_rmse": v["pooled"]["rmse"], "mean_r2": v["mean_building"]["r2"],
               "worst": v["worst_building"]} for k, v in rep["metrics_julaug"].items()}
    print(json.dumps(tab, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["data", "tsfm"])
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    args.out_dir = os.path.expanduser(args.out_dir)
    (stage_data if args.stage == "data" else stage_tsfm)(args)


if __name__ == "__main__":
    main()
