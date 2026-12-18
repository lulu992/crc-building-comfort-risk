"""Cooling-load estimation for the demand-following anchor: ridge vs ridge + load lags vs Chronos-2 (zero-shot / fine-tuned).

Target: the ideal (uncontrolled) cooling load of each building, i.e. the `cooling_demand` column of the CityLearn v2.5.0
building CSV. In an environment this column is kept unchanged as energy_simulation.cooling_demand_without_control,
while energy_simulation.cooling_demand is overwritten by the delivered cooling once actions are applied. The `extract`
step reads the column directly from the CSV and asserts that it equals (i) cooling_demand_without_control of freshly
reset train/eval environments and (ii) the value rev1_tools.ideal_demand returns to the anchor at each step of a short
anchor rollout (the quantity the anchor actually uses).

Methods (all estimates of the load of hour t; evaluation July-August only, never used for fitting or selection):
  a       existing ridge (rev1_tools.DemandEstimator), exogenous features only, fitted on June. Reproduced and checked
          against prep_<S>.json.
  b       ridge + lagged load: features of (a) plus y[t-24] and mean(y[t-24..t-1]); needs the metered load up to t-1.
  b_da    ridge + day-ahead lagged load: y[t-24] and the mean load of the previous calendar day (information available
          at 00:00, i.e. the same information set as the daily Chronos runs c/d/e).
  c       Chronos-2 zero-shot, daily rolling: at each 00:00 forecast the next 24 h from the previous L days of load, with
          outdoor temperature, humidity, direct/diffuse solar, occupancy, cooling set-point and hour of day (sin/cos)
          as past and known-future covariates. Future weather = actual weather (perfect-forecast assumption).
  d       as c without covariates.
  c_h1    as c, but rolling every hour with a 1-step horizon (context up to t-1): same information set as b.
  d_h1    as c_h1 without covariates.
  e       Chronos-2 fine-tuned on June only (all buildings of the setting jointly), then used as c.
Point forecast = median (0.5 quantile), clipped at 0 like the ridge.

Selection (June only): context length L in {7, 14, 21} days for c and d separately (and the fine-tuning step count for
e) is chosen by pooled RMSE on daily forecasts for the last 7 days of June (origins at June 24..30, 00:00); the
fine-tuning for that selection uses June data before June 24 only. Jul-Aug is then evaluated once.

Realism: a uses only weather, calendar, occupancy and set-point. b, b_da, c, d, c_h1, d_h1 and e additionally assume
that the past hourly cooling load of every building is metered and available online (Jul-Aug contexts contain earlier
Jul-Aug load observations; these are past observations at the forecast origin, not fitting data).

Steps:
  python experiments/rev1_tsfm_chronos.py extract --setting M --out_dir ~/hcsg/rev1/tsfm      (env ~/hcsg/envs/cl)
  python experiments/rev1_tsfm_chronos.py chronos --setting M --out_dir ~/hcsg/rev1/tsfm      (env tsfm_chronos, GPU)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COV_NAMES = ("To", "rh", "sd", "sf", "occ", "sp", "hour_sin", "hour_cos")
CTX_DAYS = (7, 14, 21)
VAL_DAYS = 7
FT_STEPS = (50, 200, 500)
QUANTILES = [0.1, 0.5, 0.9]


# ----------------------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------------------
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or not np.all(np.isfinite(p)):
        raise ValueError(f"bad prediction: shapes {y.shape} {p.shape}, finite={np.isfinite(p).all()}")
    e = p - y
    ss = float(((y - y.mean()) ** 2).sum())
    return {"n": int(y.size), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "r2": float(1 - (e ** 2).sum() / ss) if ss > 0 else None,
            "nmae": float(np.abs(e).sum() / max(np.abs(y).sum(), 1e-9)),
            "bias": float((p.sum() - y.sum()) / max(y.sum(), 1e-9))}


def metric_block(names, Y, P):
    """Per-building metrics, pooled metrics (all building-hours concatenated; its R^2 includes between-building
    variance) and the mean / min of the per-building R^2 (the summary used in prep_<S>.json)."""
    per = {n: metrics(Y[i], P[i]) for i, n in enumerate(names)}
    r2 = [v["r2"] for v in per.values()]
    return {"pooled": metrics(Y.ravel(), P.ravel()), "per_building": per,
            "r2_building_mean": float(np.mean(r2)), "r2_building_min": float(np.min(r2)),
            "r2_building_min_name": names[int(np.argmin(r2))],
            "rmse_building_mean": float(np.mean([v["rmse"] for v in per.values()]))}


# ----------------------------------------------------------------------------------------------------------------------
# extract (CityLearn env `cl`): dataset series, checks, ridge a / b / b_da
# ----------------------------------------------------------------------------------------------------------------------
def ridge_fit_predict(X_tr, y_tr, X_ev, ridge=1e-2):
    """Exactly the math of rev1_tools.DemandEstimator.fit/predict (standardise, ridge with unpenalised intercept)."""
    n = X_tr.shape[0]
    mu, sd = X_tr.mean(0), X_tr.std(0)
    sd[sd < 1e-9] = 1.0
    mu[0], sd[0] = 0.0, 1.0
    Z = (X_tr - mu) / sd
    A = Z.T @ Z + ridge * n * np.eye(Z.shape[1])
    A[0, 0] -= ridge * n
    w = np.linalg.solve(A, Z.T @ y_tr)
    return np.clip(((X_ev - mu) / sd) @ w, 0.0, None)


def extract(args):
    import pandas as pd
    sys.path.insert(0, HERE)
    import rev1_common as rc
    import rev1_tools as rt

    S = rc.Setting(args.setting)
    t_start = time.time()
    if args.setting == "M":
        ds_dir = os.path.join(rc.re_.CACHE, S.train_period[0])
        base, end = 0, S.eval_period[2]                           # whole dataset = hours [0, 2208)
        tr0, tr1 = S.train_period[1], S.train_period[2]
        ev0, ev1 = S.eval_period[1], S.eval_period[2]
    else:
        ds_dir = os.path.join(rc.rtx.CACHE, rc.rtx.TX)
        tr0, tr1 = S.train_period
        ev0, ev1 = S.eval_period
        base, end = tr0, ev1                                      # June + Jul-Aug, nothing before June is used
    schema = json.load(open(os.path.join(ds_dir, "schema.json")))

    env_tr = S.train_env(args.seed); env_tr.reset()
    env_ev = S.eval_env(args.seed); env_ev.reset()
    h0 = S.lead_in(env_ev)
    names = [b.name for b in env_ev.buildings]
    if [b.name for b in env_tr.buildings] != names:
        raise ValueError("building order differs between train and eval env")
    n_tr, n_ev = env_tr.time_steps, env_ev.time_steps
    ev_env0 = ev0 - h0                                            # absolute hour of eval-env step 0
    if n_tr != tr1 - tr0 or n_ev - h0 != ev1 - ev0:
        raise ValueError(f"env lengths {n_tr}, {n_ev} (lead-in {h0}) do not match periods {S.train_period} {S.eval_period}")

    # ---- dataset series, read from the CSVs ----
    weather = pd.read_csv(os.path.join(ds_dir, schema["buildings"][names[0]]["weather"]))
    H = end - base
    Y = np.zeros((len(names), H)); C = np.zeros((len(names), len(COV_NAMES), H)); HOUR = None
    for i, n in enumerate(names):
        bs = schema["buildings"][n]
        if bs["weather"] != schema["buildings"][names[0]]["weather"]:
            raise ValueError("buildings use different weather files")
        df = pd.read_csv(os.path.join(ds_dir, bs["energy_simulation"]))
        if len(df) < end or len(weather) < end:
            raise ValueError(f"{n}: dataset shorter than hour {end}")
        sl = slice(base, end)
        Y[i] = df["cooling_demand"].to_numpy(float)[sl]
        hour = df["hour"].to_numpy(int)[sl] % 24
        HOUR = hour if HOUR is None else HOUR
        if not np.array_equal(HOUR, hour):
            raise ValueError("hour columns differ between buildings")
        ang = 2 * np.pi * hour / 24.0
        C[i] = np.stack([weather["outdoor_dry_bulb_temperature"].to_numpy(float)[sl],
                         weather["outdoor_relative_humidity"].to_numpy(float)[sl],
                         weather["direct_solar_irradiance"].to_numpy(float)[sl],
                         weather["diffuse_solar_irradiance"].to_numpy(float)[sl],
                         df["occupant_count"].to_numpy(float)[sl],
                         df["indoor_dry_bulb_temperature_cooling_set_point"].to_numpy(float)[sl],
                         np.sin(ang), np.cos(ang)])
    if HOUR[0] != 1 % 24 or (base % 24) != 0:
        raise ValueError(f"series does not start at 00:00 (hour column {HOUR[0]}, base {base})")

    # ---- checks: CSV == env arrays (target and covariates) ----
    checks = {}
    for env, a0, nn, tag in ((env_tr, tr0, n_tr, "train_env"), (env_ev, ev_env0, n_ev, "eval_env")):
        dmax = {}
        for i, b in enumerate(env.buildings):
            k0 = a0 - base
            if k0 < 0:          # T eval env lead-in starts inside the June window, M never
                raise ValueError("env starts before base")
            pairs = {"cooling_demand_without_control": (rt._series(b, "cooling_demand_without_control")[:nn], Y[i, k0:k0 + nn]),
                     "To": (rt._series(b, "outdoor_dry_bulb_temperature")[:nn], C[i, 0, k0:k0 + nn]),
                     "rh": (rt._series(b, "outdoor_relative_humidity")[:nn], C[i, 1, k0:k0 + nn]),
                     "sd": (rt._series(b, "direct_solar_irradiance")[:nn], C[i, 2, k0:k0 + nn]),
                     "sf": (rt._series(b, "diffuse_solar_irradiance")[:nn], C[i, 3, k0:k0 + nn]),
                     "occ": (rt._series(b, "occupant_count")[:nn], C[i, 4, k0:k0 + nn]),
                     "sp": (rt._series(b, "indoor_dry_bulb_temperature_cooling_set_point")[:nn], C[i, 5, k0:k0 + nn])}
            for key, (u, v) in pairs.items():
                if len(u) != len(v):
                    raise ValueError(f"{tag} {b.name} {key}: env {len(u)} vs csv {len(v)} rows")
                dmax[key] = max(dmax.get(key, 0.0), float(np.max(np.abs(u - v))))
        checks[f"csv_vs_{tag}_maxabs"] = dmax
        if dmax["cooling_demand_without_control"] > 1e-5:
            raise ValueError(f"{tag}: CSV cooling_demand != env cooling_demand_without_control ({dmax})")

    # ---- check: what the anchor reads (rt.ideal_demand) during a 48-step anchor rollout of the eval env ----
    env_chk = S.eval_env(args.seed)
    obs, _ = env_chk.reset()
    pol = S.anchor(env_chk, 1.0)
    dev, n_chk = 0.0, 48
    for k in range(n_chk):
        t = int(env_chk.time_step)
        for i in range(len(names)):
            dev = max(dev, abs(rt.ideal_demand(env_chk, i) - Y[i, ev_env0 - base + t]))
        obs, _, term, trunc, _ = env_chk.step(pol(obs))
        if term or trunc:
            break
    checks["anchor_ideal_demand_vs_csv_maxabs_first48"] = dev
    if dev > 1e-5:
        raise ValueError(f"rt.ideal_demand differs from the CSV cooling_demand by {dev}")

    # ---- (a) ridge, reproduced exactly as in rev1_prep.py, and checked against prep_<S>.json ----
    est = rt.DemandEstimator().fit(env_tr)
    pa_full = est.predict_env(env_ev)
    P_a = np.stack([pa_full[n][h0:] for n in names])
    prep = json.load(open(os.path.expanduser(args.prep_json.format(S=args.setting))))["demand_estimator"]["eval"]
    rep_a = est.report_env(env_ev, h0=h0)
    dr2 = max(abs(rep_a[n]["r2"] - prep[n]["r2"]) for n in names)
    checks["ridge_a_r2_vs_prep_maxabs"] = dr2
    if dr2 > 1e-6:
        raise ValueError(f"ridge (a) does not reproduce prep_{args.setting}.json (max |dR2| = {dr2})")

    # ---- (b) / (b_da): same features + load lags; rows without a full 24 h history dropped from the fit ----
    def lag_cols(i, a0, nn, day_ahead):
        out = np.zeros((nn, 2))
        for k in range(nn):
            t = a0 - base + k
            if t - 24 < 0:
                out[k] = np.nan
                continue
            o = t - (t % 24)                       # 00:00 of the day of hour t (series starts at 00:00)
            out[k, 0] = Y[i, t - 24]
            out[k, 1] = Y[i, o - 24:o].mean() if day_ahead else Y[i, t - 24:t].mean()
            if day_ahead and o - 24 < 0:
                out[k] = np.nan
        return out

    P_b, P_bda, P_a_chk = (np.zeros_like(P_a) for _ in range(3))
    for i, (bt, be) in enumerate(zip(env_tr.buildings, env_ev.buildings)):
        Xtr = rt.demand_features(bt, n_tr); ytr = rt._series(bt, "cooling_demand_without_control")[:n_tr]
        Xev = rt.demand_features(be, n_ev)[h0:]
        P_a_chk[i] = ridge_fit_predict(Xtr, ytr, Xev)
        for day_ahead, P in ((False, P_b), (True, P_bda)):
            Ltr, Lev = lag_cols(i, tr0, n_tr, day_ahead), lag_cols(i, ev0, ev1 - ev0, day_ahead)
            ok = np.isfinite(Ltr).all(1)
            if not np.isfinite(Lev).all():
                raise ValueError("missing lag in evaluation rows")
            P[i] = ridge_fit_predict(np.c_[Xtr, Ltr][ok], ytr[ok], np.c_[Xev, Lev])
    if np.max(np.abs(P_a_chk - P_a)) > 1e-8:
        raise ValueError("ridge_fit_predict does not reproduce DemandEstimator")
    checks["ridge_fit_rows_b"] = int(np.isfinite(lag_cols(0, tr0, n_tr, False)).all(1).sum())
    checks["ridge_fit_rows_b_da"] = int(np.isfinite(lag_cols(0, tr0, n_tr, True)).all(1).sum())

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"data_{args.setting}.npz")
    np.savez_compressed(out, names=np.array(names), base=base, end=end, train=np.array([tr0, tr1]),
                        eval=np.array([ev0, ev1]), Y=Y, C=C, cov_names=np.array(COV_NAMES),
                        P_a=P_a, P_b=P_b, P_bda=P_bda)
    meta = {"setting": args.setting, "dataset_dir": ds_dir, "base": base, "end": end, "train": [tr0, tr1],
            "eval": [ev0, ev1], "eval_lead_in": h0, "checks": checks,
            "target": "CSV column cooling_demand (= env cooling_demand_without_control = rt.ideal_demand read by the anchor)",
            "wall_seconds": time.time() - t_start}
    json.dump(meta, open(os.path.join(args.out_dir, f"data_{args.setting}.json"), "w"), indent=1)
    Yev = Y[:, ev0 - base:ev1 - base]
    for k, P in (("a", P_a), ("b", P_b), ("b_da", P_bda)):
        m = metric_block(names, Yev, P)
        print(f"[{args.setting}] {k}: pooled R2 {m['pooled']['r2']:.4f} RMSE {m['pooled']['rmse']:.4f} | "
              f"bldg R2 mean {m['r2_building_mean']:.4f} min {m['r2_building_min']:.4f}", flush=True)
    print(json.dumps(meta, indent=1), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# chronos (env tsfm_chronos): Chronos-2 zero-shot / fine-tuned, selection on the last June week, one Jul-Aug evaluation
# ----------------------------------------------------------------------------------------------------------------------
def _inputs(Y, C, bidx, origins, L, h, use_cov):
    out = []
    for i in bidx:
        for o in origins:
            if o - L < 0 or o + h > Y.shape[1]:
                raise IndexError(f"origin {o} with context {L} / horizon {h} outside the series")
            d = {"target": Y[i, o - L:o].astype(np.float32)}
            if use_cov:
                d["past_covariates"] = {n: C[i, j, o - L:o].astype(np.float32) for j, n in enumerate(COV_NAMES)}
                d["future_covariates"] = {n: C[i, j, o:o + h].astype(np.float32) for j, n in enumerate(COV_NAMES)}
            out.append(d)
    return out


def forecast(pipe, Y, C, bidx, origins, L, h, use_cov, batch_size):
    """Median forecasts, clipped at 0, as an array (len(bidx), len(origins) * h) in time order."""
    if pipe.model.training:
        raise RuntimeError("model in train mode (dropout active) at inference")
    inp = _inputs(Y, C, bidx, origins, L, h, use_cov)
    q, _ = pipe.predict_quantiles(inp, prediction_length=h, quantile_levels=QUANTILES, batch_size=batch_size)
    med = np.stack([x[0, :, QUANTILES.index(0.5)].float().cpu().numpy() for x in q])       # (n_inputs, h)
    if med.shape != (len(bidx) * len(origins), h):
        raise ValueError(f"unexpected forecast shape {med.shape}")
    return np.clip(med.reshape(len(bidx), len(origins) * h), 0.0, None)


def chronos(args):
    import torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_list_of_dicts

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    D = np.load(os.path.join(os.path.expanduser(args.data_npz.format(S=args.setting))))
    names = [str(x) for x in D["names"]]
    base = int(D["base"]); tr0, tr1 = (int(x) for x in D["train"]); ev0, ev1 = (int(x) for x in D["eval"])
    Y, C = D["Y"], D["C"]
    if tuple(str(x) for x in D["cov_names"]) != COV_NAMES:
        raise ValueError("covariate names differ")
    bidx = list(range(len(names)))
    val_days, ft_steps = VAL_DAYS, FT_STEPS
    if args.smoke:
        bidx, val_days, ft_steps = [0, 1], 2, (5,)
    val0 = tr1 - base - 24 * val_days                       # first validation origin (index into the series)
    val_orig = list(range(val0, tr1 - base, 24))
    ev_orig = list(range(ev0 - base, ev1 - base, 24))
    ev_hours = list(range(ev0 - base, ev1 - base))
    if args.smoke:
        ev_orig, ev_hours = ev_orig[:3], ev_hours[:72]
    Yval = Y[bidx][:, val0:tr1 - base]
    Yev = Y[bidx][:, ev0 - base:ev0 - base + 24 * len(ev_orig)]
    bs = 2048

    t0 = time.time()
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map=args.device)
    pipe.model.eval()
    rep = {"setting": args.setting, "data_npz": args.data_npz.format(S=args.setting), "model": args.model, "device": args.device, "smoke": bool(args.smoke),
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "covariates": list(COV_NAMES), "quantiles": QUANTILES, "point_forecast": "median, clipped at 0",
           "assumptions": {
               "future_covariates": "actual hourly weather (temperature, humidity, direct/diffuse solar) is used as a "
                                    "perfect 24-h forecast; occupancy and cooling set-point schedules are treated as known",
               "load_metering": "methods b, b_da, c, d, c_h1, d_h1, e assume the past hourly cooling load of each building "
                                "is metered and available online; ridge a uses no load history",
               "fit_data": "ridge and fine-tuning use June only; Chronos settings are chosen on the last June week; "
                           "Jul-Aug load enters only as past context at each forecast origin"},
           "selection": {"val_origins_abs": [base + o for o in val_orig], "ctx_days_grid": list(CTX_DAYS)},
           "load_seconds": time.time() - t0, "timing_seconds": {}}
    print(f"[{args.setting}] model loaded in {rep['load_seconds']:.1f}s on {rep['gpu']}", flush=True)

    # ---- context length per variant, on the last June week ----
    chosen = {}
    for var, use_cov in (("c", True), ("d", False)):
        res = {}
        for Ld in CTX_DAYS:
            P = forecast(pipe, Y, C, bidx, val_orig, 24 * Ld, 24, use_cov, bs)
            res[str(Ld)] = metric_block([names[i] for i in bidx], Yval, P)["pooled"]
            print(f"[{args.setting}] val {var} L={Ld}d RMSE {res[str(Ld)]['rmse']:.4f} R2 {res[str(Ld)]['r2']:.4f}", flush=True)
        chosen[var] = int(min(CTX_DAYS, key=lambda Ld: res[str(Ld)]["rmse"]))
        rep["selection"][f"{var}_val_pooled"] = res
    rep["selection"]["ctx_days_chosen"] = chosen

    preds, timing = {}, rep["timing_seconds"]
    for var, use_cov in (("c", True), ("d", False)):
        t = time.time()
        preds[var] = forecast(pipe, Y, C, bidx, ev_orig, 24 * chosen[var], 24, use_cov, bs)
        timing[var] = time.time() - t
        t = time.time()
        preds[var + "_h1"] = forecast(pipe, Y, C, bidx, ev_hours, 24 * chosen[var], 1, use_cov, bs)
        timing[var + "_h1"] = time.time() - t
        print(f"[{args.setting}] {var}: {timing[var]:.1f}s daily, {timing[var + '_h1']:.1f}s hourly", flush=True)

    # ---- (e) fine-tuning on June: config chosen on the last June week with June-before-validation training data ----
    L_c = 24 * chosen["c"]
    tmp = os.environ.get("TMPDIR", "/tmp")

    def ft_data(i0, i1):
        rows = [{"target": Y[i, i0:i1].astype(np.float32),
                 "past_covariates": {n: C[i, j, i0:i1].astype(np.float32) for j, n in enumerate(COV_NAMES)}}
                for i in bidx]
        return from_list_of_dicts(rows, prediction_length=24, known_covariates_names=list(COV_NAMES))

    def finetune(i1, lr, steps):
        torch.manual_seed(args.seed)
        ft = pipe.fit(ft_data(tr0 - base, i1), prediction_length=24, context_length=L_c, learning_rate=lr,
                        num_steps=steps, batch_size=64, min_past=24 * 3,
                        output_dir=os.path.join(tmp, f"chronos2_ft_{args.setting}_{int(time.time())}"),
                        remove_printer_callback=True, seed=args.seed, logging_steps=max(steps // 5, 1))
        ft.model.eval()          # Chronos2Pipeline.fit returns the model in train mode (dropout 0.1 active)
        return ft

    ft_res, t = {"zero_shot": rep["selection"]["c_val_pooled"][str(chosen["c"])]}, time.time()
    for lr in (1e-6, 1e-5):
        for steps in ft_steps:
            ft = finetune(val0, lr, steps)
            P = forecast(ft, Y, C, bidx, val_orig, L_c, 24, True, bs)
            ft_res[f"lr{lr:g}_steps{steps}"] = metric_block([names[i] for i in bidx], Yval, P)["pooled"]
            print(f"[{args.setting}] val e lr={lr:g} steps={steps} RMSE {ft_res[f'lr{lr:g}_steps{steps}']['rmse']:.4f}", flush=True)
            del ft; torch.cuda.empty_cache()
    best = min((k for k in ft_res if k != "zero_shot"), key=lambda k: ft_res[k]["rmse"])
    lr_b, st_b = float(best.split("_")[0][2:]), int(best.split("steps")[1])
    rep["selection"]["e_val_pooled"] = ft_res
    rep["selection"]["e_chosen"] = {"lr": lr_b, "steps": st_b, "context_days": chosen["c"],
                                    "zero_shot_better_on_val": bool(ft_res["zero_shot"]["rmse"] < ft_res[best]["rmse"])}
    timing["e_selection"] = time.time() - t
    t = time.time()
    ft = finetune(tr1 - base, lr_b, st_b)                     # final fine-tune on all of June
    timing["e_final_finetune"] = time.time() - t
    t = time.time()
    preds["e"] = forecast(ft, Y, C, bidx, ev_orig, L_c, 24, True, bs)
    timing["e"] = time.time() - t

    # ---- ridge from the extract step, metrics, outputs ----
    for k, key in (("a", "P_a"), ("b", "P_b"), ("b_da", "P_bda")):
        preds[k] = D[key][bidx][:, :Yev.shape[1]]
    order = ["a", "b", "b_da", "c", "d", "c_h1", "d_h1", "e"]
    rep["methods"] = {
        "a": "ridge on exogenous features (rev1_tools.DemandEstimator), June fit",
        "b": "ridge + load lags y[t-24], mean y[t-24..t-1] (hourly-updated, metered load up to t-1)",
        "b_da": "ridge + day-ahead load lags y[t-24], mean load of the previous day (information at 00:00)",
        "c": "Chronos-2 zero-shot, daily 00:00 rolling, 24-h horizon, covariates past + known future",
        "d": "Chronos-2 zero-shot, daily 00:00 rolling, 24-h horizon, no covariates",
        "c_h1": "Chronos-2 zero-shot, hourly rolling, 1-h horizon, covariates (information set of b)",
        "d_h1": "Chronos-2 zero-shot, hourly rolling, 1-h horizon, no covariates",
        "e": "Chronos-2 fine-tuned on June (config chosen on last June week), then as c"}
    sel_names = [names[i] for i in bidx]
    rep["metrics"] = {k: metric_block(sel_names, Yev, preds[k]) for k in order}
    rep["eval_hours_abs"] = [ev0, ev0 + Yev.shape[1]]
    rep["wall_seconds"] = time.time() - t0
    for k in order:
        m = rep["metrics"][k]
        print(f"[{args.setting}] {k:5s} pooled R2 {m['pooled']['r2']:.4f} RMSE {m['pooled']['rmse']:.4f} "
              f"MAE {m['pooled']['mae']:.4f} | bldg R2 mean {m['r2_building_mean']:.4f} min {m['r2_building_min']:.4f}", flush=True)
    tag = (args.tag or "") + ("_smoke" if args.smoke else "")
    json.dump(rep, open(os.path.join(args.out_dir, f"chronos_{args.setting}{tag}_metrics.json"), "w"), indent=1)
    rep["predictions"] = {"note": "hourly Jul-Aug estimates (kWh) per building, hour 0 = eval_hours_abs[0]",
                          "ideal_load": {n: np.round(Yev[j], 6).tolist() for j, n in enumerate(sel_names)},
                          **{k: {n: np.round(preds[k][j], 6).tolist() for j, n in enumerate(sel_names)} for k in order}}
    json.dump(rep, open(os.path.join(args.out_dir, f"chronos_{args.setting}{tag}.json"), "w"))
    print(json.dumps({"selection": rep["selection"]["ctx_days_chosen"], "e": rep["selection"]["e_chosen"],
                      "timing": timing}, indent=1), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "chronos"])
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prep_json", default="~/hcsg/rev1/prep/prep_{S}.json")
    ap.add_argument("--data_npz", default="~/hcsg/rev1/tsfm/chronos_data_{S}.npz",
                    help="output of the extract step (extract writes <out_dir>/data_<S>.npz)")
    ap.add_argument("--model", default="amazon/chronos-2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="", help="suffix of the output names (e.g. _cpu)")
    ap.add_argument("--smoke", action="store_true", help="pipeline check only: 2 buildings, few origins")
    args = ap.parse_args()
    args.out_dir = os.path.expanduser(args.out_dir)
    {"extract": extract, "chronos": chronos}[args.step](args)


if __name__ == "__main__":
    main()
