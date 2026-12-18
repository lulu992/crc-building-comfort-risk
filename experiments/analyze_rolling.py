"""Offline analysis of results_rolling/rolling_*.json (v2 protocol: train / calibrate / deploy disjoint).

All CRC selections use only the calibration window; the deployment window is used only to score.

Comfort.  Unit = one building-day; loss = fraction of its occupied hours outside the comfort band.
CRC is applied to the monotone upper envelope of the unit loss curves and is allowed to ABSTAIN (issue no
certificate) when no lambda meets the bound. Counting an abstention as zero loss, conformal risk control
bounds E[L(lambda_hat) 1{certificate}] <= alpha (see the manuscript, Theorem 1).

Two evaluations:
  fixed    M: calibrate on July, deploy on August.  X: calibrate on July-August of record R2, deploy on
           phase_1 (June of record R1).
  rolling  calibrate on W consecutive days, deploy on the next H days, slide by one day (M and X/E).

Savings.  Daily unit s = 1 - cost / cost_ref per building-day (cost_ref = CityLearn's no-control reference,
the denominator of its cost KPI), and s_rbc = 1 - cost / cost_BasicRBC.

Run: python experiments/analyze_rolling.py [results_rolling]
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

ALPHAS = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30)
SAV_ALPHAS = (0.05, 0.10, 0.20)
ALPHA_DEPLOY = 0.20
WINDOWS = (7, 14, 28)
HORIZON = 7
BASELINES = {"Grid-only SAC": "lam0", "Comfort-weighted SAC": "comfort_weighted_sac",
             "Shielded SAC": "shielded_sac", "Demand-follow anchor": None, "BasicRBC": "basic_rbc"}


LAGR_THRESHOLDS = ("0.1", "0.2")


def load(d):
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, "rolling_*.json"))):
        r = json.load(open(f))
        runs.setdefault(r["setting"], []).append(r)
    # primal-dual Lagrangian SAC runs (settings M and T) are stored separately; merge them by setting and seed
    for f in sorted(glob.glob(os.path.join(d, "lagrangian_[MT]_seed*.json"))):
        lg = json.load(open(f))
        for r in runs.get(lg["setting"], []):
            if r["seed"] == lg["seed"]:
                r["runs"]["E"].update(lg["runs"]["E"])
                if "T" in lg["runs"]:
                    r["runs"].setdefault("T", {}).update(lg["runs"]["T"])
                r["dual_history"] = lg["dual_history"]
    return runs


def n_lam(r):
    return len(r["lambda_grid"])


def key_anchor(r):
    return f"lam{n_lam(r) - 1}"


def arr(r, period, key, field):
    """(n_buildings, n_days) array of a daily field, buildings in sorted order."""
    d = r["runs"][period][key]["daily"] if key != "reference" else r["reference"][period]
    return np.asarray([d[b][field] for b in sorted(d)], float)


def losses(r, period, key, d0, d1):
    occ = arr(r, period, key, "occ")[:, d0:d1]
    vio = arr(r, period, key, "viol_occ")[:, d0:d1]
    return np.where(occ > 0, vio / np.maximum(occ, 1), 0.0)          # (B, days)


def loss_cube(r, period, d0, d1):
    """(B, days, n_lambda)"""
    return np.stack([losses(r, period, f"lam{k}", d0, d1) for k in range(n_lam(r))], axis=-1)


def envelope(L):
    return np.maximum.accumulate(L[..., ::-1], axis=-1)[..., ::-1]


def crc(L2, alpha):
    """L2: (n_units, n_lambda) envelope losses. Returns grid index or None (abstain)."""
    n = L2.shape[0]
    bound = n / (n + 1) * L2.mean(0) + 1 / (n + 1)
    ok = np.nonzero(bound <= alpha + 1e-12)[0]
    return int(ok[0]) if len(ok) else None


def cost_ratio(r, period, key, d0, d1):
    c = arr(r, period, key, "cost")[:, d0:d1].sum(); c0 = arr(r, period, key, "cost_ref")[:, d0:d1].sum()
    return float(c / c0)


def n_days(r, period):
    return arr(r, period, "lam0", "occ").shape[1]


def select(r, period, a0, a1, alpha, per_building=False):
    E = envelope(loss_cube(r, period, a0, a1))                     # (B, days, L)
    if per_building:
        return [crc(E[b], alpha) for b in range(E.shape[0])]
    return crc(E.reshape(-1, E.shape[-1]), alpha)


def deploy_stats(r, cal_period, a0, a1, dep_period, b0, b1, alpha):
    k = select(r, cal_period, a0, a1, alpha)
    kk = k if k is not None else n_lam(r) - 1
    LB = losses(r, dep_period, f"lam{kk}", b0, b1)
    kb = select(r, cal_period, a0, a1, alpha, per_building=True)
    perb = []
    for b, kb_ in enumerate(kb):
        kbb = kb_ if kb_ is not None else n_lam(r) - 1
        perb.append({"k": kbb, "certified": kb_ is not None,
                     "risk": float(losses(r, dep_period, f"lam{kbb}", b0, b1)[b].mean())})
    return {"k": kk, "certified": k is not None, "lambda": r["lambda_grid"][kk],
            "risk": float(LB.mean()), "bldg_risk": LB.mean(1).tolist(),
            "cost": cost_ratio(r, dep_period, f"lam{kk}", b0, b1), "perb": perb,
            "cal_env_risk": float(envelope(loss_cube(r, cal_period, a0, a1)).reshape(-1, n_lam(r))[:, kk].mean()),
            "cal_risk": float(losses(r, cal_period, f"lam{kk}", a0, a1).mean())}


def fixed_split(r):
    if r["setting"] in ("M", "T"):  # T (Texas) uses M's split: calibrate July, deploy August
        return ("E", 0, 31, "E", 31, n_days(r, "E"))
    return ("E", 0, n_days(r, "E"), "R1", 0, n_days(r, "R1"))


def savings_units(r, period, key, d0, d1):
    c = arr(r, period, key, "cost")[:, d0:d1]; c0 = arr(r, period, key, "cost_ref")[:, d0:d1]
    cr = arr(r, period, "basic_rbc", "cost")[:, d0:d1]
    return (1 - c / np.maximum(c0, 1e-9)).ravel(), (1 - c / np.maximum(cr, 1e-9)).ravel(), \
        (1 - c.sum(1) / c0.sum(1)), (1 - c.sum(1) / cr.sum(1))


def conformal_floor(cal, alpha):
    k = math.floor(alpha * (len(cal) + 1))
    return float(np.sort(cal)[k - 1]) if k >= 1 else -math.inf


def gaussian_floor(cal, alpha):
    from statistics import NormalDist
    return float(np.mean(cal) - NormalDist().inv_cdf(1 - alpha) * np.std(cal))


def analyse_setting(rs):
    out = {"seeds": sorted(r["seed"] for r in rs), "git_commits": sorted({r["git_commit"] for r in rs})}
    cp, a0, a1, dp, b0, b1 = fixed_split(rs[0])
    out["fixed_split"] = {"cal": [cp, a0, a1], "dep": [dp, b0, b1]}

    # ---- fixed split: CRC rows ----
    fx = {}
    for alpha in ALPHAS:
        fx[str(alpha)] = [deploy_stats(r, cp, a0, a1, dp, b0, b1, alpha) for r in rs]
    out["fixed"] = fx

    # ---- fixed split: baselines, reference, anchor gains ----
    base = {}
    names = dict(BASELINES)
    if "lagrangian_sac_0.1" in rs[0]["runs"][cp]:
        for t in LAGR_THRESHOLDS:
            names[f"Lagrangian SAC, threshold {float(t):g}"] = f"lagrangian_sac_{t}"
    for name, key in names.items():
        rows = []
        for r in rs:
            kk = key or key_anchor(r)
            rows.append({"risk_cal": float(losses(r, cp, kk, a0, a1).mean()),
                         "risk_dep": float(losses(r, dp, kk, b0, b1).mean()),
                         "max_bldg_dep": float(losses(r, dp, kk, b0, b1).mean(1).max()),
                         "cost_dep": cost_ratio(r, dp, kk, b0, b1)})
        base[name] = rows
    out["baselines"] = base
    r0 = rs[0]
    out["reference_comfort"] = {"cal": float(losses(r0, cp, "reference", a0, a1).mean()),
                                "dep": float(losses(r0, dp, "reference", b0, b1).mean())}
    gains = {}
    for g in r0["anchor_gains"]:
        key = key_anchor(r0) if g == r0["anchor_gain"] else f"anchor_g{g}"
        Lc = losses(r0, cp, key, a0, a1); n = Lc.size
        gains[str(g)] = {"risk_cal": float(Lc.mean()), "risk_dep": float(losses(r0, dp, key, b0, b1).mean()),
                         "cost_dep": cost_ratio(r0, dp, key, b0, b1),
                         "floor": float(n / (n + 1) * Lc.mean() + 1 / (n + 1)),
                         "bldg_cal": Lc.mean(1).tolist()}
    out["anchor_gains"] = gains
    out["anchor_gain_chosen"] = float(r0["anchor_gain"])
    out["anchor_train_violation"] = r0.get("anchor_train_violation")
    E = loss_cube(r0, cp, a0, a1).reshape(-1, n_lam(r0))
    out["nonmonotone_share_cal"] = float(np.mean(np.any(np.diff(E, axis=1) > 1e-12, axis=1)))
    out["lambda_hat_by_seed"] = {str(a): sorted({x["lambda"] for x in fx[str(a)]}) for a in ALPHAS}

    # ---- fixed split: savings (deployed = pooled CRC at ALPHA_DEPLOY, per seed) ----
    sav = {"alpha_deploy": ALPHA_DEPLOY}
    A_nc, A_rb, B_nc, B_rb, bA_nc, bB_nc, bA_rb, bB_rb = [], [], [], [], [], [], [], []
    for r, row in zip(rs, fx[str(ALPHA_DEPLOY)]):
        key = f"lam{row['k']}"
        a_nc, a_rb, ba_nc, ba_rb = savings_units(r, cp, key, a0, a1)
        b_nc, b_rb, bb_nc, bb_rb = savings_units(r, dp, key, b0, b1)
        A_nc += a_nc.tolist(); A_rb += a_rb.tolist(); B_nc += b_nc.tolist(); B_rb += b_rb.tolist()
        bA_nc.append(ba_nc.tolist()); bB_nc.append(bb_nc.tolist()); bA_rb.append(ba_rb.tolist()); bB_rb.append(bb_rb.tolist())
    for ref, A, B, bA, bB in (("nocontrol", A_nc, B_nc, bA_nc, bB_nc), ("basic_rbc", A_rb, B_rb, bA_rb, bB_rb)):
        lv = {}
        for al in SAV_ALPHAS:
            f = conformal_floor(A, al); g = gaussian_floor(A, al)
            lv[str(al)] = {"floor": f, "cov": float(np.mean(np.asarray(B) >= f)),
                           "gauss_floor": g, "gauss_cov": float(np.mean(np.asarray(B) >= g)),
                           "mean_cov": float(np.mean(np.asarray(B) >= np.mean(A)))}
        per_seed_cov = []
        if ref == "nocontrol":
            for r, row in zip(rs, fx[str(ALPHA_DEPLOY)]):
                key = f"lam{row['k']}"
                a_, b_ = savings_units(r, cp, key, a0, a1)[0], savings_units(r, dp, key, b0, b1)[0]
                per_seed_cov.append(float(np.mean(b_ >= conformal_floor(a_.tolist(), 0.10))))
        sav[ref] = {"daily_cal_mean": float(np.mean(A)), "daily_dep_mean": float(np.mean(B)),
                    "n_cal": len(A), "n_dep": len(B), "per_seed_cov90": per_seed_cov,
                    "bldg_cal": np.mean(bA, 0).tolist(), "bldg_dep": np.mean(bB, 0).tolist(), "levels": lv}
    out["savings_fixed"] = sav

    # split-sample version (the selection of lambda and the floor use disjoint calibration days)
    split = {}
    odd = list(range(a0, a1, 2)); even = list(range(a0 + 1, a1, 2))
    S_even, S_dep, lam_sel = [], [], []
    for r in rs:
        E = envelope(loss_cube(r, cp, a0, a1))[:, [d - a0 for d in odd], :]
        k = crc(E.reshape(-1, E.shape[-1]), ALPHA_DEPLOY)
        kk = k if k is not None else n_lam(r) - 1
        lam_sel.append(r["lambda_grid"][kk])
        key = f"lam{kk}"
        c = arr(r, cp, key, "cost"); c0 = arr(r, cp, key, "cost_ref")
        S_even += (1 - c[:, even] / np.maximum(c0[:, even], 1e-9)).ravel().tolist()
        S_dep += savings_units(r, dp, key, b0, b1)[0].tolist()
    lv = {}
    for al in SAV_ALPHAS:
        f = conformal_floor(S_even, al); g = gaussian_floor(S_even, al)
        lv[str(al)] = {"floor": f, "cov": float(np.mean(np.asarray(S_dep) >= f)),
                       "gauss_cov": float(np.mean(np.asarray(S_dep) >= g)),
                       "mean_cov": float(np.mean(np.asarray(S_dep) >= np.mean(S_even)))}
    out["savings_split"] = {"n_floor_units": len(S_even), "lambda_selected": sorted(set(lam_sel)),
                            "cal_mean": float(np.mean(S_even)),
                            "dep_mean": float(np.mean(S_dep)), "levels": lv}

    # ---- rolling windows ----
    roll = {}
    period = "E"
    D = n_days(rs[0], period)
    for W in WINDOWS:
        starts = list(range(0, D - W - HORIZON + 1))
        per_alpha = {}
        for alpha in ALPHAS:
            rows = []
            for r in rs:
                for s in starts:
                    st = deploy_stats(r, period, s, s + W, period, s + W, s + W + HORIZON, alpha)
                    Lraw = loss_cube(r, period, s, s + W).reshape(-1, n_lam(r)); Lenv = envelope(Lraw)
                    pl = {}
                    for nm, LL in (("env", Lenv), ("raw", Lraw)):
                        ok = np.nonzero(LL.mean(0) <= alpha + 1e-12)[0]
                        kk_ = int(ok[0]) if len(ok) else n_lam(r) - 1
                        pl[nm] = (len(ok) > 0, float(losses(r, period, f"lam{kk_}", s + W, s + W + HORIZON).mean()))
                    La = losses(r, period, key_anchor(r), s, s + W); nU = La.size
                    wfloor = float(nU / (nU + 1) * La.mean() + 1 / (nU + 1))
                    rows.append({"seed": r["seed"], "start": s, "certified": st["certified"], "risk": st["risk"],
                                 "margin": float(alpha - wfloor),
                                 "plugin": pl,
                                 "lambda": st["lambda"], "max_bldg": max(st["bldg_risk"]),
                                 "perb_cert": [p["certified"] for p in st["perb"]],
                                 "perb_risk": [p["risk"] for p in st["perb"]], "cost": st["cost"]})
            cert = np.array([x["certified"] for x in rows]); risk = np.array([x["risk"] for x in rows])
            mx = np.array([x["max_bldg"] for x in rows])
            pc = np.array([c for x in rows for c in x["perb_cert"]]); pr = np.array([v for x in rows for v in x["perb_risk"]])
            per_alpha[str(alpha)] = {
                "n_windows": len(starts), "n_runs": len(rows),
                "cert_rate": float(cert.mean()),
                "risk_times_cert_mean": float((risk * cert).mean()),
                "risk_mean_certified": float(risk[cert].mean()) if cert.any() else None,
                "risk_mean_deployed": float(risk.mean()),
                "hit_rate_certified": float((risk[cert] <= alpha).mean()) if cert.any() else None,
                "max_bldg_exceed_rate_certified": float((mx[cert] > alpha).mean()) if cert.any() else None,
                "max_bldg_mean_certified": float(mx[cert].mean()) if cert.any() else None,
                "perb_cert_rate": float(pc.mean()),
                "perb_risk_times_cert_mean": float((pr * pc).mean()),
                "perb_hit_rate_certified": float((pr[pc] <= alpha).mean()) if pc.any() else None,
                "cost_mean_certified": float(np.mean([x["cost"] for x, c in zip(rows, cert) if c])) if cert.any() else None,
                "distinct_lambda": sorted({x["lambda"] for x in rows}),
                **{f"plugin_{nm}_{q}": v for nm in ("env", "raw") for q, v in (
                    ("sel_rate", float(np.mean([x["plugin"][nm][0] for x in rows]))),
                    ("hit_rate", (float(np.mean([x["plugin"][nm][1] <= alpha + 1e-12 for x in rows if x["plugin"][nm][0]]))
                                  if any(x["plugin"][nm][0] for x in rows) else None)),
                    ("cond_risk", (float(np.mean([x["plugin"][nm][1] for x in rows if x["plugin"][nm][0]]))
                                   if any(x["plugin"][nm][0] for x in rows) else None)))},
                "margins_hits": [[x["margin"], bool(x["risk"] <= alpha + 1e-12)] for x in rows if x["certified"]],
                "fail_deploy_start_days": sorted({x["start"] + W for x in rows if x["certified"] and x["risk"] > alpha + 1e-12}),
            }
        roll[str(W)] = per_alpha
    out["rolling"] = roll
    # Lagrangian SAC on the same deployment weeks: does it meet its own threshold?
    lag = {}
    if "lagrangian_sac_0.1" in rs[0]["runs"]["E"]:
        for W in WINDOWS:
            for t in LAGR_THRESHOLDS:
                risks = [float(losses(r, "E", f"lagrangian_sac_{t}", st + W, st + W + HORIZON).mean())
                         for r in rs for st in range(0, D - W - HORIZON + 1)]
                lag[f"{W}_{t}"] = {"risk_mean": float(np.mean(risks)),
                                   "hit_rate": float(np.mean(np.asarray(risks) <= float(t) + 1e-12))}
        for t in LAGR_THRESHOLDS:
            lag[f"train_final_rate_{t}"] = float(np.mean([np.mean(r["dual_history"][str(float(t))][-1]["violation_rate"])
                                                         for r in rs]))
            lag[f"train_final_mu_{t}"] = float(np.mean([np.mean(r["dual_history"][str(float(t))][-1]["mu"]) for r in rs]))
            if "T" in rs[0]["runs"]:
                key = f"lagrangian_sac_{t}"
                lag[f"train_det_risk_{t}"] = float(np.mean([losses(r, "T", key, 0, None).mean() for r in rs]))
    out["lagrangian"] = lag

    # ---- facts quoted in the text ----
    facts = {}
    for al in ALPHAS:
        rows = fx[str(al)]
        cr = [r["risk"] for r in rows if r["certified"]]
        facts[f"fixed_{al}"] = {"n_cert": len(cr), "n_exceed": int(sum(x > al + 1e-12 for x in cr)),
                                "seed_min": min(cr) if cr else None, "seed_max": max(cr) if cr else None}
        nb = len(rows[0]["bldg_risk"])
        facts[f"perb_{al}"] = [{"bldg": b + 1,
                                "pooled": float(np.mean([r["bldg_risk"][b] for r in rows])),
                                "perb": float(np.mean([r["perb"][b]["risk"] for r in rows])),
                                "perb_cert_seeds": int(sum(r["perb"][b]["certified"] for r in rows)),
                                "perb_exceed_seeds": int(sum(r["perb"][b]["certified"] and r["perb"][b]["risk"] > al + 1e-12
                                                             for r in rows))} for b in range(nb)]
    fl = [v["floor"] for v in gains.values()]
    facts["floor_ratio"] = float(max(fl) / min(fl))
    facts["n_configs"] = int(sum(len(pa) for pa in roll.values()))
    facts["n_configs_bounded"] = int(sum(v["risk_times_cert_mean"] <= float(al) + 1e-12
                                         for pa in roll.values() for al, v in pa.items()))
    facts["n_configs_never_certified"] = int(sum(v["cert_rate"] == 0 for pa in roll.values() for v in pa.values()))
    out["facts"] = facts
    return out


def ablation_compare(d, setting, rs):
    """CRC over the do-nothing-plus-anchor family versus CRC over the SAC blend (same windows, same anchor gain)."""
    f = os.path.join(d, f"ablation_noop_{setting}.json")
    if not os.path.exists(f):
        return {}
    ab = json.load(open(f))
    out = {"fixed": {}, "rolling14": {}}
    cp, a0, a1, dp, b0, b1 = fixed_split(rs[0])
    for al in ALPHAS:
        x = deploy_stats(ab, cp, a0, a1, dp, b0, b1, al)
        out["fixed"][str(al)] = {"lambda": x["lambda"], "certified": x["certified"], "risk": x["risk"], "cost": x["cost"]}
        W = 14; D = n_days(ab, "E"); rows = []
        for st in range(0, D - W - HORIZON + 1):
            y = deploy_stats(ab, "E", st, st + W, "E", st + W, st + W + HORIZON, al)
            rows.append(y)
        cert = np.array([y["certified"] for y in rows]); risk = np.array([y["risk"] for y in rows])
        cost = np.array([y["cost"] for y in rows])
        out["rolling14"][str(al)] = {"cert_rate": float(cert.mean()),
                                     "hit_rate": float((risk[cert] <= al).mean()) if cert.any() else None,
                                     "risk_cert": float(risk[cert].mean()) if cert.any() else None,
                                     "cost_cert": float(cost[cert].mean()) if cert.any() else None}
    return out


def lagrangian_sensitivity(d, base_runs):
    """Lagrangian SAC (threshold 0.1) under other dual step sizes / training lengths, vs the main runs."""
    def summarise(recs, key="lagrangian_sac_0.1"):
        out = {"n_seeds": len(recs)}
        out["train_final_rate"] = float(np.mean([np.mean(r["dual_history"]["0.1"][-1]["violation_rate"]) for r in recs]))
        out["train_det_risk"] = float(np.mean([losses(r, "T", key, 0, None).mean() for r in recs]))
        out["july_risk"] = float(np.mean([losses(r, "E", key, 0, 31).mean() for r in recs]))
        out["aug_risk"] = float(np.mean([losses(r, "E", key, 31, None).mean() for r in recs]))
        nd = lambda r: arr(r, "E", key, "occ").shape[1]
        out["aug_cost"] = float(np.mean([cost_ratio(r, "E", key, 31, nd(r)) for r in recs]))
        risks = [float(losses(r, "E", key, st + 14, st + 14 + HORIZON).mean())
                 for r in recs for st in range(0, nd(r) - 14 - HORIZON + 1)]
        out["week_hit"] = float(np.mean(np.asarray(risks) <= 0.1 + 1e-12))
        return out
    res = {}
    main = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "lagrangian_M_seed*.json")))]
    main = [r for r in main if "T" in r["runs"]]
    if main:
        res["lr10_ep25"] = summarise(main)
    for f_tag, name in (("_lr3", "lr3_ep25"), ("_lr30", "lr30_ep25"), ("_ep50", "lr10_ep50")):
        recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "lagr_sens", f"lagrangian_M_seed*{f_tag}.json")))]
        if recs:
            res[name] = summarise(recs)
    return res


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results_rolling"
    runs = load(d)
    rep = {s: analyse_setting(rs) for s, rs in sorted(runs.items())}
    if "M" in rep:
        rep["M"]["lagrangian_sensitivity"] = lagrangian_sensitivity(d, runs.get("M", []))
    for s_ in rep:
        rep[s_]["ablation_noop"] = ablation_compare(d, s_, runs[s_])
    for s, a in rep.items():
        print(f"=== {s}  seeds {a['seeds']}  fixed split {a['fixed_split']}")
        print("  reference comfort", a["reference_comfort"], " non-monotone share", round(a["nonmonotone_share_cal"], 3))
        for name, rows in a["baselines"].items():
            print(f"  {name:22s} cal {np.mean([x['risk_cal'] for x in rows]):.3f}  dep {np.mean([x['risk_dep'] for x in rows]):.3f}"
                  f"  maxb {np.mean([x['max_bldg_dep'] for x in rows]):.3f}  cost {np.mean([x['cost_dep'] for x in rows]):.3f}")
        for g, v in a["anchor_gains"].items():
            print(f"  anchor g={g}: cal {v['risk_cal']:.3f} dep {v['risk_dep']:.3f} cost {v['cost_dep']:.3f} floor {v['floor']:.3f}")
        for al, rows in a["fixed"].items():
            c = [x["certified"] for x in rows]
            print(f"  fixed a={al:<5} cert {sum(c)}/{len(c)} lam {a['lambda_hat_by_seed'][al]} risk {np.mean([x['risk'] for x in rows]):.3f}"
                  f" maxb {np.mean([max(x['bldg_risk']) for x in rows]):.3f} cost {np.mean([x['cost'] for x in rows]):.3f}"
                  f" perb-max {np.mean([max(p['risk'] for p in x['perb']) for x in rows]):.3f}")
        for W, pa in a["rolling"].items():
            for al, v in pa.items():
                print(f"  roll W={W:>2} a={al:<5} cert {v['cert_rate']:.2f} E[L*1c] {v['risk_times_cert_mean']:.3f} "
                      f"hit {v['hit_rate_certified']} maxb>a {v['max_bldg_exceed_rate_certified']} "
                      f"perb cert {v['perb_cert_rate']:.2f} perb E {v['perb_risk_times_cert_mean']:.3f} perb hit {v['perb_hit_rate_certified']}")
        for ref in ("nocontrol", "basic_rbc"):
            sv = a["savings_fixed"][ref]
            print(f"  savings vs {ref}: cal {sv['daily_cal_mean']:.3f} dep {sv['daily_dep_mean']:.3f} "
                  + " ".join(f"[{al}: floor {v['floor']:.3f} cov {v['cov']:.2f} gauss {v['gauss_cov']:.2f} mean {v['mean_cov']:.2f}]"
                             for al, v in sv["levels"].items()))
    with open(os.path.join(d, "ANALYSIS.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print("wrote", os.path.join(d, "ANALYSIS.json"))


if __name__ == "__main__":
    main()
