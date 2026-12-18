"""Offline analysis of the calibrate-then-deploy runs (results_holdout/holdout_*.json).

Everything that enters the paper is computed here from the raw per-day counts and per-building
costs written by holdout_eval.py; nothing is tuned on the deployment period B.

Comfort.  A calibration unit is one (building, block of `block_days` days) of period A. Its loss
L_i(lambda) is the fraction of occupied hours in that block outside the comfort band. Because the
interpolated controller is not guaranteed to be monotone in lambda per unit, we calibrate the
monotone upper envelope L~_i(lambda) = max_{lambda' >= lambda} L_i(lambda'), which is
non-increasing and dominates L_i, so a CRC bound on L~ is also a bound on L. The selected
lambda_hat is then deployed on B and we report the realised mean unit loss on B.

Savings.  A savings unit is one (building, seed). s = 1 - c, where c is CityLearn's per-building
cost normalised by its no-control reference simulation (s > 0: cheaper than no control). We also
report the saving relative to the rule-based controller (RBC). The one-sided conformal floor is
the floor(alpha (n+1))-th smallest calibration saving.

Run: python experiments/analyze_holdout.py [results_holdout]
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from statistics import NormalDist

import numpy as np

ALPHAS_COMFORT = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30)
ALPHAS_SAVINGS = (0.05, 0.10, 0.20)
ALPHA_DEPLOY = 0.25          # comfort level of the controller whose savings are certified
BLOCK_DAYS = 1
BASELINES = ("rbc", "lagrangian", "shielding")


def load(results_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "holdout_*.json"))):
        r = json.load(open(f))
        runs.setdefault(r["setting"], []).append(r)
    return runs


def unit_losses(period_runs, key, block_days=BLOCK_DAYS):
    """(n_buildings * n_blocks,) occupied-hour violation rate per (building, block)."""
    out = []
    for b, rec in sorted(period_runs[key]["daily"].items()):
        occ = np.asarray(rec["occ"], float)
        vio = np.asarray(rec["viol_occ"], float)
        nb = len(occ) // block_days
        for k in range(nb):
            s = slice(k * block_days, (k + 1) * block_days)
            o = occ[s].sum()
            out.append(vio[s].sum() / o if o > 0 else 0.0)
    return np.asarray(out)


def building_losses(period_runs, key, block_days=BLOCK_DAYS):
    """{building: (n_blocks,)}"""
    out = {}
    for b, rec in sorted(period_runs[key]["daily"].items()):
        occ = np.asarray(rec["occ"], float)
        vio = np.asarray(rec["viol_occ"], float)
        nb = len(occ) // block_days
        out[b] = np.asarray([
            vio[k * block_days:(k + 1) * block_days].sum() / max(occ[k * block_days:(k + 1) * block_days].sum(), 1)
            for k in range(nb)])
    return out


def loss_matrix(period_runs, n_lam, block_days=BLOCK_DAYS):
    """(n_units, n_lambda)"""
    return np.stack([unit_losses(period_runs, f"lam{k}", block_days) for k in range(n_lam)], axis=1)


def monotone_envelope(L):
    """L~[:, k] = max_{k' >= k} L[:, k'] (non-increasing in lambda, dominates L)."""
    return np.maximum.accumulate(L[:, ::-1], axis=1)[:, ::-1]


def crc_select(L, alpha, B=1.0):
    """Smallest grid index whose CRC bound holds; None if infeasible."""
    n = L.shape[0]
    bound = (n / (n + 1.0)) * L.mean(axis=0) + B / (n + 1.0)
    ok = np.nonzero(bound <= alpha)[0]
    return int(ok[0]) if len(ok) else None


def comfort_analysis(runs_setting, block_days=BLOCK_DAYS):
    n_lam = len(runs_setting[0]["lambda_grid"])
    rows = {}
    for alpha in ALPHAS_COMFORT:
        per_seed = []
        for r in runs_setting:
            LA = monotone_envelope(loss_matrix(r["runs"]["A"], n_lam, block_days))
            LB = loss_matrix(r["runs"]["B"], n_lam, block_days)
            k = crc_select(LA, alpha)
            feasible = k is not None
            kk = k if feasible else n_lam - 1          # infeasible -> full deferral, flagged
            kpB = r["runs"]["B"][f"lam{kk}"]["kpis"]["district"]
            # per-building (conditional) variant: CRC on each building's own A blocks
            bA = {b: monotone_envelope(np.stack([building_losses(r["runs"]["A"], f"lam{j}", block_days)[b]
                                                 for j in range(n_lam)], axis=1))
                  for b in r["runs"]["A"]["lam0"]["daily"]}
            cond = {}
            for b, Lb in bA.items():
                kb = crc_select(Lb, alpha)
                kbb = kb if kb is not None else n_lam - 1
                lbB = building_losses(r["runs"]["B"], f"lam{kbb}", block_days)[b]
                cond[b] = {"k": kbb, "feasible": kb is not None, "risk_B": float(lbB.mean())}
            # in-period check: random half of A units calibrates, the other half tests
            rng = np.random.default_rng(r["seed"])
            idx = rng.permutation(LA.shape[0]); h = LA.shape[0] // 2
            k_in = crc_select(LA[idx[:h]], alpha)
            k_in = k_in if k_in is not None else n_lam - 1
            LA_raw = loss_matrix(r["runs"]["A"], n_lam, block_days)
            per_seed.append({
                "seed": r["seed"], "k": kk, "lambda_hat": r["lambda_grid"][kk], "feasible": feasible,
                "risk_A_cal": float(LA[:, kk].mean()),
                "risk_B": float(LB[:, kk].mean()),
                "kpi_discomfort_B": kpB["discomfort_proportion"], "cost_B": kpB["cost_total"],
                "carbon_B": kpB["carbon_emissions_total"], "peak_B": kpB["daily_peak_average"],
                "risk_in_period_test": float(LA_raw[idx[h:], k_in].mean()),
                "cond": cond,
                "pooled_bldg_risk_B": {b: float(v.mean()) for b, v in
                                       building_losses(r["runs"]["B"], f"lam{kk}", block_days).items()},
                "cond_max_risk_B": max(v["risk_B"] for v in cond.values()),
                "cond_cost_B": None,
            })
        rows[alpha] = per_seed
    return rows


def baseline_table(runs_setting, period="B", block_days=BLOCK_DAYS):
    n_lam = len(runs_setting[0]["lambda_grid"])
    keys = {"SAC (grid-only)": "lam0", "Demand-follow anchor": f"lam{n_lam - 1}",
            "RBC": "rbc", "Lagrangian SAC": "lagrangian", "Shielded SAC": "shielding"}
    out = {}
    for name, key in keys.items():
        vals = []
        for r in runs_setting:
            pr = r["runs"][period]
            d = pr[key]["kpis"]["district"]
            bl = building_losses(pr, key, block_days)
            vals.append({"risk": float(unit_losses(pr, key, block_days).mean()),
                         "kpi_discomfort": d["discomfort_proportion"], "cost": d["cost_total"],
                         "carbon": d["carbon_emissions_total"], "peak": d["daily_peak_average"],
                         "max_bldg_risk": max(float(v.mean()) for v in bl.values())})
        out[name] = vals
    return out


def conformal_floor(cal, alpha):
    k = math.floor(alpha * (len(cal) + 1))
    return sorted(cal)[k - 1] if k >= 1 else -math.inf


def gaussian_floor(cal, alpha):
    return float(np.mean(cal) - NormalDist().inv_cdf(1 - alpha) * np.std(cal))


def savings_units(runs_setting, period, comfort_rows, alpha=ALPHA_DEPLOY):
    """[(building, seed, s_vs_nocontrol, s_vs_rbc)] for the deployed controller at `alpha`."""
    by_seed = {row["seed"]: row["k"] for row in comfort_rows[alpha]}
    out = []
    for r in runs_setting:
        pr = r["runs"][period]
        k = by_seed[r["seed"]]
        for b, kp in pr[f"lam{k}"]["kpis"]["building"].items():
            c = kp["cost_total"]; c_rbc = pr["rbc"]["kpis"]["building"][b]["cost_total"]
            out.append((b, r["seed"], 1.0 - c, (c_rbc - c) / c_rbc))
    return out


def savings_analysis(runs_setting, comfort_rows):
    A = savings_units(runs_setting, "A", comfort_rows)
    B = savings_units(runs_setting, "B", comfort_rows)
    res = {"n_A": len(A), "n_B": len(B), "buildings": sorted({u[0] for u in A})}
    for j, ref in ((2, "nocontrol"), (3, "rbc")):
        sA = [u[j] for u in A]; sB = [u[j] for u in B]
        res[ref] = {"A_mean": float(np.mean(sA)), "A_min": float(np.min(sA)),
                    "B_mean": float(np.mean(sB)), "B_min": float(np.min(sB)), "levels": {}}
        for alpha in ALPHAS_SAVINGS:
            lv = {}
            for name, fn in (("conformal", conformal_floor), ("gaussian", gaussian_floor),
                             ("mean", lambda c, a: float(np.mean(c)))):
                f = fn(sA, alpha)
                lv[name] = {"floor": f, "coverage_B": float(np.mean([x >= f for x in sB]))}
            # leave-one-building-out: calibrate on the other buildings' A units, test on the
            # held-out building's B units (the "new household" question)
            lobo = []
            for b in res["buildings"]:
                cal = [u[j] for u in A if u[0] != b]; te = [u[j] for u in B if u[0] == b]
                f = conformal_floor(cal, alpha)
                lobo.append({"building": b, "floor": f, "coverage_B": float(np.mean([x >= f for x in te]))})
            lv["conformal_lobo"] = lobo
            lv["conformal_lobo_pooled"] = float(np.mean([x["coverage_B"] for x in lobo]))
            res[ref]["levels"][str(alpha)] = lv
    return res


def summarize(vals, key):
    x = np.asarray([v[key] for v in vals], float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results_holdout"
    runs = load(results_dir)
    report = {}
    for setting, rs in sorted(runs.items()):
        comfort = comfort_analysis(rs)
        report[setting] = {
            "seeds": sorted(r["seed"] for r in rs),
            "git_commits": sorted({r["git_commit"] for r in rs}),
            "comfort": {str(a): v for a, v in comfort.items()},
            "baselines_B": baseline_table(rs, "B"),
            "baselines_A": baseline_table(rs, "A"),
            "savings": savings_analysis(rs, comfort),
            "perbuilding_anchor_B": {b: [float(building_losses(r["runs"]["B"], f"lam{len(r['lambda_grid']) - 1}")[b].mean())
                                         for r in rs] for b in rs[0]["runs"]["B"]["lam0"]["daily"]},
            "perbuilding_anchor_A": {b: [float(building_losses(r["runs"]["A"], f"lam{len(r['lambda_grid']) - 1}")[b].mean())
                                         for r in rs] for b in rs[0]["runs"]["A"]["lam0"]["daily"]},
            "block_sensitivity": {str(bd): {str(a): [row["risk_B"] for row in v]
                                            for a, v in comfort_analysis(rs, bd).items()}
                                  for bd in (1, 3, 7)},
        }
        print(f"=== {setting}: {len(rs)} seeds ===")
        for a, v in comfort.items():
            m, s = summarize(v, "risk_B"); c, cs = summarize(v, "cost_B")
            fe = sum(x["feasible"] for x in v); ok = sum(x["risk_B"] <= a for x in v)
            print(f"  alpha={a:<5} feasible {fe}/{len(v)}  risk_B {m:.3f}+-{s:.3f}  "
                  f"<=alpha {ok}/{len(v)}  cost_B {c:.3f}+-{cs:.3f}  "
                  f"in-period {summarize(v, 'risk_in_period_test')[0]:.3f}  "
                  f"cond max-bldg {summarize(v, 'cond_max_risk_B')[0]:.3f}")
        for name, v in report[setting]["baselines_B"].items():
            print(f"  {name:<22} risk_B {summarize(v, 'risk')[0]:.3f}  cost_B {summarize(v, 'cost')[0]:.3f}")
        sv = report[setting]["savings"]
        for ref in ("nocontrol", "rbc"):
            print(f"  savings vs {ref}: A mean {sv[ref]['A_mean']:.3f}  B mean {sv[ref]['B_mean']:.3f}  B min {sv[ref]['B_min']:.3f}")
            for a, lv in sv[ref]["levels"].items():
                print(f"    alpha={a}: conformal floor {lv['conformal']['floor']:.3f} cov_B {lv['conformal']['coverage_B']:.3f} | "
                      f"gauss cov_B {lv['gaussian']['coverage_B']:.3f} | mean cov_B {lv['mean']['coverage_B']:.3f} | "
                      f"LOBO {lv['conformal_lobo_pooled']:.3f}")
    with open(os.path.join(results_dir, "ANALYSIS.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print("wrote", os.path.join(results_dir, "ANALYSIS.json"))


if __name__ == "__main__":
    main()
