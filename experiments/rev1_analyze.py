"""Summaries of the first-revision simulations (rev1_counterfactual.py, rev1_chained.py). No simulation.

A. Realised-state chained deployment (rs_*.json), per setting, family, twin, anchor and target alpha, over the
   deployment weeks of all seeds (weeks are disjoint within a seed; seeds are independent training runs):
   certification rate, R_bound estimate (risk x certified, abstentions = 0), mean risk of certified weeks, weekly hit
   rate, mean worst-building risk and share of certified weeks with a building above alpha, cost of certified weeks,
   risk and cost over all weeks (anchor in abstained weeks), the anchor's risk in abstained weeks; 95% t-intervals
   over seeds for the main quantities. Deployment losses are measured on the plant.
B. Counterfactual rolling protocol (cf_*.json), 14-day calibration / 7-day deployment windows sliding by one day,
   exactly as in the Letter, for: the retrained SAC blend with the ideal anchor (consistency with the Letter), the
   blend with the estimated anchor (scales 1, 0.85, 1.15), the scaled estimated anchor, the cost-reward SAC blend,
   and the demand-informed Lagrangian family recalibrated per window by the same CRC rule (members ordered
   tau = 0.30, 0.20, 0.10, 0.05, anchor) plus the plug-in rule; and the fixed Lagrangian SACs run in every week.
   Block-bootstrap intervals as in rev1_offline.py.

Run: python experiments/rev1_analyze.py <rev1_dir> <out_json>
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402

EPS = 1e-12
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def tci(x):
    x = np.asarray([v for v in x if v is not None and not math.isnan(v)], float)
    if len(x) < 2:
        return None
    h = T95[len(x) - 1] * x.std(ddof=1) / math.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


# ------------------------------------------------------------------------------------------------------------------
def chained_rows(rec):
    """One row per deployment week of a realised-state run."""
    r = {"runs": {"E": {"x": rec}}}
    rows = []
    member = rec["day_member"]
    K = max(member) + 1 if member else None
    for w in rec["weeks"]:
        s = w["start"]
        LB = ar.losses(r, "E", "x", s, s + ar.HORIZON)
        rows.append({"cert": w["certified"], "risk": float(LB.mean()), "worst": float(LB.mean(1).max()),
                     "cost": ar.cost_ratio(r, "E", "x", s, s + ar.HORIZON), "selected": w["selected"],
                     "cal_floor": w["cal_mean_env"][-1]})
    return rows


def week_metrics(rows, alpha):
    m = ro.metrics(rows, alpha)
    ab = [x for x in rows if not x["cert"]]
    m["n_weeks"] = len(rows)
    if ab:
        m["abstain_risk"] = float(np.mean([x["risk"] for x in ab]))
    return m


def analyse_chained(d):
    files = sorted(glob.glob(os.path.join(d, "chained", "rs_*.json")))
    groups = {}
    for f in files:
        rec = json.load(open(f))
        key = (rec["setting"], rec["family"], rec["twin"], rec["anchor"])
        for a, run in rec["runs"].items():
            groups.setdefault(key, {}).setdefault(a, {})[rec["seed"]] = chained_rows(run)
        mc = rec.get("mechanics_check")
        if mc is not None and mc["max_abs_diff"] != 0.0:
            raise RuntimeError(f"{f}: mechanics check failed {mc}")
    out = {}
    for (s, fam, tw, an), per_a in sorted(groups.items()):
        k = f"{s}|{fam}|{tw}|{an}"
        out[k] = {}
        for a, per_seed in sorted(per_a.items(), key=lambda x: float(x[0])):
            al = float(a)
            allrows = [x for sd in sorted(per_seed) for x in per_seed[sd]]
            seedm = [week_metrics(per_seed[sd], al) for sd in sorted(per_seed)]
            out[k][a] = {"n_seeds": len(per_seed), "point": week_metrics(allrows, al),
                         "seed_t95": {q: tci([sm.get(q) for sm in seedm]) for q in
                                      ("cert_rate", "R_bound_est", "R_cert", "hit", "cost_cert", "risk_all",
                                       "cost_all", "worst_exceed")}}
    return out


# ------------------------------------------------------------------------------------------------------------------
def as_rolling(cf, prefix):
    """A rolling-protocol record whose lam<k> are the cf runs <prefix>lam<k> (prefix '' = the ideal blend)."""
    runs = {f"lam{k}": cf["runs"]["E"][f"{prefix}lam{k}"] for k in range(len(cf["lambda_grid"]))}
    return {"lambda_grid": cf["lambda_grid"], "runs": {"E": runs}}


def lagr_family(cf, anchor_key="lam10"):
    taus = ("0.30", "0.20", "0.10", "0.05")
    runs = {f"lam{i}": cf["runs"]["E"][f"lagrdi{t}"] for i, t in enumerate(taus)}
    runs[f"lam{len(taus)}"] = cf["runs"]["E"][anchor_key]
    return {"lambda_grid": [0, 1, 2, 3, 4], "members": [f"lagrdi{t}" for t in taus] + ["anchor"],
            "runs": {"E": runs}}


def rolling_family(recs, rules=("crc", "plugin"), rng=None):
    D = ar.n_days(recs[0], "E")
    starts = list(range(0, D - ro.W - ro.H + 1))
    per_seed = [ro.records(r, starts, rules) for r in recs]
    res = {}
    for rule in rules:
        res[rule] = {}
        for a in ro.ALPHAS:
            rows_s = [ps[rule][a] for ps in per_seed]
            allrows = [x for rr in rows_s for x in rr]
            res[rule][str(a)] = {"point": ro.metrics(allrows, a),
                                 "block_boot95": ro.block_boot(rows_s, a, rng, ("cert_rate", "R_bound_est", "hit",
                                                                                 "cost_cert", "risk_all",
                                                                                 "cost_all"))}
    return res, per_seed


def fixed_weeks(recs, key):
    D = ar.n_days(recs[0], "E")
    starts = list(range(0, D - ro.W - ro.H + 1))
    wk = [ro.week_stats(r, key, s) for r in recs for s in starts]
    risk = np.array([x[0] for x in wk]); worst = np.array([x[1] for x in wk]); cost = np.array([x[2] for x in wk])
    return {"risk": float(risk.mean()), "worst": float(worst.mean()), "cost": float(cost.mean()),
            "hit": {str(a): float((risk <= a + EPS).mean()) for a in ro.ALPHAS}}


def analyse_cf(d, rng):
    files = sorted(glob.glob(os.path.join(d, "counterfactual", "cf_*.json")))
    merged = {}
    for f in files:                      # per-group files of one (setting, seed) are merged into one record
        cf = json.load(open(f))
        key = (cf["setting"], cf["seed"])
        if key not in merged:
            merged[key] = cf
        else:
            m = merged[key]
            for k in ("anchor_gain", "anchor_gain_est"):
                if m[k] != cf[k]:
                    raise RuntimeError(f"{f}: {k} differs between group files")
            dup = set(m["runs"]["E"]) & set(cf["runs"]["E"])
            if dup:
                raise RuntimeError(f"{f}: runs present twice: {sorted(dup)[:3]}")
            m["runs"]["E"].update(cf["runs"]["E"])
    need = [f"{p}lam{k}" for p in ("", "est_", "est085_", "est115_", "estnoop_", "cost_") for k in range(11)] + \
        [f"lagrdi{t}" for t in ("0.05", "0.10", "0.20", "0.30")]
    by_s, incomplete = {}, []
    for (s, sd), cf in sorted(merged.items()):
        if all(k in cf["runs"]["E"] for k in need):
            by_s.setdefault(s, []).append(cf)
        else:
            incomplete.append(f"{s}{sd}")
    print("counterfactual: complete", {s: len(v) for s, v in by_s.items()}, "incomplete (skipped)", incomplete)
    out = {}
    for s, cfs in sorted(by_s.items()):
        o = {"n_seeds": len(cfs), "anchor_gain": [c["anchor_gain"] for c in cfs],
             "anchor_gain_est": [c["anchor_gain_est"] for c in cfs], "families": {}, "fixed": {}}
        for name, prefix in (("sac_ideal", ""), ("sac_est", "est_"), ("sac_est085", "est085_"),
                             ("sac_est115", "est115_"), ("scaled_est_anchor", "estnoop_"), ("cost_ideal", "cost_")):
            recs = [as_rolling(c, prefix) for c in cfs]
            o["families"][name], _ = rolling_family(recs, rng=rng)
        lag = [lagr_family(c) for c in cfs]
        o["families"]["lagrdi_recalibrated"], _ = rolling_family(lag, rng=rng)
        for t in ("0.05", "0.10", "0.20", "0.30"):
            o["fixed"][f"lagrdi{t}"] = fixed_weeks(cfs, f"lagrdi{t}")
        o["fixed"]["anchor_ideal"] = fixed_weeks(cfs, "lam10")
        o["fixed"]["anchor_est"] = fixed_weeks(cfs, "est_lam10")
        o["fixed"]["grid_sac"] = fixed_weeks(cfs, "lam0")
        o["fixed"]["cost_sac"] = fixed_weeks(cfs, "cost_lam0")
        out[s] = o
    return out


def main():
    d, out_f = sys.argv[1:3]
    rng = np.random.default_rng(20261119)
    res = {"chained_realised": analyse_chained(d), "counterfactual": analyse_cf(d, rng)}
    json.dump(res, open(out_f, "w"), indent=1)
    for k, per_a in res["chained_realised"].items():
        for a in ("0.1", "0.2", "0.3"):
            if a in per_a:
                p = per_a[a]["point"]
                print(f"RS {k:28s} a={a} n={per_a[a]['n_seeds']} cert {p['cert_rate']:.2f} hit {p.get('hit', float('nan')):.2f} "
                      f"Rb {p['R_bound_est']:.3f} Rcert {p.get('R_cert', float('nan')):.3f} cost_cert {p.get('cost_cert', float('nan')):.3f} "
                      f"worst_exc {p.get('worst_exceed', float('nan')):.2f} abst_risk {p.get('abstain_risk', float('nan')):.3f}")
    for s, o in res["counterfactual"].items():
        for fam, r in o["families"].items():
            for a in ("0.1", "0.2", "0.3"):
                p = r["crc"][a]["point"]
                print(f"CF {s} {fam:20s} a={a} cert {p['cert_rate']:.2f} hit {p.get('hit', float('nan')):.2f} "
                      f"Rb {p['R_bound_est']:.3f} cost_cert {p.get('cost_cert', float('nan')):.3f} cost_all {p['cost_all']:.3f}")
        for k, v in o["fixed"].items():
            print(f"CF {s} fixed {k:14s} risk {v['risk']:.3f} worst {v['worst']:.3f} cost {v['cost']:.3f}")
    print("written", out_f)


if __name__ == "__main__":
    main()
