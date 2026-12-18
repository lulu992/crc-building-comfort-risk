"""Comfort--cost comparison of selection rules and controllers on the rolling deployment weeks (offline, no simulation).

Reads the stored per-day results of the rolling protocol and recomputes, on the same 14-day calibration windows and
7-day deployment weeks as analyze_rolling.py, for every setting (M, X rolled within R2 = "M3", T):

  selection rules over a deferral family, at each target alpha
    crc_sac        CRC on the envelope with abstention, SAC blend (1-lam) a_SAC + lam a_anchor   (the method)
    plugin_sac     plug-in rule on the envelope (mean envelope loss <= alpha), SAC blend
    crc_anchor     CRC on the envelope, scaled anchor lam a_anchor (do-nothing blend, ablation_noop_<s>.json)
    plugin_anchor  plug-in rule on the envelope, scaled anchor
  fixed controllers run in every week: grid-only SAC, comfort-weighted SAC, shielded SAC, Lagrangian SACs, anchor.

For each rule and target it reports the three quantities the manuscript keeps apart:
  (a) bound   E[L 1{cert}], abstentions counted as zero (the quantity bounded by the proposition),
  (b) cond    E[L | cert], the mean risk of certified weeks,
  (c) weekly  share of certified weeks whose district risk is <= alpha, the mean worst-building risk of certified
              weeks and the share of certified weeks in which some building exceeds alpha,
together with the mean cost of certified weeks and of all weeks (anchor during abstentions).
The CRC and plug-in numbers of the SAC blend reproduce results_*/ANALYSIS.json (checked at the end).

Run: python experiments/compare_controllers.py [results_rolling] [results_tx_nm] [results_compare]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402

W, H = 14, ar.HORIZON
FIXED = (("Grid-only SAC", "lam0"), ("Comfort-weighted SAC", "comfort_weighted_sac"),
         ("Shielded SAC", "shielded_sac"), ("Lagrangian SAC, threshold 0.1", "lagrangian_sac_0.1"),
         ("Lagrangian SAC, threshold 0.2", "lagrangian_sac_0.2"), ("Demand-follow anchor", None))
EPS = 1e-12


def weekly(r, key, starts):
    """district risk, worst-building risk and cost of the deployment week after each calibration window"""
    out = []
    for s in starts:
        LB = ar.losses(r, "E", key, s + W, s + W + H)
        out.append((float(LB.mean()), float(LB.mean(1).max()), LB.mean(1),
                    ar.cost_ratio(r, "E", key, s + W, s + W + H)))
    return out


def family_records(r, starts):
    """per window: envelope mean loss and CRC bound inputs, and the deployment-week stats of every lambda"""
    nl = ar.n_lam(r)
    wk = [weekly(r, f"lam{k}", starts) for k in range(nl)]
    recs = []
    for j, s in enumerate(starts):
        Lenv = ar.envelope(ar.loss_cube(r, "E", s, s + W).reshape(-1, nl))
        recs.append({"Lenv": Lenv, "week": [wk[k][j] for k in range(nl)]})
    return recs


def select(rule, Lenv, alpha):
    if rule == "crc":
        return ar.crc(Lenv, alpha)
    ok = np.nonzero(Lenv.mean(0) <= alpha + EPS)[0]
    return int(ok[0]) if len(ok) else None


def summarise(rows, alpha):
    sel = np.array([x["sel"] for x in rows]); risk = np.array([x["risk"] for x in rows])
    worst = np.array([x["worst"] for x in rows]); cost = np.array([x["cost"] for x in rows])
    lam = [x["lam"] for x in rows if x["sel"]]
    any_ = bool(sel.any())
    return {"n": len(rows), "sel_rate": float(sel.mean()),
            "bound": float((risk * sel).mean()),
            "cond": float(risk[sel].mean()) if any_ else None,
            "hit": float((risk[sel] <= alpha + EPS).mean()) if any_ else None,
            "worst": float(worst[sel].mean()) if any_ else None,
            "worst_exceed": float((worst[sel] > alpha + EPS).mean()) if any_ else None,
            "worst_week": float(risk[sel].max()) if any_ else None,
            "cost_sel": float(cost[sel].mean()) if any_ else None,
            "risk_all": float(risk.mean()), "cost_all": float(cost.mean()),
            "lambda_mean": float(np.mean(lam)) if lam else None}


def analyse(rs, noop):
    D = ar.n_days(rs[0], "E")
    starts = list(range(0, D - W - H + 1))
    out = {"n_runs": len(rs), "n_windows": len(starts), "select": {}, "fixed": {}, "curve": {}}
    fams = {"sac": [(r, family_records(r, starts)) for r in rs]}
    if noop is not None:
        fams["anchor"] = [(noop, family_records(noop, starts))]
    for fam, items in fams.items():
        nl = ar.n_lam(items[0][0])
        # deferral curve over all deployment weeks (mean over runs and weeks)
        out["curve"][fam] = {"lambda": items[0][0]["lambda_grid"],
                             "risk": [float(np.mean([w["week"][k][0] for _, rec in items for w in rec])) for k in range(nl)],
                             "cost": [float(np.mean([w["week"][k][3] for _, rec in items for w in rec])) for k in range(nl)]}
        for rule in ("crc", "plugin"):
            per = {}
            for alpha in ar.ALPHAS:
                rows = []
                for r, rec in items:
                    for w in rec:
                        k = select(rule, w["Lenv"], alpha)
                        kk = nl - 1 if k is None else k
                        rk, wo, _, c = w["week"][kk]
                        rows.append({"sel": k is not None, "risk": rk, "worst": wo, "cost": c,
                                     "lam": r["lambda_grid"][kk]})
                per[str(alpha)] = summarise(rows, alpha)
            out["select"][f"{rule}_{fam}"] = per
    for name, key in FIXED:
        if key is not None and key not in rs[0]["runs"]["E"]:
            continue
        wk = [x for r in rs for x in weekly(r, key or ar.key_anchor(r), starts)]
        risk = np.array([x[0] for x in wk]); worst = np.array([x[1] for x in wk]); cost = np.array([x[3] for x in wk])
        out["fixed"][name] = {"n": len(wk), "risk": float(risk.mean()), "worst": float(worst.mean()),
                              "cost": float(cost.mean()), "worst_week": float(risk.max()),
                              "hit": {str(a): float((risk <= a + EPS).mean()) for a in ar.ALPHAS},
                              "worst_exceed": {str(a): float((worst > a + EPS).mean()) for a in ar.ALPHAS}}
    return out


def check(res, an):
    """the SAC-blend CRC and plug-in numbers must reproduce ANALYSIS.json (same windows, same rule)"""
    dmax = 0.0
    for al in ar.ALPHAS:
        v = an["rolling"]["14"][str(al)]; c = res["select"]["crc_sac"][str(al)]; p = res["select"]["plugin_sac"][str(al)]
        pairs = [(c["sel_rate"], v["cert_rate"]), (c["bound"], v["risk_times_cert_mean"]),
                 (c["cond"], v["risk_mean_certified"]), (c["hit"], v["hit_rate_certified"]),
                 (c["cost_sel"], v["cost_mean_certified"]), (c["worst"], v["max_bldg_mean_certified"]),
                 (c["worst_exceed"], v["max_bldg_exceed_rate_certified"]),
                 (p["sel_rate"], v["plugin_env_sel_rate"]), (p["hit"], v["plugin_env_hit_rate"]),
                 (p["cond"], v["plugin_env_cond_risk"])]
        ab = an.get("ablation_noop", {}).get("rolling14", {}).get(str(al))
        if ab and "crc_anchor" in res["select"]:
            q = res["select"]["crc_anchor"][str(al)]
            pairs += [(q["sel_rate"], ab["cert_rate"]), (q["hit"], ab["hit_rate"]), (q["cond"], ab["risk_cert"]),
                      (q["cost_sel"], ab["cost_cert"])]
        for x, y in pairs:
            if x is None or y is None:
                assert x is None and y is None, (al, x, y)
                continue
            dmax = max(dmax, abs(x - y))
    return dmax


def main():
    d_m = sys.argv[1] if len(sys.argv) > 1 else "results_rolling"
    d_t = sys.argv[2] if len(sys.argv) > 2 else "results_tx_nm"
    out_d = sys.argv[3] if len(sys.argv) > 3 else "results_compare"
    os.makedirs(out_d, exist_ok=True)
    res = {"W": W, "H": H, "alphas": list(ar.ALPHAS), "settings": {}}
    for d in (d_m, d_t):
        if not os.path.exists(os.path.join(d, "ANALYSIS.json")):
            continue
        runs = ar.load(d); an = json.load(open(os.path.join(d, "ANALYSIS.json")))
        for s, rs in sorted(runs.items()):
            f = os.path.join(d, f"ablation_noop_{s}.json")
            noop = json.load(open(f)) if os.path.exists(f) else None
            r = analyse(rs, noop)
            r["check_max_abs_diff_vs_ANALYSIS"] = check(r, an[s])
            res["settings"][s] = r
            print(f"{s}: {len(rs)} runs, {r['n_windows']} windows, max |diff| vs ANALYSIS.json "
                  f"{r['check_max_abs_diff_vs_ANALYSIS']:.2e}")
            for rule, per in r["select"].items():
                for al in ("0.1", "0.2", "0.3"):
                    v = per[al]
                    print(f"  {rule:14s} a={al:<4} sel {v['sel_rate']:.2f} bound {v['bound']:.3f} cond {v['cond']} "
                          f"hit {v['hit']} worst {v['worst']} cost {v['cost_sel']}")
            for name, v in r["fixed"].items():
                print(f"  {name:30s} risk {v['risk']:.3f} worst {v['worst']:.3f} cost {v['cost']:.3f} "
                      f"hit0.1 {v['hit']['0.1']:.2f} hit0.2 {v['hit']['0.2']:.2f}")
    json.dump(res, open(os.path.join(out_d, "COMPARE.json"), "w"), indent=1)
    print("written", os.path.join(out_d, "COMPARE.json"))


if __name__ == "__main__":
    main()
