"""Analysis of the chained (state-continuous) rolling deployment (docs/PLAN_chained.md).

Input: <dir>/chained_{M,X,T}_seed*.json from chained_eval.py / rolling_eval_tx_nm.py. Each file holds the
counterfactual lambda-grid record of one seed (independent always-lambda trajectories over July-August) and the
chained runs. For every setting and target alpha, over seeds x non-overlapping deployment weeks (W = 14 calibration
days, weeks starting on days 14, 21, ..., 49), it reports for the CHAINED deployment and, on the same weeks with the
same selected lambda, for the INDEPENDENT-trajectory scoring used in the manuscript's rolling evaluation:
certification rate (identical by construction), E[L 1{cert}] (the bounded quantity), E[L | cert], share of certified
weeks with risk <= alpha, deployed risk (abstentions run the anchor), share of certified weeks in which some building
exceeds alpha, cost ratio of the certified weeks (pooled cost / pooled reference cost), mean daily saving
1 - cost/reference of the certified weeks; and the paired chained-minus-independent differences (mean, mean absolute,
largest absolute, on the first day of each week and on days 2-7, and the share of certified weeks whose
hit/miss status differs).
For M and X it also scores the fresh counterfactual records with the manuscript's sliding-window rolling evaluation
(W = 14, slide 1 day) next to the stored results_rolling/ANALYSIS.json, to show how much retraining the SAC moved the
headline numbers (CityLearn's SAC samples its replay buffer with an unseeded Python `random` in the original runs).

Run: python experiments/analyze_chained.py ~/hcsg/results_chained [~/hcsg/results_rolling/ANALYSIS.json]
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402

H = ar.HORIZON


def pseudo(rec, run):
    """A record in analyze_rolling's layout whose only run is the chained run (for ar.losses / ar.cost_ratio)."""
    return {"lambda_grid": rec["lambda_grid"], "runs": {"E": {"chain": run}}}


def week_rows(rec):
    ch = rec["chained"]
    out = {}
    for al in ch["alphas"]:
        run = ch["runs"][ch["alpha_to_run"][str(al)]]
        pr = pseudo(rec, run)
        rows = []
        for s, k, cert in ch["schedules"][str(al)]:
            key = f"lam{k}"
            Li = ar.losses(rec, "E", key, s, s + H); Lc = ar.losses(pr, "E", "chain", s, s + H)
            si = (1 - ar.arr(rec, "E", key, "cost")[:, s:s + H]
                  / np.maximum(ar.arr(rec, "E", key, "cost_ref")[:, s:s + H], 1e-9)).ravel()
            sc = (1 - ar.arr(pr, "E", "chain", "cost")[:, s:s + H]
                  / np.maximum(ar.arr(pr, "E", "chain", "cost_ref")[:, s:s + H], 1e-9)).ravel()
            rows.append({"seed": rec["seed"], "start": s, "k": k, "lambda": rec["lambda_grid"][k], "certified": bool(cert),
                         "ind_risk": float(Li.mean()), "ch_risk": float(Lc.mean()),
                         "ind_max_bldg": float(Li.mean(1).max()), "ch_max_bldg": float(Lc.mean(1).max()),
                         "ind_day1": float(Li[:, 0].mean()), "ch_day1": float(Lc[:, 0].mean()),
                         "ind_rest": float(Li[:, 1:].mean()), "ch_rest": float(Lc[:, 1:].mean()),
                         "ind_cost": ar.cost_ratio(rec, "E", key, s, s + H), "ch_cost": ar.cost_ratio(pr, "E", "chain", s, s + H),
                         "ind_saving": float(np.mean(si)), "ch_saving": float(np.mean(sc))})
        out[str(al)] = rows
    return out


def summarise(rows, alpha):
    cert = np.array([r["certified"] for r in rows])
    res = {"n_weeks": len(rows), "cert_rate": float(cert.mean())}
    for p in ("ind", "ch"):
        risk = np.array([r[f"{p}_risk"] for r in rows]); mx = np.array([r[f"{p}_max_bldg"] for r in rows])
        res[p] = {"risk_times_cert_mean": float((risk * cert).mean()),
                  "bounded": bool((risk * cert).mean() <= alpha + 1e-12),
                  "risk_cond": float(risk[cert].mean()) if cert.any() else None,
                  "hit_rate": float((risk[cert] <= alpha + 1e-12).mean()) if cert.any() else None,
                  "deployed_mean": float(risk.mean()),
                  "some_bldg_exceed": float((mx[cert] > alpha + 1e-12).mean()) if cert.any() else None,
                  "cost_cert": float(np.mean([r[f"{p}_cost"] for r in rows if r["certified"]])) if cert.any() else None,
                  "cost_all": float(np.mean([r[f"{p}_cost"] for r in rows])),
                  "saving_cert": float(np.mean([r[f"{p}_saving"] for r in rows if r["certified"]])) if cert.any() else None}
    d = np.array([r["ch_risk"] - r["ind_risk"] for r in rows])
    d1 = np.array([r["ch_day1"] - r["ind_day1"] for r in rows]); dr = np.array([r["ch_rest"] - r["ind_rest"] for r in rows])
    dc = np.array([r["ch_cost"] - r["ind_cost"] for r in rows])
    flips = [(r["ch_risk"] <= alpha + 1e-12) != (r["ind_risk"] <= alpha + 1e-12) for r in rows if r["certified"]]
    res["diff"] = {"risk_mean": float(d.mean()), "risk_mean_abs": float(np.abs(d).mean()), "risk_max_abs": float(np.abs(d).max()),
                   "risk_mean_cert": float(d[cert].mean()) if cert.any() else None,
                   "day1_mean_abs": float(np.abs(d1).mean()), "rest_mean_abs": float(np.abs(dr).mean()),
                   "cost_mean": float(dc.mean()), "cost_mean_abs": float(np.abs(dc).mean()),
                   "share_identical_weeks": float(np.mean(np.abs(d) == 0)),
                   "hit_flip_rate_cert": float(np.mean(flips)) if flips else None,
                   "n_hit_to_miss": int(sum(r["certified"] and r["ind_risk"] <= alpha + 1e-12 < r["ch_risk"] for r in rows)),
                   "n_miss_to_hit": int(sum(r["certified"] and r["ch_risk"] <= alpha + 1e-12 < r["ind_risk"] for r in rows))}
    return res


def switch_weeks(rows_by_seed):
    """Share of deployment weeks whose lambda differs from the lambda that ran the previous week (anchor before week 0)."""
    n = sw = 0
    for rows in rows_by_seed:
        prev = None
        for r in sorted(rows, key=lambda x: x["start"]):
            p = prev if prev is not None else 10
            sw += int(r["k"] != p); n += 1; prev = r["k"]
    return sw / max(n, 1)


def sliding_fresh(recs, alphas, W=14):
    """The manuscript's sliding-window rolling metrics (W = 14, slide 1 day) on the fresh counterfactual records."""
    out = {}
    for al in alphas:
        cert, risk = [], []
        for r in recs:
            nd = ar.n_days(r, "E")
            for s in range(0, nd - W - H + 1):
                st = ar.deploy_stats(r, "E", s, s + W, "E", s + W, s + W + H, al)
                cert.append(st["certified"]); risk.append(st["risk"])
        cert = np.array(cert); risk = np.array(risk)
        out[str(al)] = {"cert_rate": float(cert.mean()), "risk_times_cert_mean": float((risk * cert).mean()),
                        "hit_rate_certified": float((risk[cert] <= al + 1e-12).mean()) if cert.any() else None}
    return out


def main():
    d = sys.argv[1]
    stored = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else None
    out = {"W": None, "H": H, "settings": {}}
    for s in ("M", "X", "T"):
        files = sorted(glob.glob(os.path.join(d, f"chained_{s}_seed*.json")))
        if not files:
            continue
        recs = [json.load(open(f)) for f in files]
        out["W"] = recs[0]["chained"]["W"]
        alphas = recs[0]["chained"]["alphas"]
        per = {}
        rows_all = {str(a): [] for a in alphas}
        rows_seed = {str(a): [] for a in alphas}
        for r in recs:
            wr = week_rows(r)
            for a in alphas:
                rows_all[str(a)] += wr[str(a)]; rows_seed[str(a)].append(wr[str(a)])
        for a in alphas:
            per[str(a)] = summarise(rows_all[str(a)], float(a))
            per[str(a)]["switch_share"] = switch_weeks(rows_seed[str(a)])
            per[str(a)]["distinct_lambda"] = sorted({x["lambda"] for x in rows_all[str(a)]})
        res = {"seeds": sorted(r["seed"] for r in recs), "week_starts": recs[0]["chained"]["week_starts"],
               "anchor_gain": sorted({r["anchor_gain"] for r in recs}),
               "mechanics_identical_all": all(r["chained"]["mechanics_check"]["identical"] for r in recs),
               "mechanics_max_abs_diff": max(r["chained"]["mechanics_check"]["max_abs_diff"] for r in recs),
               "n_chained_sims": int(sum(len(r["chained"]["runs"]) for r in recs)),
               "git_commits": sorted({r["git_commit"] for r in recs}), "per_alpha": per,
               "n_configs": len(alphas),
               "n_bounded_chained": int(sum(per[str(a)]["ch"]["bounded"] for a in alphas)),
               "n_bounded_independent": int(sum(per[str(a)]["ind"]["bounded"] for a in alphas)),
               "max_excess_chained": float(max(per[str(a)]["ch"]["risk_times_cert_mean"] - float(a) for a in alphas)),
               "rows": rows_all}
        if s in ("M", "X"):
            res["sliding_fresh"] = sliding_fresh(recs, alphas)
            if stored and s in stored:
                res["sliding_stored"] = {str(a): {k: stored[s]["rolling"]["14"][str(a)][k]
                                                  for k in ("cert_rate", "risk_times_cert_mean", "hit_rate_certified")}
                                         for a in alphas}
        out["settings"][s] = res
    out["n_configs_total"] = int(sum(v["n_configs"] for v in out["settings"].values()))
    out["n_bounded_chained_total"] = int(sum(v["n_bounded_chained"] for v in out["settings"].values()))
    out["n_bounded_independent_total"] = int(sum(v["n_bounded_independent"] for v in out["settings"].values()))
    path = os.path.join(d, "ANALYSIS_chained.json")
    json.dump(out, open(path, "w"), indent=1)
    for s, v in out["settings"].items():
        print(f"=== {s} seeds {v['seeds']} weeks {v['week_starts']} mech-identical {v['mechanics_identical_all']} "
              f"bounded chained {v['n_bounded_chained']}/{v['n_configs']} independent {v['n_bounded_independent']}/{v['n_configs']}")
        for a, p in v["per_alpha"].items():
            c, i, df = p["ch"], p["ind"], p["diff"]
            print(f"  a={a:<5} cert {p['cert_rate']:.2f} sw {p['switch_share']:.2f} | E[L1c] ind {i['risk_times_cert_mean']:.3f} ch {c['risk_times_cert_mean']:.3f}"
                  f" | hit ind {i['hit_rate']} ch {c['hit_rate']} | cond ind {i['risk_cond']} ch {c['risk_cond']}"
                  f" | dep ind {i['deployed_mean']:.3f} ch {c['deployed_mean']:.3f} | cost ind {i['cost_cert']} ch {c['cost_cert']}"
                  f" | diff mean {df['risk_mean']:+.4f} abs {df['risk_mean_abs']:.4f} max {df['risk_max_abs']:.4f}"
                  f" day1 {df['day1_mean_abs']:.4f} rest {df['rest_mean_abs']:.4f} flips {df['hit_flip_rate_cert']}")
        if "sliding_stored" in v:
            for a in v["per_alpha"]:
                print(f"  sliding a={a}: fresh {v['sliding_fresh'][a]} stored {v['sliding_stored'][a]}")
    print("bounded chained", out["n_bounded_chained_total"], "/", out["n_configs_total"])
    print("SAVED", path)


if __name__ == "__main__":
    main()
