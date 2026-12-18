"""Summary of the realised-state chained runs with the per-building split-calibrated fallback (rev1_chained_split_pb.py),
compared with the district-level realised-state runs (rev1_chained.py baseline for ideal / est, rev1_chained_split.py
baseline for est085 / est115, rev1_chained_split.py split_fb). No simulation. Deployment losses measured on the plant.

Per setting, anchor source, method and alpha in {0.2, 0.3}, over the deployment weeks of all seeds (6 disjoint weeks per
seed; seeds are independent training runs sharing the same weather):

  district  cert_rate (district certificate; for pb_split: every building certified), risk_all (mean building-day loss
            of the deployment week), cost_all (district cost ratio sum cost / sum cost_ref over the week), dist_hit_all
            (share of weeks with district risk <= alpha), worst_week_mean (mean over weeks of the worst building's
            weekly risk), worst_exceed_all (share of weeks with some building above alpha), fallback share
  building  bcert_rate (share of building-weeks certified; district methods: the district certificate), bhit_all
            (share of building-weeks with building risk <= alpha), bhit_cert (same among certified building-weeks),
            bR_bound_max (max over buildings of the mean over seeds x weeks of risk x certified), worst_bldg_longrun
            (per seed the max over buildings of the building's mean weekly risk, then the mean over seeds), per-building
            certification rates, building-week fallback share and risk, m_hat distribution over building-weeks
  intervals 95% t-intervals over the 10 seeds of per-seed values (risk_all, cost_all, bhit_all, worst_bldg_longrun,
            bcert_rate); they reflect training-seed variation only (the 6 weeks are common to all seeds)

Run: python experiments/rev1_chained_split_pb_summary.py <rev1_dir> <chained_split_dir> <pb_dir> <out_json>
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
from rev1_analyze import tci  # noqa: E402

EPS = 1e-12
MS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
ALPHAS = ("0.2", "0.3")
SOURCES = ("ideal", "est", "est085", "est115")
T_KEYS = ("risk_all", "cost_all", "bhit_all", "worst_bldg_longrun", "bcert_rate", "worst_exceed_all")


def week_rows(run, per_week):
    """per_week: list over weeks of (deployed: {b: name}, certified: {b: bool}, m_hat: {b: m} or None)."""
    r = {"runs": {"E": {"x": run}}}
    names = sorted(run["daily"])
    rows = []
    for w, (dep, cert, mh) in zip(run["weeks"], per_week):
        s = w["start"]
        LB = ar.losses(r, "E", "x", s, s + ar.HORIZON)              # (B, 7), buildings in sorted order
        brisk = LB.mean(1)
        rows.append({"start": s, "risk": float(LB.mean()), "cost": ar.cost_ratio(r, "E", "x", s, s + ar.HORIZON),
                     "brisk": {n: float(x) for n, x in zip(names, brisk)}, "dep": dep, "cert": cert, "m_hat": mh})
    return rows


def seed_metrics(rows, alpha):
    names = sorted(rows[0]["brisk"])
    bw = [(n, x["brisk"][n], x["cert"][n], x["dep"][n]) for x in rows for n in names]
    m = {"risk_all": float(np.mean([x["risk"] for x in rows])), "cost_all": float(np.mean([x["cost"] for x in rows])),
         "cert_rate": float(np.mean([all(x["cert"].values()) for x in rows])),
         "dist_hit_all": float(np.mean([x["risk"] <= alpha + EPS for x in rows])),
         "worst_week_mean": float(np.mean([max(x["brisk"].values()) for x in rows])),
         "worst_exceed_all": float(np.mean([max(x["brisk"].values()) > alpha + EPS for x in rows])),
         "fallback_rate_district": float(np.mean([all(d == "lam10" or d.startswith("m") for d in x["dep"].values())
                                                  for x in rows])),
         "bcert_rate": float(np.mean([c for _, _, c, _ in bw])),
         "bhit_all": float(np.mean([r <= alpha + EPS for _, r, _, _ in bw])),
         "worst_bldg_longrun": float(max(np.mean([x["brisk"][n] for x in rows]) for n in names))}
    cr = [r for _, r, c, _ in bw if c]
    if cr:
        m["bhit_cert"] = float(np.mean([r <= alpha + EPS for r in cr]))
    return m


def pooled(per_seed, alpha):
    allrows = [x for sd in sorted(per_seed) for x in per_seed[sd]]
    names = sorted(allrows[0]["brisk"])
    seedm = {sd: seed_metrics(per_seed[sd], alpha) for sd in sorted(per_seed)}
    p = seed_metrics(allrows, alpha)
    p["worst_bldg_longrun"] = float(np.mean([v["worst_bldg_longrun"] for v in seedm.values()]))
    p["worst_bldg_longrun_pooled"] = float(max(np.mean([x["brisk"][n] for x in allrows]) for n in names))
    p["bR_bound_max"] = float(max(np.mean([x["brisk"][n] * x["cert"][n] for x in allrows]) for n in names))
    p["bcert_per_building"] = {n: float(np.mean([x["cert"][n] for x in allrows])) for n in names}
    fb = [(x["brisk"][n]) for x in allrows for n in names if x["dep"][n] == "lam10" or x["dep"][n].startswith("m")]
    p["b_fallback_rate"] = len(fb) / (len(allrows) * len(names))
    if fb:
        p["b_fallback_risk"] = float(np.mean(fb))
    mh = [x["m_hat"][n] for x in allrows if x["m_hat"] is not None for n in names]
    if mh:
        p["m_hat_dist"] = {f"{q:.1f}": float(np.mean([v == q for v in mh])) for q in MS}
    p["n_weeks"] = len(allrows); p["n_buildings"] = len(names)
    return {"n_seeds": len(per_seed), "seeds": sorted(per_seed), "point": p,
            "seed_t95": {k: tci([v[k] for v in seedm.values()]) for k in T_KEYS}}


def main():
    d, cs_d, pb_d, out_f = sys.argv[1:5]
    groups, mech, walls = {}, {}, {}

    def add(S, anc, method, a, seed, rows):
        groups.setdefault((S, anc, method), {}).setdefault(a, {})[seed] = rows

    # per-building split (this experiment)
    for f in sorted(glob.glob(os.path.join(pb_d, "cspb_*.json"))):
        if "smoke" in f:
            continue
        rec = json.load(open(f))
        mc = rec.get("mechanics_check")
        if rec.get("days") or not mc or any(v["max_abs_diff"] != 0.0 for v in mc.values()):
            raise RuntimeError(f"{f}: truncated run or mechanics check missing/failed: {mc}")
        mech[os.path.basename(f)] = True
        walls.setdefault(f"{rec['setting']}|pb_split", []).append(rec["wall_seconds"])
        for a, run in rec["runs"].items():
            pw = [(w["deployed"], w["certified"], w["m_hat"]) for w in run["weeks"]]
            add(rec["setting"], rec["anchor"], "pb_split", a, rec["seed"], week_rows(run, pw))
    # district split_fb and baseline (est085, est115) of rev1_chained_split.py
    for f in sorted(glob.glob(os.path.join(cs_d, "cs_*.json"))):
        if "smoke" in f:
            continue
        rec = json.load(open(f))
        if rec["mode"] == "baseline" and rec["anchor"] in ("ideal", "est"):
            continue
        method = "district_split_fb" if rec["mode"] == "split_fb" else "district_baseline"
        for a, run in rec["runs"].items():
            if a not in ALPHAS:
                continue
            names = sorted(run["daily"])
            pw = [({n: w["deployed"] for n in names}, {n: w["certified"] for n in names},
                   ({n: w["m_hat"] for n in names} if "m_hat" in w else None)) for w in run["weeks"]]
            add(rec["setting"], rec["anchor"], method, a, rec["seed"], week_rows(run, pw))
    # district baseline for ideal / est: rev1_chained.py
    for f in sorted(glob.glob(os.path.join(d, "chained", "rs_*_sac_exact_*_a*.json"))):
        m = re.fullmatch(r"rs_([MT])_seed(\d+)_sac_exact_(ideal|est)_a([\d.]+)\.json", os.path.basename(f))
        if not m:
            continue
        rec = json.load(open(f))
        for a, run in rec["runs"].items():
            if a not in ALPHAS:
                continue
            names = sorted(run["daily"])
            pw = [({n: f"lam{run['day_member'][w['start']]}" for n in names}, {n: w["certified"] for n in names}, None)
                  for w in run["weeks"]]
            add(m.group(1), m.group(3), "district_baseline", a, int(m.group(2)), week_rows(run, pw))

    out = {"mechanics_check_passed_files": len(mech),
           "wall_seconds_mean": {k: float(np.mean(v)) for k, v in walls.items()},
           "wall_seconds_max": {k: float(np.max(v)) for k, v in walls.items()},
           "feasibility_pb": {a: {"n": 7, "min_floor": 1 / 8, "max_admissible_mean_loss": (float(a) * 8 - 1) / 7}
                              for a in ALPHAS},
           "results": {}}
    for (S, anc, method), per_a in sorted(groups.items()):
        for a, per_seed in sorted(per_a.items()):
            if len(per_seed) != 10:
                raise RuntimeError(f"{S} {anc} {method} a={a}: {len(per_seed)} seeds")
            out["results"].setdefault(f"{S}|{anc}|{method}", {})[a] = pooled(per_seed, float(a))
    json.dump(out, open(out_f, "w"), indent=1)
    print("mechanics checks passed:", len(mech), "files; wall", out["wall_seconds_mean"])
    for S in ("M", "T"):
        for anc in SOURCES:
            for a in ALPHAS:
                for method in ("district_baseline", "district_split_fb", "pb_split"):
                    e = out["results"].get(f"{S}|{anc}|{method}", {}).get(a)
                    if e is None:
                        continue
                    p = e["point"]; ci = e["seed_t95"]
                    print(f"{S} {anc:6s} a={a} {method:17s} risk {p['risk_all']:.3f} {ci['risk_all']} cost {p['cost_all']:.3f} "
                          f"cert {p['cert_rate']:.2f} bcert {p['bcert_rate']:.2f} bhit {p['bhit_all']:.2f} "
                          f"worstLR {p['worst_bldg_longrun']:.3f} worst_exc {p['worst_exceed_all']:.2f} "
                          f"bfb {p['b_fallback_rate']:.2f}/{p.get('b_fallback_risk', float('nan')):.3f}")
    print("written", out_f)


if __name__ == "__main__":
    main()
