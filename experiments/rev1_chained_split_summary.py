"""Summary of the realised-state chained runs of rev1_chained_split.py (no simulation), in the format of
rev1_analyze.analyse_chained: per setting, anchor source, rule and target alpha, over the deployment weeks of all seeds
(weeks are disjoint within a seed; seeds are independent training runs): certification rate, R_bound estimate, mean
risk of certified weeks, weekly hit rate, risk and cost over all weeks, worst-building exceedance, fallback share and
risk (weeks deploying the anchor lam10 or the anchor-only m_hat, certified or not), m_hat distribution, 95% t-intervals
over seeds. Deployment losses are measured on the plant.

Rules: baseline (14-day CRC, family lam0..lam10). For the ideal and est (scale 1) anchors the baseline is the existing
rev1_chained.py output (rs_<S>_seed<n>_sac_exact_<anchor>_a<alpha>.json); for est085 / est115 it is the baseline mode
of rev1_chained_split.py. split_fb as in rev1_chained_split.py. Check: the baseline mode of rev1_chained_split.py for
the est anchor at alpha 0.2 must reproduce the rev1_chained.py run day by day (deployed members, selections and comfort
counts identical; cost series to 1e-6 relative).

Run: python experiments/rev1_chained_split_summary.py <rev1_dir> <chained_split_dir> <out_json>
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
from rev1_analyze import tci  # noqa: E402

MS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
SOURCES = ("ideal", "est", "est085", "est115")
T_KEYS = ("cert_rate", "R_bound_est", "R_cert", "hit", "cost_cert", "risk_all", "cost_all", "worst_exceed",
          "fallback_risk")


def rows_of(run, deployed_names, m_hats):
    r = {"runs": {"E": {"x": run}}}
    rows = []
    for w, dep, mh in zip(run["weeks"], deployed_names, m_hats):
        s = w["start"]
        LB = ar.losses(r, "E", "x", s, s + ar.HORIZON)
        rows.append({"cert": w["certified"], "risk": float(LB.mean()), "worst": float(LB.mean(1).max()),
                     "cost": ar.cost_ratio(r, "E", "x", s, s + ar.HORIZON), "deployed": dep,
                     "fallback": dep == "lam10" or dep.startswith("m"), "m_hat": mh, "start": s})
    return rows


def week_metrics(rows, alpha):
    m = ro.metrics(rows, alpha)
    m["n_weeks"] = len(rows)
    fb = [x for x in rows if x["fallback"]]
    m["fallback_rate"] = len(fb) / len(rows)
    if fb:
        m["fallback_risk"] = float(np.mean([x["risk"] for x in fb]))
    sel = {}
    for x in rows:
        k = x["deployed"] + ("" if x["cert"] else " (abstain)")
        sel[k] = sel.get(k, 0) + 1
    m["deployed"] = {k: v / len(rows) for k, v in sorted(sel.items(), key=lambda kv: -kv[1])}
    mh = [x["m_hat"] for x in rows if x["m_hat"] is not None]
    if mh:
        m["m_hat_dist"] = {f"{q:.1f}": float(np.mean([v == q for v in mh])) for q in MS}
    return m


def main():
    d, cs_d, out_f = sys.argv[1:4]
    groups, walls, mech = {}, {}, []
    cs = {}
    for f in sorted(glob.glob(os.path.join(cs_d, "cs_*.json"))):
        if "smoke" in f:
            continue
        rec = json.load(open(f))
        if rec.get("days"):
            raise RuntimeError(f"{f}: truncated run")
        mc = rec.get("mechanics_check")
        if not mc or any(v["max_abs_diff"] != 0.0 for v in mc.values()):
            raise RuntimeError(f"{f}: mechanics check missing or failed: {mc}")
        mech.append(os.path.basename(f))
        for a, run in rec["runs"].items():
            key = (rec["setting"], rec["anchor"], rec["mode"])
            cs[(rec["setting"], rec["seed"], rec["anchor"], rec["mode"], a)] = run
            if rec["mode"] == "baseline" and rec["anchor"] in ("ideal", "est"):
                continue                                         # reproduction check only (rev1_chained is used)
            dep = [w["deployed"] for w in run["weeks"]]
            mh = [w.get("m_hat") for w in run["weeks"]]
            groups.setdefault(key, {}).setdefault(a, {})[rec["seed"]] = rows_of(run, dep, mh)
            walls.setdefault((rec["setting"], rec["mode"]), []).append(rec["wall_seconds"])
    # existing rev1_chained baselines for the ideal and est anchors
    repro = {}
    for f in sorted(glob.glob(os.path.join(d, "chained", "rs_*_sac_exact_*_a*.json"))):
        m = re.fullmatch(r"rs_([MT])_seed(\d+)_sac_exact_(ideal|est)_a([\d.]+)\.json", os.path.basename(f))
        if not m:
            continue
        S, seed, anc = m.group(1), int(m.group(2)), m.group(3)
        rec = json.load(open(f))
        if rec["mechanics_check"]["max_abs_diff"] != 0.0:
            raise RuntimeError(f)
        for a, run in rec["runs"].items():
            if a not in ("0.1", "0.2", "0.3"):
                continue
            dep = [f"lam{run['day_member'][w['start']]}" for w in run["weeks"]]
            groups.setdefault((S, anc, "baseline"), {}).setdefault(a, {})[seed] = rows_of(run, dep, [None] * len(dep))
            mine = cs.get((S, seed, anc, "baseline", a))
            if mine is not None:
                same_sched = [f"lam{k}" for k in run["day_member"]] == mine["day_member"]
                same_sel = [w["selected"] for w in run["weeks"]] == [w["selected"] for w in mine["weeks"]]
                same_comf = all(run["daily"][b][f] == mine["daily"][b][f] for b in run["daily"] for f in ("occ", "viol_occ"))
                rel = max(float(np.max(np.abs(np.subtract(run["daily"][b][f], mine["daily"][b][f]))
                                       / np.maximum(np.abs(run["daily"][b][f]), 1e-9)))
                          for b in run["daily"] for f in ("cost", "cost_ref"))
                repro[f"{S}_seed{seed}_{anc}_a{a}"] = {"same_schedule": same_sched, "same_selected": same_sel,
                                                       "same_comfort_counts": same_comf, "max_rel_cost_diff": rel,
                                                       "ok": same_sched and same_sel and same_comf and rel <= 1e-6}
    out = {"reproduction_of_rev1_chained": repro,
           "reproduction_all_ok": bool(repro) and all(v["ok"] for v in repro.values()),
           "reproduction_note": "schedule, selections and comfort counts must be identical; cost to 1e-6 relative "
                                "(floating-point noise of the cost series across nodes)",
           "mechanics_check_passed_files": len(mech),
           "wall_seconds_mean": {f"{s}|{m}": float(np.mean(v)) for (s, m), v in walls.items()},
           "wall_seconds_max": {f"{s}|{m}": float(np.max(v)) for (s, m), v in walls.items()},
           "results": {}}
    for (S, anc, mode), per_a in sorted(groups.items()):
        k = f"{S}|{anc}|{mode}"
        out["results"][k] = {}
        for a, per_seed in sorted(per_a.items(), key=lambda x: float(x[0])):
            al = float(a)
            allrows = [x for sd in sorted(per_seed) for x in per_seed[sd]]
            seedm = [week_metrics(per_seed[sd], al) for sd in sorted(per_seed)]
            out["results"][k][a] = {"n_seeds": len(per_seed), "seeds": sorted(per_seed),
                                    "point": week_metrics(allrows, al),
                                    "seed_t95": {q: tci([sm.get(q) for sm in seedm]) for q in T_KEYS}}
    json.dump(out, open(out_f, "w"), indent=1)
    print("reproduction of rev1_chained (baseline est, alpha 0.2):", out["reproduction_all_ok"], len(repro),
          "max rel cost diff", max(v["max_rel_cost_diff"] for v in repro.values()))
    print("mechanics checks passed:", len(mech), "files; wall mean", out["wall_seconds_mean"])
    for k, per_a in out["results"].items():
        for a, e in per_a.items():
            p = e["point"]; ci = e["seed_t95"]["risk_all"]
            print(f"{k:22s} a={a} n={e['n_seeds']} cert {p['cert_rate']:.2f} Rb {p['R_bound_est']:.3f} "
                  f"hit {p.get('hit', float('nan')):.2f} risk_all {p['risk_all']:.3f} {ci} cost_all {p['cost_all']:.3f} "
                  f"worst_exc {p.get('worst_exceed', float('nan')):.2f} fb {p['fallback_rate']:.2f}/"
                  f"{p.get('fallback_risk', float('nan')):.3f} mhat {p.get('m_hat_dist', '')}")
    print("written", out_f)


if __name__ == "__main__":
    main()
