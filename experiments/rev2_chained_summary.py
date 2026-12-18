"""Summary of the second-revision realised-state sweeps (rev2_chained_pb.py outputs r2_*.json). No simulation.

Per (setting, configuration tag, alpha), over the deployment weeks of the ten seeds, the metrics of
rev1_chained_split_pb_summary.pooled (same definitions), plus:

  R_bound_est    district: mean over weeks of district risk x district certificate; pb_split: max over buildings of the
                 mean of building risk x building certificate (bR_bound_max, the quantity the per-building CRC bounds)
  R_dep_est      = risk_all: mean district risk over all weeks, fallback in the abstained weeks (eq. S-rdep)
  fallback       share of building-weeks that ran the fallback and their mean risk
  twin error     ARX twin only: per building-week, the twin's replay of the deployed member over the deployment week
                 minus the plant's realised loss of that member over the same days; mean, mean absolute, and the share
                 of building-weeks with twin loss <= alpha < plant loss (the twin certified as safe what was not);
                 the twin's 24-h open-loop RMSE (deg C), mean over buildings and seeds
  common weeks   for the 14 + 14 split (tags pb14_*), the same metrics restricted to the deployment weeks starting on
                 day 28 or later, and for the 7 + 7 split restricted to the same weeks, so the two are compared on
                 identical days

Inputs: rev2 output dir (r2_*.json), rev1 pb raw dir (cspb_*.json, 7 + 7 split at alpha 0.2 for the common-week
comparison). Output JSON; prints one line per configuration.

Run: python experiments/rev2_chained_summary.py <rev2_dir> <rev1_pb_raw_dir> <out_json>
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from rev1_chained_split_pb_summary import week_rows, pooled  # noqa: E402

EPS = 1e-12


def rows_of(rec):
    run = rec["run"]
    names = sorted(run["daily"])
    if run["mode"] == "district":
        pw = [({n: w["deployed"][n] for n in names}, {n: w["certified"] for n in names}, None) for w in run["weeks"]]
    else:
        pw = [(w["deployed"], w["certified"], w["m_hat"]) for w in run["weeks"]]
    rows = week_rows(run, pw)
    for x, w in zip(rows, run["weeks"]):
        x["dist_cert"] = bool(w["certified"]) if run["mode"] == "district" else all(w["certified"].values())
        if "twin_replay_deployed" in w:
            x["twin"] = w["twin_replay_deployed"]
            x["plant"] = w["plant_loss_deployed"]
    return rows


def extra(per_seed, alpha, mode, rmse):
    allrows = [x for sd in sorted(per_seed) for x in per_seed[sd]]
    e = {}
    if mode == "district":
        e["R_bound_est"] = float(np.mean([x["risk"] * x["dist_cert"] for x in allrows]))
    names = sorted(allrows[0]["brisk"])
    if "twin" in allrows[0]:
        d = np.array([x["twin"][n] - x["plant"][n] for x in allrows for n in names])
        miss = np.mean([x["twin"][n] <= alpha + EPS < x["plant"][n] for x in allrows for n in names])
        e["twin_err_mean"], e["twin_err_mae"], e["twin_false_safe"] = float(d.mean()), float(np.abs(d).mean()), float(miss)
        e["twin_open_loop_rmse"] = float(np.mean(rmse))
    return e


def main():
    d, pb1_d, out_f = sys.argv[1:4]
    groups, rmse, mech_ok, n_files = {}, {}, 0, 0
    for f in sorted(glob.glob(os.path.join(d, "r2_*.json"))):
        if "smoke" in f:
            continue
        rec = json.load(open(f))
        c = rec["config"]
        if c.get("days"):
            raise RuntimeError(f"{f}: truncated run")
        if c["twin"] == "exact":
            mc = rec.get("mechanics_check")
            if not mc or any(v["max_abs_diff"] != 0.0 for v in mc.values()):
                raise RuntimeError(f"{f}: mechanics check missing or failed: {mc}")
            mech_ok += 1
        key = (rec["setting"], c["tag"], f"{c['alpha']:.2f}", rec["run"]["mode"])
        if rec["seed"] in groups.get(key, {}):
            raise RuntimeError(f"duplicate seed {rec['seed']} for {key}")
        groups.setdefault(key, {})[rec["seed"]] = rows_of(rec)
        if "arx_open_loop_rmse" in rec:
            rmse.setdefault(key, []).extend(v["rmse"] for v in rec["arx_open_loop_rmse"].values())
        n_files += 1
    # first-revision 7 + 7 per-building runs at alpha 0.2 (for the common-week comparison with pb14_*)
    rev1 = {}
    for f in sorted(glob.glob(os.path.join(pb1_d, "cspb_*_pb_split_*_a0.20.json"))):
        m = re.fullmatch(r"cspb_([MT])_seed(\d+)_pb_split_(\w+)_a0\.20\.json", os.path.basename(f))
        rec = json.load(open(f))
        run = rec["runs"]["0.2"]
        pw = [(w["deployed"], w["certified"], w["m_hat"]) for w in run["weeks"]]
        rows = week_rows(run, pw)
        for x in rows:
            x["dist_cert"] = all(x["cert"].values())
        rev1.setdefault((m.group(1), f"pb_{m.group(3)}", "0.20", "pb_split"), {})[int(m.group(2))] = rows
    out = {"n_files": n_files, "mechanics_check_passed_files": mech_ok, "results": {}, "common_weeks": {}}
    for key, per_seed in sorted(groups.items()):
        S, tag, a, mode = key
        if len(per_seed) != 10:
            print(f"incomplete: {key} {len(per_seed)} seeds", flush=True)
            continue
        e = pooled(per_seed, float(a))
        e["point"].update(extra(per_seed, float(a), mode, rmse.get(key, [])))
        e["point"]["R_dep_est"] = e["point"]["risk_all"]
        out["results"]["|".join(key)] = e
        p = e["point"]
        print(f"{S} {tag:22s} a={a} {mode:8s} Rdep {p['risk_all']:.3f} Rb {p.get('R_bound_est', p['bR_bound_max']):.3f} "
              f"cert {p['cert_rate']:.2f} bcert {p['bcert_rate']:.2f} bhit {p['bhit_all']:.2f} "
              f"worst {p['worst_bldg_longrun']:.3f} cost {p['cost_all']:.3f} fb {p['b_fallback_rate']:.2f}/"
              f"{p.get('b_fallback_risk', float('nan')):.3f}"
              + (f" twinMAE {p['twin_err_mae']:.3f} falsesafe {p['twin_false_safe']:.3f} rmse {p['twin_open_loop_rmse']:.2f}"
                 if "twin_err_mae" in p else ""), flush=True)
    # common weeks: 14 + 14 against 7 + 7 on the weeks starting on day >= 28
    for key, per_seed in sorted(groups.items()):
        S, tag, a, mode = key
        if not tag.startswith("pb14_") or len(per_seed) != 10:
            continue
        base_key = (S, "pb_" + tag[len("pb14_"):], a, mode)
        base = groups.get(base_key) or rev1.get(base_key)
        if base is None or len(base) != 10:
            print(f"no 7 + 7 comparison for {key}", flush=True)
            continue
        for name, src in (("w14_14", per_seed), ("w7_7", base)):
            sub = {sd: [x for x in rows if x["start"] >= 28] for sd, rows in src.items()}
            out["common_weeks"].setdefault("|".join(key), {})[name] = pooled(sub, float(a))["point"]
        c = out["common_weeks"]["|".join(key)]
        print(f"common weeks {S} {tag} a={a}: 14+14 risk {c['w14_14']['risk_all']:.3f} worst "
              f"{c['w14_14']['worst_bldg_longrun']:.3f} bcert {c['w14_14']['bcert_rate']:.2f} | 7+7 risk "
              f"{c['w7_7']['risk_all']:.3f} worst {c['w7_7']['worst_bldg_longrun']:.3f} bcert {c['w7_7']['bcert_rate']:.2f}",
              flush=True)
    json.dump(out, open(out_f, "w"), indent=1)
    print("files", n_files, "mechanics checks passed", mech_ok, "written", out_f)


if __name__ == "__main__":
    main()
