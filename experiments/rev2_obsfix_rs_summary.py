"""Option B, realised state: per-building split fallback (exact twin, alpha 0.2) with the SAC trained and deployed with the
CityLearn observation correction (rev2_chained_pb.py --obs_fix, files r2_<S>_seed<k>_pb_<anchor>_a0.20_obsfix.json)
against the original SAC (first-revision runs cspb_<S>_seed<k>_pb_split_<anchor>_a0.20.json; rev2_chained_pb.py
reproduces them exactly). No simulation.

Per setting and anchor (ideal, est): the pooled metrics of rev1_chained_split_pb_summary.pooled for the corrected (new)
and the original (old) SAC over the same deployment weeks, and per-seed paired differences new - old of risk_all,
cost_all, bhit_all, worst_bldg_longrun, bcert_rate (mean over the ten seeds and the 95% t-interval over seeds; the
seeds pair the corrected and the original SAC of the same training seed).

Checks (exit on failure): every new file carries obs_fix = true and is a full run; exact-twin mechanics check present
and zero; ten seeds for every (setting, anchor), new and old; identical deployment-week starts for new and old.

Run: python experiments/rev2_obsfix_rs_summary.py <obsfix_chained_dir> <rev1_pb_raw_dir> <out_json> [settings, default MT]
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from rev1_analyze import tci  # noqa: E402
from rev1_chained_split_pb_summary import pooled, seed_metrics, week_rows  # noqa: E402
from rev2_chained_summary import rows_of  # noqa: E402

ALPHA = 0.2
ANCHORS = ("ideal", "est")
DIFF_KEYS = ("risk_all", "cost_all", "bhit_all", "worst_bldg_longrun", "bcert_rate")


def load_new(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "r2_*_obsfix.json"))):
        m = re.fullmatch(r"r2_([MT])_seed(\d+)_pb_(ideal|est)_a0\.20_obsfix\.json", os.path.basename(f))
        if not m:
            raise RuntimeError(f"unexpected file {f}")
        rec = json.load(open(f))
        c = rec["config"]
        if rec.get("obs_fix") is not True or not c.get("obs_fix"):
            raise RuntimeError(f"{f}: obs_fix record missing")
        if c.get("days"):
            raise RuntimeError(f"{f}: truncated run")
        if c["twin"] != "exact" or abs(c["alpha"] - ALPHA) > 1e-9 or c["mode"] != "pb_split":
            raise RuntimeError(f"{f}: unexpected config {c}")
        mc = rec.get("mechanics_check")
        if not mc or any(v["max_abs_diff"] != 0.0 for v in mc.values()):
            raise RuntimeError(f"{f}: mechanics check missing or failed: {mc}")
        key = (m.group(1), m.group(3))
        sd = int(m.group(2))
        if sd in out.get(key, {}):
            raise RuntimeError(f"duplicate seed {sd} for {key}")
        out.setdefault(key, {})[sd] = rows_of(rec)
    return out


def load_old(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "cspb_*_pb_split_*_a0.20.json"))):
        m = re.fullmatch(r"cspb_([MT])_seed(\d+)_pb_split_(ideal|est)_a0\.20\.json", os.path.basename(f))
        if not m:
            continue
        rec = json.load(open(f))
        if rec.get("obs_fix"):
            raise RuntimeError(f"{f}: an original-SAC file carries an obs_fix record")
        run = rec["runs"]["0.2"]
        pw = [(w["deployed"], w["certified"], w["m_hat"]) for w in run["weeks"]]
        out.setdefault((m.group(1), m.group(3)), {})[int(m.group(2))] = week_rows(run, pw)
    return out


def main():
    new_d, old_d, out_f = sys.argv[1:4]
    new, old = load_new(new_d), load_old(old_d)
    res = {"alpha": ALPHA, "results": {}}
    settings = sys.argv[4] if len(sys.argv) > 4 else "MT"
    res["settings"] = settings
    for S in settings:
        for an in ANCHORS:
            key = (S, an)
            n, o = new.get(key, {}), old.get(key, {})
            if sorted(n) != list(range(10)) or sorted(o) != list(range(10)):
                raise RuntimeError(f"{key}: seeds new {sorted(n)} old {sorted(o)}")
            for sd in range(10):
                if [x["start"] for x in n[sd]] != [x["start"] for x in o[sd]]:
                    raise RuntimeError(f"{key} seed {sd}: different deployment weeks")
            pn, po = pooled(n, ALPHA), pooled(o, ALPHA)
            sn = {sd: seed_metrics(n[sd], ALPHA) for sd in range(10)}
            so = {sd: seed_metrics(o[sd], ALPHA) for sd in range(10)}
            diff = {}
            for k in DIFF_KEYS:
                v = [sn[sd][k] - so[sd][k] for sd in range(10)]
                diff[k] = {"mean": float(np.mean(v)), "t95": tci(v)}
            res["results"][f"{S}|{an}"] = {"new": pn["point"], "old": po["point"], "new_minus_old": diff}
            p, q = pn["point"], po["point"]
            print(f"{S} {an:5s} Rdep {p['risk_all']:.3f}/{q['risk_all']:.3f} bRmax {p['bR_bound_max']:.3f}/"
                  f"{q['bR_bound_max']:.3f} worst {p['worst_bldg_longrun']:.3f}/{q['worst_bldg_longrun']:.3f} cost "
                  f"{p['cost_all']:.3f}/{q['cost_all']:.3f} bcert {p['bcert_rate']:.2f}/{q['bcert_rate']:.2f} | d risk "
                  f"{diff['risk_all']['mean']:+.4f} {diff['risk_all']['t95']} d cost {diff['cost_all']['mean']:+.4f} "
                  f"{diff['cost_all']['t95']}", flush=True)
    json.dump(res, open(out_f, "w"), indent=1)
    print("written", out_f)


if __name__ == "__main__":
    main()
