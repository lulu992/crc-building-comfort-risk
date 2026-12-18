"""Summary of the realised-state per-building split fallback with the Chronos-2 anchor source
(rev1_chained_split_pb_chronos.py), next to the same method with the ridge-driven sources (rev1_chained_split_pb.py).
No simulation. Metrics as rev1_chained_split_pb_summary.py (pooled over 10 seeds x 6 deployment weeks, 95% t-intervals
over seeds), plus each building's long-run risk (mean over seeds and weeks of its weekly risk), hit rate and certification rate.

Run: python experiments/rev1_chained_split_pb_chronos_summary.py <pb_dir> <pb_chronos_dir> <out_json>
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from rev1_chained_split_pb_summary import week_rows, pooled, ALPHAS  # noqa: E402

SOURCES = ("ideal", "est", "chronos")


def load(dirs):
    groups = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "cspb_*.json"))):
            if "smoke" in f:
                continue
            rec = json.load(open(f))
            if rec["anchor"] not in SOURCES:
                continue
            mc = rec.get("mechanics_check")
            if rec.get("days") or not mc or any(v["max_abs_diff"] != 0.0 for v in mc.values()):
                raise RuntimeError(f"{f}: truncated run or mechanics check missing/failed: {mc}")
            for a, run in rec["runs"].items():
                pw = [(w["deployed"], w["certified"], w["m_hat"]) for w in run["weeks"]]
                rows = week_rows(run, pw)
                groups.setdefault((rec["setting"], rec["anchor"]), {}).setdefault(a, {})[rec["seed"]] = rows
    return groups


def main():
    pb_d, ch_d, out_f = sys.argv[1:4]
    groups = load([pb_d, ch_d])
    out = {"results": {}, "per_building": {}}
    for (S, src), per_a in sorted(groups.items()):
        for a, per_seed in sorted(per_a.items()):
            if len(per_seed) != 10:
                raise RuntimeError(f"{S} {src} a={a}: {len(per_seed)} seeds")
            out["results"].setdefault(f"{S}|{src}|pb_split", {})[a] = pooled(per_seed, float(a))
            allrows = [x for sd in sorted(per_seed) for x in per_seed[sd]]
            names = sorted(allrows[0]["brisk"])
            out["per_building"].setdefault(f"{S}|{src}", {})[a] = {
                n: {"risk_longrun": float(np.mean([x["brisk"][n] for x in allrows])),
                    "cert_rate": float(np.mean([x["cert"][n] for x in allrows])),
                    "hit": float(np.mean([x["brisk"][n] <= float(a) + 1e-12 for x in allrows]))} for n in names}
    json.dump(out, open(out_f, "w"), indent=1)
    for S in ("M", "T"):
        for a in ALPHAS:
            for src in SOURCES:
                e = out["results"].get(f"{S}|{src}|pb_split", {}).get(a)
                if e is None:
                    continue
                p, ci = e["point"], e["seed_t95"]
                print(f"{S} a={a} {src:8s} risk {p['risk_all']:.3f} {np.round(ci['risk_all'], 3)} cost {p['cost_all']:.3f} "
                      f"bcert {p['bcert_rate']:.2f} bhit {p['bhit_all']:.2f} worstLR {p['worst_bldg_longrun']:.3f} "
                      f"bRb_max {p['bR_bound_max']:.3f}")
    print("written", out_f)


if __name__ == "__main__":
    main()
