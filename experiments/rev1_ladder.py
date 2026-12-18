"""Anchor-only rollouts at other gains (fallback ladder) for one setting and one seed.

For each anchor source (ideal load, June-fitted estimate scaled by 1 / 0.85 / 1.15 in July-August, as EST_SCALES of
rev1_counterfactual.py) the demand-following anchor is rolled out over July-August with gain m * g, where g is the
anchor gain chosen on June and stored in the counterfactual records (anchor_gain for the ideal source, anchor_gain_est
for the estimated ones) and m in MULTS. The run with m = 1.0 is the anchor itself; it is rolled out once per source and
must reproduce the counterfactual run lam10 / est_lam10 / est085_lam10 / est115_lam10 day by day (check written into
the output; a mismatch makes the script exit with an error after saving).

Records are those of rev1_counterfactual.py (daily occ / viol_occ / cost / cost_ref, kpis, seconds), plus per building
and day the occupied hours above (warm) and below (cold) the band, from the same arrays as daily().

Output keys of runs["E"]: <source>_m<m>, e.g. ideal_m1.3, est085_m0.7.

Run: python experiments/rev1_ladder.py --setting T --seed 0 --prep_dir ~/hcsg/rev1/prep \
       --cf_dir ~/hcsg/rev1/counterfactual --output_dir ~/hcsg/rev1/ladder [--sources est085] [--days 3]
     python experiments/rev1_ladder.py --merge --setting T --seed 0 --output_dir ~/hcsg/rev1/ladder
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

import rev1_common as rc
import rev1_tools as rt
from citylearn_env import rollout

EST_SCALES = {"est": 1.0, "est085": 0.85, "est115": 1.15}          # as rev1_counterfactual.EST_SCALES
SOURCES = ("ideal", "est", "est085", "est115")
MULTS = (0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.5)
CF_KEY = {"ideal": "lam10", "est": "est_lam10", "est085": "est085_lam10", "est115": "est115_lam10"}
CF_GROUP = {"ideal": "lam", "est": "est", "est085": "est085", "est115": "est115"}


def run_key(src, m):
    return f"{src}_m{m:.1f}"


def warm_cold(S, env):
    """Per building (sorted), per day: occupied hours with T - sp > band (warm) and sp - T > band (cold), on the same
    arrays and hours as the setting's daily()."""
    n_t = env.time_steps
    h0 = S.lead_in(env)
    out = {}
    for b in env.buildings:
        sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, float)[h0:n_t]
        occ = np.asarray(b.occupant_count, float)[h0:n_t] > 0
        band = np.asarray(b.comfort_band, float).reshape(-1)
        band = band[h0:n_t] if band.size >= n_t else np.full(n_t - h0, float(band[0]))
        T = np.asarray(b.indoor_dry_bulb_temperature, float)[h0:n_t]
        n = min(len(T), len(sp), len(occ))
        warm = ((T[:n] - sp[:n]) > band[:n]) & occ[:n]
        cold = ((sp[:n] - T[:n]) > band[:n]) & occ[:n]
        nd = n // 24
        out[b.name] = {"warm_occ": warm[:24 * nd].reshape(nd, 24).sum(1).astype(int).tolist(),
                       "cold_occ": cold[:24 * nd].reshape(nd, 24).sum(1).astype(int).tolist()}
    return out


def merge(args):
    recs = []
    for src in SOURCES:
        p = os.path.join(args.output_dir, f"ladder_{args.setting}_seed{args.seed}_{src}.json")
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        recs.append(json.load(open(p)))
    out = {k: recs[0][k] for k in ("setting", "seed", "eval", "mults", "git_commit", "days")}
    out["sources"], out["base_gain"], out["check_m1"], out["runs"] = [], {}, {}, {"E": {}}
    out["reference"] = recs[0]["reference"]
    for r in recs:
        for k in ("setting", "seed", "mults", "days"):
            if r[k] != out[k]:
                raise RuntimeError(f"{k} differs between source files")
        src = r["sources"][0]
        out["sources"].append(src)
        out["base_gain"][src] = r["base_gain"][src]
        out["check_m1"][src] = r["check_m1"][src]
        dup = set(out["runs"]["E"]) & set(r["runs"]["E"])
        if dup:
            raise RuntimeError(f"runs present twice: {sorted(dup)}")
        out["runs"]["E"].update(r["runs"]["E"])
    out["wall_seconds"] = sum(r["wall_seconds"] for r in recs)
    p = os.path.join(args.output_dir, f"ladder_{args.setting}_seed{args.seed}.json")
    json.dump(out, open(p, "w"))
    bad = [s for s, c in out["check_m1"].items() if not c["equal"]]
    print("MERGED", p, "check_m1:", {s: c["equal"] for s, c in out["check_m1"].items()}, flush=True)
    if bad:
        sys.exit(f"m=1.0 check failed for {bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--days", type=int, default=None, help="smoke test: truncate the evaluation period")
    ap.add_argument("--prep_dir")
    ap.add_argument("--cf_dir")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--mults", default=",".join(str(m) for m in MULTS))
    ap.add_argument("--merge", action="store_true", help="merge the per-source files of this (setting, seed)")
    args = ap.parse_args()
    if args.merge:
        return merge(args)
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    est = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))["estimator"]
    sources = [s for s in args.sources.split(",") if s]
    if any(s not in SOURCES for s in sources):
        raise ValueError(sources)
    mults = [float(m) for m in args.mults.split(",")]
    if 1.0 in mults:
        raise ValueError("m = 1.0 is always run (check against the counterfactual anchor); do not list it")

    # base gains and the anchor runs to reproduce, from the counterfactual records of this seed
    cf = {}
    for src in sources:
        p = os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_{CF_GROUP[src]}.json")
        cf[src] = json.load(open(p))
    gains = {}
    for src in sources:
        g = cf[src]["anchor_gain"] if src == "ideal" else cf[src]["anchor_gain_est"]
        for other in cf.values():                     # every group file of the seed carries both gains
            if (other["anchor_gain"] if src == "ideal" else other["anchor_gain_est"]) != g:
                raise RuntimeError("anchor gain differs between counterfactual group files")
        gains[src] = float(g)

    rec = {"setting": args.setting, "seed": args.seed, "eval": {"E": list(S.eval_period)}, "days": args.days,
           "mults": [1.0] + mults, "sources": sources, "base_gain": gains, "git_commit": rc.git_commit(),
           "cf_files": {s: os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_{CF_GROUP[s]}.json")
                        for s in sources},
           "runs": {"E": {}}, "check_m1": {}}
    runs = rec["runs"]["E"]
    t_all = time.time()
    env = None
    for src in sources:
        for m in [1.0] + mults:
            t0 = time.time()
            env = S.eval_env(args.seed)
            gain = gains[src] * m
            dem = None if src == "ideal" else rt.estimated_demand_source(est, env, EST_SCALES[src])
            rollout(env, S.anchor(env, gain, dem))
            r = S.record(env, t0)
            r["gain"] = gain
            r["warm_cold"] = warm_cold(S, env)
            for b, d in r["daily"].items():           # the split must add up to daily()'s violation count
                wc = r["warm_cold"][b]
                if [w + c for w, c in zip(wc["warm_occ"], wc["cold_occ"])] != d["viol_occ"]:
                    raise RuntimeError(f"warm + cold != viol_occ for {b}")
            runs[run_key(src, m)] = r
            print(f"[{args.setting} seed{args.seed}] {run_key(src, m)} gain {gain:.3f} "
                  f"({time.time() - t_all:.0f}s)", flush=True)
        # check: m = 1.0 equals the counterfactual anchor run of this source, day by day
        ref = cf[src]["runs"]["E"][CF_KEY[src]]["daily"]
        new = json.loads(json.dumps(runs[run_key(src, 1.0)]["daily"]))
        if args.days:                                 # smoke test: compare the recorded prefix only
            nd = len(next(iter(new.values()))["occ"])
            ref = {b: {k: v[:nd] for k, v in d.items()} for b, d in ref.items()}
        rec["check_m1"][src] = {"against": CF_KEY[src], "equal": new == ref, "prefix_only": bool(args.days)}
        print(f"[{args.setting} seed{args.seed}] check m=1.0 vs {CF_KEY[src]}: {new == ref}", flush=True)
    rec["reference"] = {"E": S.daily(env, reference=True)}
    rec["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_" + "-".join(sources) if len(sources) < len(SOURCES) else ""
    if args.days:
        suffix += f"_smoke{args.days}d"
    path = os.path.join(args.output_dir, f"ladder_{args.setting}_seed{args.seed}{suffix}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, f"wall {rec['wall_seconds']:.0f}s", flush=True)
    bad = [s for s, c in rec["check_m1"].items() if not c["equal"]]
    if bad:
        sys.exit(f"m=1.0 check failed for {bad}")


if __name__ == "__main__":
    main()
