"""Option B analysis: SAC trained and deployed with the CityLearn observation correction (src/obs_fix.py) against the
original SAC, counterfactual protocol. No simulation.

Inputs
  new_dir   counterfactual group files of the corrected SAC (rev2_obsfix_counterfactual.py: lam, est, est085, est115),
            under <new_dir>/counterfactual/
  old_dir   the rev1 directory (<old_dir>/counterfactual/ with the original SAC's files)
  ladder    rev1 anchor-only gain runs (rev1_ladder.py), shared: the anchor does not read observations
Checks (exit on failure): every new file carries the obs_fix record; ten seeds per setting; the anchor member lam10 (and
est*_lam10) of every seed is identical day by day to the original one (the correction only changes what the SAC sees).

Per setting, anchor source and alpha in {0.1, 0.2, 0.3}, for the corrected (new) and the original (old) SAC, with the
windows and rules of rev1_perbuilding_analyze (district CRC, district split, per-building CRC, per-building split
fallback): the metrics of rev1_perbuilding_analyze.metrics, plus paired differences new - old of risk_all, cost_all,
worst_bldg_longrun and bhit_all with the two-stage block bootstrap of that script (same draws for new and old).
SAC alone (lam0 run in every week): mean district risk and cost over the same deployment weeks, new and old.

Run: python experiments/rev2_obsfix_analyze.py <new_dir> <old_dir> <ladder_dir> <out_json>
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
import rev1_perbuilding_analyze as pba  # noqa: E402
from rev1_ladder_analyze import load_cf, load_ladder, PREFIX, SOURCES  # noqa: E402

ALPHAS = (0.10, 0.20, 0.30)
PAIR = ("risk_all", "cost_all", "worst_bldg_longrun", "bhit_all", "worst_week_mean")
KEYS = ("cert", "bcert", "brisk", "bcost", "bcost0")


def stack(per_seed, v, a):
    return {k: np.stack([ps[0][v][a][k] for ps in per_seed]) for k in KEYS}


def paired(Anew, Aold, alpha, rng, n_blocks=6, block=7):
    S, nW = Anew["cert"].shape
    if nW != n_blocks * block or Aold["cert"].shape != (S, nW):
        raise ValueError((nW, Aold["cert"].shape))
    d = {k: [] for k in PAIR}
    for _ in range(ro.N_BOOT):
        ss = rng.integers(0, S, size=S)
        bb = rng.integers(0, n_blocks, size=n_blocks)
        ww = np.asarray([b * block + t for b in bb for t in range(block)])
        mn, mo = pba.metrics(Anew, alpha, ss, ww), pba.metrics(Aold, alpha, ss, ww)
        for k in PAIR:
            d[k].append(mn[k] - mo[k])
    pn, po = pba.metrics(Anew, alpha), pba.metrics(Aold, alpha)
    return {k: {"point": pn[k] - po[k], "boot95": [float(np.quantile(d[k], 0.025)), float(np.quantile(d[k], 0.975))]}
            for k in PAIR}


def alone(cf, src, starts):
    r = {"runs": cf["runs"]}
    key = f"{PREFIX[src]}lam0"
    rows = [ro.week_stats(r, key, s) for s in starts]
    return float(np.mean([x[0] for x in rows])), float(np.mean([x[2] for x in rows]))


def main():
    new_d, old_d, lad_d, out_f = sys.argv[1:5]
    files = sorted(glob.glob(os.path.join(new_d, "counterfactual", "cf_*.json")))
    tags = set()
    for f in files:
        tag = json.load(open(f)).get("obs_fix")
        if not tag:
            raise RuntimeError(f"{f}: counterfactual file without the obs_fix record")
        tags.add(tuple(tag))
    if len(tags) != 1:
        raise RuntimeError(f"different obs_fix key lists among the new files: {tags}")
    for f in sorted(glob.glob(os.path.join(old_d, "counterfactual", "cf_*.json"))):
        if json.load(open(f)).get("obs_fix"):
            raise RuntimeError(f"{f}: an original-SAC file carries an obs_fix record")
    new, old, lads = load_cf(new_d), load_cf(old_d), load_ladder(lad_d)
    rng = np.random.default_rng(20261202)
    res = {"alphas": list(ALPHAS), "n_boot": ro.N_BOOT, "rng_seed": 20261202, "obs_fix_keys": None, "settings": {}}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in new if s == S)
        if len(seeds) != 10:
            raise RuntimeError(f"{S}: {len(seeds)} corrected seeds")
        res["obs_fix_keys"] = list(next(iter(tags)))
        Cn = [new[(S, sd)] for sd in seeds]; Co = [old[(S, sd)] for sd in seeds]; L = [lads[(S, sd)] for sd in seeds]
        D = ar.n_days(Cn[0], "E")
        starts = list(range(0, D - ro.W - ro.H + 1))
        o = {"seeds": seeds, "n_windows": len(starts), "sources": {}}
        for src in SOURCES:
            k10 = f"{PREFIX[src]}lam10"
            for sd, a, b in zip(seeds, Cn, Co):
                if a["runs"]["E"][k10]["daily"] != b["runs"]["E"][k10]["daily"]:
                    raise RuntimeError(f"{S} seed {sd} {src}: anchor member differs from the original")
            psn = [pba.seed_arrays(c, l, src, starts) for c, l in zip(Cn, L)]
            pso = [pba.seed_arrays(c, l, src, starts) for c, l in zip(Co, L)]
            so = {"sac_alone": {"new": [alone(c, src, starts) for c in Cn], "old": [alone(c, src, starts) for c in Co]},
                  "variants": {}}
            for name in ("new", "old"):
                x = so["sac_alone"][name]
                so["sac_alone"][name] = {"risk": float(np.mean([r for r, _ in x])), "cost": float(np.mean([c for _, c in x]))}
            for a in ALPHAS:
                for v in ("district", "pb_split"):
                    An, Ao = stack(psn, v, a), stack(pso, v, a)
                    so["variants"].setdefault(v, {})[str(a)] = {
                        "new": pba.metrics(An, a), "old": pba.metrics(Ao, a),
                        "new_minus_old": paired(An, Ao, a, rng)}
            o["sources"][src] = so
            e = so["variants"]["district"]["0.2"]; f = so["variants"]["pb_split"]["0.2"]
            print(f"{S} {src}: alone new {so['sac_alone']['new']} old {so['sac_alone']['old']} | district a=0.2 new "
                  f"risk {e['new']['risk_all']:.3f} cost {e['new']['cost_all']:.3f} cert {e['new']['cert_rate']:.2f} / old "
                  f"{e['old']['risk_all']:.3f} {e['old']['cost_all']:.3f} | pb a=0.2 new risk {f['new']['risk_all']:.3f} "
                  f"cost {f['new']['cost_all']:.3f} worst {f['new']['worst_bldg_longrun']:.3f} / old "
                  f"{f['old']['risk_all']:.3f} {f['old']['cost_all']:.3f} {f['old']['worst_bldg_longrun']:.3f}", flush=True)
        res["settings"][S] = o
    json.dump(res, open(out_f, "w"), indent=1)
    print("written", out_f)


if __name__ == "__main__":
    main()
