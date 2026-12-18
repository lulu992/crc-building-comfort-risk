"""Calibrated fallback ladder: offline rolling-protocol analysis (no simulation).

For each setting and anchor source (ideal, est, est085, est115) the family is the stored SAC blend
<prefix>lam0 .. <prefix>lam10 of rev1_counterfactual.py (lam10 = the anchor) followed by anchor-only members at gain
multiplier m (rev1_ladder.py) in a fixed order fixed before looking at the results:

  baseline   lam0 .. lam10                     (the Letter's family; abstention deploys the anchor)
  up         lam0 .. lam10, m = 1.1, 1.2, 1.3, 1.5
  two_sided  lam0 .. lam10, m = 1.1, 0.9, 1.2, 0.8, 1.3, 0.7, 1.5

Selection is the Letter's rule (CRC on the monotone upper envelope of the ordered family, ar.crc); when no member
passes, the last member of the family is deployed (abstention). 14-day calibration / 7-day deployment windows sliding
by one day, as rev1_offline.records. Reported per alpha: rev1_offline.metrics (cert_rate, R_bound_est, hit, risk_all,
cost_all, exceed_all, abstain_risk, ...), the fallback share and risk (weeks deploying the anchor or a ladder member,
certified or not), the ladder share, the selection frequency of every member, and block-bootstrap 95% intervals
(rev1_offline.block_boot, rng seed 20261119).

Also tabulated: every anchor-only controller (source x m, m = 0.7 .. 1.5) run in every deployment week: risk, worst
building, cost ratio, and the risk split into warm (above the band) and cold (below the band) hours.

Run: python experiments/rev1_ladder_analyze.py <rev1_dir> <ladder_dir> <out_json> [<ANALYSIS_R1.json for the baseline
     check>]   (counterfactual records in <rev1_dir>/counterfactual, ladder_<S>_seed<n>.json in <ladder_dir>)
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

EPS = 1e-12
SOURCES = ("ideal", "est", "est085", "est115")
PREFIX = {"ideal": "", "est": "est_", "est085": "est085_", "est115": "est115_"}
CF_FAMILY = {"ideal": "sac_ideal", "est": "sac_est", "est085": "sac_est085", "est115": "sac_est115"}
ORDERS = {"baseline": (), "up": (1.1, 1.2, 1.3, 1.5), "two_sided": (1.1, 0.9, 1.2, 0.8, 1.3, 0.7, 1.5)}
ALL_M = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
N_BLEND = 11
BOOT_KEYS = ("cert_rate", "R_bound_est", "hit", "risk_all", "cost_all", "exceed_all", "abstain_risk")


def mkey(src, m):
    return f"{src}_m{m:.1f}"


# ------------------------------------------------------------------------------------------------------------------
def load_cf(d):
    """Per (setting, seed): the counterfactual group files merged (as rev1_analyze.analyse_cf)."""
    merged = {}
    for f in sorted(glob.glob(os.path.join(d, "counterfactual", "cf_*.json"))):
        cf = json.load(open(f))
        key = (cf["setting"], cf["seed"])
        if key not in merged:
            merged[key] = cf
            continue
        m = merged[key]
        for k in ("anchor_gain", "anchor_gain_est"):
            if m[k] != cf[k]:
                raise RuntimeError(f"{f}: {k} differs between group files")
        dup = set(m["runs"]["E"]) & set(cf["runs"]["E"])
        if dup:
            raise RuntimeError(f"{f}: runs present twice: {sorted(dup)[:3]}")
        m["runs"]["E"].update(cf["runs"]["E"])
    return merged


def load_ladder(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "ladder_*_seed*.json"))):
        if not re.fullmatch(r"ladder_[MT]_seed\d+\.json", os.path.basename(f)):
            continue                                  # per-source and smoke-test files
        r = json.load(open(f))
        if r.get("days"):
            raise RuntimeError(f"{f}: truncated (smoke) run")
        bad = [s for s, c in r["check_m1"].items() if not c["equal"] or c["prefix_only"]]
        if bad:
            raise RuntimeError(f"{f}: m=1.0 check failed for {bad}")
        out[(r["setting"], r["seed"])] = r
    return out


def family(cf, lad, src, order):
    keys = [f"{PREFIX[src]}lam{k}" for k in range(N_BLEND)]
    runs = [cf["runs"]["E"][k] for k in keys]
    for m in order:
        runs.append(lad["runs"]["E"][mkey(src, m)])
        keys.append(mkey(src, m))
    for k in keys[N_BLEND:]:                          # ladder runs must be gains of this source
        if not k.startswith(src + "_m"):
            raise RuntimeError(k)
    return {"lambda_grid": list(range(len(runs))), "members": keys,
            "runs": {"E": {f"lam{i}": r for i, r in enumerate(runs)}}}


def records_sel(r, starts):
    """rev1_offline.records for the CRC rule, plus the deployed member index and whether it is a fallback."""
    nl = ar.n_lam(r)
    wk = {k: [ro.week_stats(r, f"lam{k}", s) for s in starts] for k in range(nl)}
    out = {a: [] for a in ro.ALPHAS}
    for j, s in enumerate(starts):
        raw = ar.loss_cube(r, "E", s, s + ro.W).reshape(-1, nl)
        for a in ro.ALPHAS:
            k = ro.select("crc", raw, a)
            kk = nl - 1 if k is None else k
            rk, wo, c = wk[kk][j]
            out[a].append({"cert": k is not None, "risk": rk, "worst": wo, "cost": c, "sel": kk,
                           "fallback": kk >= N_BLEND - 1, "ladder": kk >= N_BLEND,
                           "anchor10_risk": wk[N_BLEND - 1][j][0], "start": s})
    return out


def extra_metrics(rows, members):
    fb = [x for x in rows if x["fallback"]]
    m = {"fallback_rate": len(fb) / len(rows), "ladder_rate": float(np.mean([x["ladder"] for x in rows])),
         "abstain_rate": float(np.mean([not x["cert"] for x in rows]))}
    if fb:
        m["fallback_risk"] = float(np.mean([x["risk"] for x in fb]))
        m["fallback_cost"] = float(np.mean([x["cost"] for x in fb]))
        m["fallback_anchor10_risk"] = float(np.mean([x["anchor10_risk"] for x in fb]))
    sel = {}
    for x in rows:
        name = members[x["sel"]] + ("" if x["cert"] else " (abstain)")
        sel[name] = sel.get(name, 0) + 1
    m["selected"] = {k: v / len(rows) for k, v in sorted(sel.items(), key=lambda kv: -kv[1])}
    return m


def fixed_table(cfs, lads, src, starts):
    """Anchor-only controller of source src at every m, run in every deployment week of every seed."""
    out = {}
    for m in ALL_M:
        risk, worst, cost, warm, cold, per_seed = [], [], [], [], [], []
        for lad in lads:
            run = lad["runs"]["E"][mkey(src, m)]
            r = {"runs": {"E": {"x": run}}}
            occ = ar.arr(r, "E", "x", "occ")
            wc = run["warm_cold"]
            W_ = np.asarray([wc[b]["warm_occ"] for b in sorted(wc)], float)
            C_ = np.asarray([wc[b]["cold_occ"] for b in sorted(wc)], float)
            lw = np.where(occ > 0, W_ / np.maximum(occ, 1), 0.0); lc = np.where(occ > 0, C_ / np.maximum(occ, 1), 0.0)
            seed_r = []
            for s in starts:
                d0, d1 = s + ro.W, s + ro.W + ro.H
                rk, wo, c = ro.week_stats(r, "x", s)
                risk.append(rk); worst.append(wo); cost.append(c)
                warm.append(float(lw[:, d0:d1].mean())); cold.append(float(lc[:, d0:d1].mean()))
                seed_r.append(rk)
            per_seed.append(float(np.mean(seed_r)))
        out[f"{m:.1f}"] = {"gain_mult": m, "risk": float(np.mean(risk)), "worst": float(np.mean(worst)),
                           "cost": float(np.mean(cost)), "risk_warm": float(np.mean(warm)),
                           "risk_cold": float(np.mean(cold)), "risk_per_seed": per_seed,
                           "base_gain_per_seed": [lad["base_gain"][src] for lad in lads],
                           "hit": {str(a): float((np.asarray(risk) <= a + EPS).mean()) for a in ro.ALPHAS}}
    rs = [out[f"{m:.1f}"]["risk"] for m in ALL_M]
    d = np.diff(rs)
    out["monotone_mean_risk"] = ("decreasing" if np.all(d <= EPS) else "increasing" if np.all(d >= -EPS)
                                 else "non-monotone")
    out["argmin_m_mean_risk"] = ALL_M[int(np.argmin(rs))]
    per = np.asarray([out[f"{m:.1f}"]["risk_per_seed"] for m in ALL_M])       # (m, seeds)
    out["argmin_m_per_seed"] = [ALL_M[int(i)] for i in per.argmin(0)]
    return out


# ------------------------------------------------------------------------------------------------------------------
def main():
    d, lad_d, out_f = sys.argv[1:4]
    ref = json.load(open(sys.argv[4]))["counterfactual"] if len(sys.argv) > 4 else None
    rng = np.random.default_rng(20261119)
    cfs, lads = load_cf(d), load_ladder(lad_d)
    res = {"W": ro.W, "H": ro.H, "alphas": list(ro.ALPHAS), "orders": {k: list(v) for k, v in ORDERS.items()},
           "n_boot": ro.N_BOOT, "rng_seed": 20261119, "settings": {}}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in lads if s == S and (s, sd) in cfs)
        missing = sorted(sd for (s, sd) in cfs if s == S and (s, sd) not in lads)
        print(f"{S}: seeds {seeds}, cf without ladder {missing}", flush=True)
        if not seeds:
            continue
        C = [cfs[(S, sd)] for sd in seeds]; L = [lads[(S, sd)] for sd in seeds]
        for c, l in zip(C, L):
            if l["base_gain"]["ideal"] != c["anchor_gain"] or any(l["base_gain"][s] != c["anchor_gain_est"]
                                                                  for s in ("est", "est085", "est115")):
                raise RuntimeError(f"{S} seed {c['seed']}: base gain differs from the counterfactual record")
        D = ar.n_days(C[0], "E")
        starts = list(range(0, D - ro.W - ro.H + 1))
        o = {"seeds": seeds, "n_windows": len(starts), "sources": {}}
        for src in SOURCES:
            so = {"families": {}, "fixed_anchor_only": fixed_table(C, L, src, starts)}
            for name, order in ORDERS.items():
                recs = [family(c, l, src, order) for c, l in zip(C, L)]
                members = recs[0]["members"]
                per_seed = [records_sel(r, starts) for r in recs]
                fo = {"members": members}
                for a in ro.ALPHAS:
                    rows_s = [ps[a] for ps in per_seed]
                    allrows = [x for rr in rows_s for x in rr]
                    point = ro.metrics(allrows, a)
                    fo[str(a)] = {"point": point, "fallback": extra_metrics(allrows, members),
                                  "block_boot95": ro.block_boot(rows_s, a, rng, BOOT_KEYS)}
                    if name == "baseline" and ref is not None and S in ref:      # equals the earlier analysis
                        rp = ref[S]["families"][CF_FAMILY[src]]["crc"][str(a)]["point"]
                        diff = max(abs(rp[k] - point[k]) for k in rp)
                        if set(rp) != set(point) or diff > 1e-9:
                            raise RuntimeError(f"{S} {src} a={a}: baseline differs from ANALYSIS_R1 ({diff})")
                        fo[str(a)]["matches_ANALYSIS_R1"] = True
                so["families"][name] = fo
            o["sources"][src] = so
        res["settings"][S] = o
    json.dump(res, open(out_f, "w"), indent=1)

    for S, o in res["settings"].items():
        for src, so in o["sources"].items():
            ft = so["fixed_anchor_only"]
            print(f"\n{S} {src} anchor-only risk by m: " + " ".join(f"{m}:{ft[f'{m:.1f}']['risk']:.3f}" for m in ALL_M)
                  + f"  ({ft['monotone_mean_risk']}, argmin {ft['argmin_m_mean_risk']})")
            print(f"{S} {src} anchor-only cost by m: " + " ".join(f"{m}:{ft[f'{m:.1f}']['cost']:.3f}" for m in ALL_M))
            for a in ("0.1", "0.2", "0.3"):
                for name in ORDERS:
                    e = so["families"][name][a]; p = e["point"]; fb = e["fallback"]
                    top = ", ".join(f"{k} {v:.2f}" for k, v in list(fb["selected"].items())[:3])
                    print(f"  a={a} {name:9s} cert {p['cert_rate']:.2f} Rb {p['R_bound_est']:.3f} "
                          f"hit {p.get('hit', float('nan')):.2f} risk_all {p['risk_all']:.3f} "
                          f"CI {e['block_boot95']['risk_all']} cost_all {p['cost_all']:.3f} "
                          f"exceed {p['exceed_all']:.2f} fb_rate {fb['fallback_rate']:.2f} "
                          f"fb_risk {fb.get('fallback_risk', float('nan')):.3f} | {top}")
    print("written", out_f)


if __name__ == "__main__":
    main()
