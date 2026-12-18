"""Split-calibrated fallback: offline rolling-protocol analysis (no simulation).

Inputs: the counterfactual blend runs (rev1_counterfactual.py) and the anchor-only gain runs (rev1_ladder.py) of every
seed. For each setting, anchor source (ideal, est, est085, est115) and 14-day calibration window [s, s+14) followed by
the 7-day deployment week [s+14, s+21) (windows slide by one day, as rev1_offline.records):

  baseline     CRC (monotone upper envelope, ar.crc) on all 14 days, family lam0..lam10 (lam10 = anchor at m = 1);
               abstention deploys lam10 (the Letter's rule)
  split_nofb   CRC on the second 7 days [s+7, s+14) only, same family: isolates the cost of halving n
  split_fb     m_hat chosen on the FIRST 7 days [s, s+7) only: the gain multiplier m in MS whose anchor-only run has
               the lowest empirical risk (mean building-day loss, all buildings); ties -> m closest to 1.0, then the
               smaller m. CRC on the second 7 days with family [lam0..lam10, anchor-only m_hat]; m_hat is the last
               member and the abstention. m_hat depends only on the first half, so CRC on the second half is valid
               conditionally on m_hat (sample splitting)
  reuse_fb     m_hat chosen on all 14 days (same rule) and CRC on the same 14 days with [lam0..lam10, m_hat].
               NOT formally valid (the calibration data choose m_hat and then certify it): empirical comparison only

Reported per alpha: rev1_offline.metrics (cert_rate, R_bound_est, hit, risk_all, cost_all, exceed_all, abstain_risk,
...), fallback share and risk (weeks deploying the anchor lam10 or m_hat, certified or not), the selected-member
frequencies, block-bootstrap 95% intervals (rev1_offline.block_boot, one rng with seed 20261119), and the CRC
feasibility floor n/(n+1) * Lbar + 1/(n+1): its minimum 1/(n+1), the largest admissible mean loss, and over windows the
mean floor of the last member and the share of windows in which the last member alone passes. Also the distribution of
m_hat per variant.

Run: python experiments/rev1_split_analyze.py <rev1_dir> <ladder_dir> <out_json> [<ANALYSIS_R1.json>]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
from rev1_ladder_analyze import load_cf, load_ladder, mkey, PREFIX, CF_FAMILY, SOURCES  # noqa: E402

EPS = 1e-12
MS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
N_BLEND = 11
HALF = 7
VARIANTS = ("baseline", "split_nofb", "split_fb", "reuse_fb")
VALID = {"baseline": True, "split_nofb": True, "split_fb": True, "reuse_fb": False}
BOOT_KEYS = ("cert_rate", "R_bound_est", "hit", "risk_all", "cost_all", "exceed_all", "abstain_risk")


def choose_m(L, d0, d1, src):
    """Gain multiplier with the lowest empirical anchor-only risk on days [d0, d1); ties -> |m - 1| then smaller m."""
    r = {m: float(L[mkey(src, m)][:, d0:d1].mean()) for m in MS}
    best = min(r.values())
    cands = [m for m in MS if r[m] <= best + EPS]
    return min(cands, key=lambda m: (abs(m - 1.0), m))


def crc_floor(L_last, n):
    return n / (n + 1) * float(L_last.mean()) + 1 / (n + 1)


def seed_rows(cf, lad, src, starts):
    """rows[variant][alpha] = list over windows; plus per-window m_hat and last-member floors."""
    runs = dict(cf["runs"]["E"])
    for k, v in lad["runs"]["E"].items():
        if k in runs:
            raise RuntimeError(k)
        runs[k] = v
    r = {"runs": {"E": runs}}
    D = ar.n_days(cf, "E")
    blend = [f"{PREFIX[src]}lam{k}" for k in range(N_BLEND)]
    ladder = [mkey(src, m) for m in MS]
    L = {k: ar.losses(r, "E", k, 0, D) for k in blend + ladder}
    wk = {}

    def week(key, j, s):
        if (key, j) not in wk:
            wk[(key, j)] = ro.week_stats(r, key, s)
        return wk[(key, j)]

    out = {v: {a: [] for a in ro.ALPHAS} for v in VARIANTS}
    extra = {"m_hat_split": [], "m_hat_reuse": [], "last_floor": {v: [] for v in VARIANTS}}
    for j, s in enumerate(starts):
        m_split = choose_m(L, s, s + HALF, src)
        m_reuse = choose_m(L, s, s + ro.W, src)
        extra["m_hat_split"].append(m_split); extra["m_hat_reuse"].append(m_reuse)
        fams = {"baseline": (blend, s, s + ro.W, None),
                "split_nofb": (blend, s + HALF, s + ro.W, None),
                "split_fb": (blend + [mkey(src, m_split)], s + HALF, s + ro.W, m_split),
                "reuse_fb": (blend + [mkey(src, m_reuse)], s, s + ro.W, m_reuse)}
        for v, (keys, c0, c1, mh) in fams.items():
            raw = np.stack([L[k][:, c0:c1] for k in keys], axis=-1).reshape(-1, len(keys))
            n = raw.shape[0]
            extra["last_floor"][v].append(crc_floor(raw[:, -1], n))
            for a in ro.ALPHAS:
                k = ro.select("crc", raw, a)
                kk = len(keys) - 1 if k is None else k
                rk, wo, c = week(keys[kk], j, s)
                out[v][a].append({"cert": k is not None, "risk": rk, "worst": wo, "cost": c, "start": s,
                                  "member": keys[kk], "fallback": kk >= N_BLEND - 1, "m_hat": mh, "n_cal": n})
    return out, extra


def extra_metrics(rows):
    fb = [x for x in rows if x["fallback"]]
    m = {"fallback_rate": len(fb) / len(rows), "abstain_rate": float(np.mean([not x["cert"] for x in rows]))}
    if fb:
        m["fallback_risk"] = float(np.mean([x["risk"] for x in fb]))
        m["fallback_cost"] = float(np.mean([x["cost"] for x in fb]))
    sel = {}
    for x in rows:
        name = x["member"] + ("" if x["cert"] else " (abstain)")
        sel[name] = sel.get(name, 0) + 1
    m["selected"] = {k: v / len(rows) for k, v in sorted(sel.items(), key=lambda kv: -kv[1])}
    return m


def dist(ms):
    return {f"{m:.1f}": float(np.mean([x == m for x in ms])) for m in MS}


def main():
    d, lad_d, out_f = sys.argv[1:4]
    ref = json.load(open(sys.argv[4]))["counterfactual"] if len(sys.argv) > 4 else None
    rng = np.random.default_rng(20261119)
    cfs, lads = load_cf(d), load_ladder(lad_d)
    res = {"W": ro.W, "H": ro.H, "half": HALF, "alphas": list(ro.ALPHAS), "ms": list(MS), "n_boot": ro.N_BOOT,
           "rng_seed": 20261119, "variants": {v: {"formally_valid": VALID[v]} for v in VARIANTS},
           "tie_rule": "min empirical risk; ties -> |m - 1| smallest, then smaller m", "settings": {}}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in lads if s == S and (s, sd) in cfs)
        if len(seeds) != 10:
            raise RuntimeError(f"{S}: {len(seeds)} seeds with both cf and ladder records")
        C = [cfs[(S, sd)] for sd in seeds]; Lr = [lads[(S, sd)] for sd in seeds]
        D = ar.n_days(C[0], "E")
        starts = list(range(0, D - ro.W - ro.H + 1))
        B = ar.arr(C[0], "E", "lam0", "occ").shape[0]
        o = {"seeds": seeds, "n_windows": len(starts), "n_buildings": B, "sources": {}}
        for src in SOURCES:
            per_seed = [seed_rows(c, l, src, starts) for c, l in zip(C, Lr)]
            so = {"m_hat_dist": {"split_fb (first 7 days)": dist([m for _, e in per_seed for m in e["m_hat_split"]]),
                                 "reuse_fb (all 14 days)": dist([m for _, e in per_seed for m in e["m_hat_reuse"]])},
                  "m_hat_per_seed_mode_split": [max(MS, key=lambda m: e["m_hat_split"].count(m)) for _, e in per_seed],
                  "variants": {}}
            for v in VARIANTS:
                n = B * (HALF if v.startswith("split") else ro.W)
                lf = np.asarray([f for _, e in per_seed for f in e["last_floor"][v]])
                vo = {"formally_valid": VALID[v], "n_cal": n,
                      "feasibility": {"min_floor_1_over_n_plus_1": 1 / (n + 1),
                                      "last_member_floor_mean": float(lf.mean()),
                                      "last_member_floor_q90": float(np.quantile(lf, 0.9))}}
                for a in ro.ALPHAS:
                    rows_s = [ps[v][a] for ps, _ in per_seed]
                    allrows = [x for rr in rows_s for x in rr]
                    point = ro.metrics(allrows, a)
                    e = {"point": point, "fallback": extra_metrics(allrows),
                         "feasibility": {"max_admissible_mean_loss": (a * (n + 1) - 1) / n,
                                         "share_windows_last_member_passes": float((lf <= a + EPS).mean())},
                         "block_boot95": ro.block_boot(rows_s, a, rng, BOOT_KEYS)}
                    if v == "baseline" and ref is not None:
                        rp = ref[S]["families"][CF_FAMILY[src]]["crc"][str(a)]["point"]
                        diff = max(abs(rp[k] - point[k]) for k in rp)
                        if set(rp) != set(point) or diff > 1e-9:
                            raise RuntimeError(f"{S} {src} a={a}: baseline differs from ANALYSIS_R1 ({diff})")
                        e["matches_ANALYSIS_R1"] = True
                    vo[str(a)] = e
                so["variants"][v] = vo
            o["sources"][src] = so
        res["settings"][S] = o
        print(f"{S} done", flush=True)
    json.dump(res, open(out_f, "w"), indent=1)

    for S, o in res["settings"].items():
        for src, so in o["sources"].items():
            print(f"\n{S} {src} m_hat split: " + " ".join(f"{k}:{v:.2f}" for k, v in
                                                          so["m_hat_dist"]["split_fb (first 7 days)"].items() if v)
                  + " | reuse: " + " ".join(f"{k}:{v:.2f}" for k, v in
                                            so["m_hat_dist"]["reuse_fb (all 14 days)"].items() if v))
            for a in ("0.1", "0.2", "0.3"):
                for v in VARIANTS:
                    e = so["variants"][v][a]; p = e["point"]; fb = e["fallback"]; ci = e["block_boot95"]["risk_all"]
                    top = ", ".join(f"{k} {x:.2f}" for k, x in list(fb["selected"].items())[:3])
                    print(f"  a={a} {v:10s} risk_all {p['risk_all']:.3f} [{ci[0]:.3f},{ci[1]:.3f}] "
                          f"cost {p['cost_all']:.3f} cert {p['cert_rate']:.2f} hit {p.get('hit', float('nan')):.2f} "
                          f"exceed {p['exceed_all']:.2f} fb_rate {fb['fallback_rate']:.2f} "
                          f"fb_risk {fb.get('fallback_risk', float('nan')):.3f} "
                          f"lastpass {e['feasibility']['share_windows_last_member_passes']:.2f} | {top}")
    print("written", out_f)


if __name__ == "__main__":
    main()
