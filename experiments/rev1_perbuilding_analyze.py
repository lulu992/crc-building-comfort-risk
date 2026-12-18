"""Per-building calibration: offline rolling-protocol analysis (no simulation).

Valid only because a building's daily comfort and cost do not depend on the other buildings' actions (checked by
simulation in rev1_perbuilding_check.py): a district in which building b runs member k_b is then composed exactly from
the stored district rollouts, building b's records taken from the run of member k_b.

Inputs: counterfactual blend runs (rev1_counterfactual.py) and anchor-only gain runs (rev1_ladder.py) of every seed.
Per setting, anchor source (ideal, est, est085, est115), 14-day calibration window [s, s+14) and deployment week
[s+14, s+21) (sliding by one day, as rev1_offline.records), target alpha:

  district        CRC (monotone upper envelope, ar.crc) on all B x 14 building-days, family lam0..lam10; abstention
                  deploys lam10 everywhere. Must reproduce ANALYSIS_R1 (counterfactual families) exactly.
  district_split  rev1_split_analyze split_fb (m_hat on the first 7 days, district-wide; CRC on the last 7 days with
                  [lam0..lam10, anchor(m_hat)]). Must reproduce SPLIT_R1 exactly.
  pb              per building b: the same CRC rule on b's own 14 calibration days (n = 14, floor 1/15); abstention
                  deploys lam10 in building b.
  pb_split        per building b: m_hat_b chosen on b's first 7 days (lowest empirical anchor-only risk; ties -> m closest
                  to 1, then smaller m, as rev1_split_analyze.choose_m), CRC on b's last 7 days (n = 7, floor 1/8) with
                  [lam0..lam10, anchor(m_hat_b)]; abstention deploys anchor(m_hat_b) in building b.

Per (seed, window): district risk (mean loss over all B x 7 deployed building-days), worst-building risk, district cost
ratio sum_b cost_b / sum_b cost_ref_b (both from each building's own member; cost_ref depends on the control through
the realised indoor temperature, so it is taken from the same run as cost), and per building: certified?, weekly risk.

Reported per alpha:
  district   cert_rate (district certificate, or for pb/pb_split all buildings certified), risk_all, cost_all,
             dist_hit_all (share of weeks with district risk <= alpha), R_bound_est (risk x cert), worst_week_mean
             (mean over weeks of the worst building's risk), worst_exceed_all (share of weeks with a building > alpha)
  building   bcert_rate (share of building-weeks certified), bhit_all (share of building-weeks with building risk <=
             alpha, abstentions included), bhit_cert (same among certified building-weeks), bR_bound_mean / _max (mean
             over building-weeks of risk x certified; max over buildings of the per-building mean: the quantity the
             per-building CRC bounds by alpha), worst_bldg_longrun (max over buildings of the long-run mean risk);
             per-building lists of cert rate, mean risk, hit, R_bound
  feasibility n, 1/(n+1), largest admissible mean loss (alpha (n+1) - 1) / n
  intervals  two-stage block bootstrap as rev1_offline.block_boot (seeds with replacement, 6 blocks of 7 windows, the
             same blocks for every seed; buildings kept together), 2000 draws, one rng seeded 20261119; paired
             differences pb - district and pb_split - district on the same draws

Run: python experiments/rev1_perbuilding_analyze.py <rev1_dir> <ladder_dir> <out_json> <ANALYSIS_R1.json> <SPLIT_R1.json>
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
MS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)          # as rev1_split_analyze.MS
N_BLEND = 11
HALF = 7
ALPHAS = (0.10, 0.20, 0.30)
VARIANTS = ("district", "district_split", "pb", "pb_split")
N_CAL = {"district": "B*14", "district_split": "B*7", "pb": 14, "pb_split": 7}
DIST_KEYS = ("cert_rate", "risk_all", "cost_all", "dist_hit_all", "R_bound_est", "worst_week_mean", "worst_exceed_all")
BLD_KEYS = ("bcert_rate", "bhit_all", "bhit_cert", "bR_bound_mean", "bR_bound_max", "worst_bldg_longrun")
PAIR_KEYS = ("risk_all", "cost_all", "bhit_all", "worst_week_mean", "bR_bound_max")


def choose_m(L, keys_by_m, b, d0, d1):
    """rev1_split_analyze.choose_m on building b only (b = None: all buildings)."""
    sl = slice(None) if b is None else slice(b, b + 1)
    r = {m: float(L[keys_by_m[m]][sl, d0:d1].mean()) for m in MS}
    best = min(r.values())
    cands = [m for m in MS if r[m] <= best + EPS]
    return min(cands, key=lambda m: (abs(m - 1.0), m))


def seed_arrays(cf, lad, src, starts):
    """Per variant and alpha: cert (W,), bcert (W, B), brisk (W, B), cost and cost_ref sums (W, B) of the deployed
    members, plus selection counts and m_hat. Also ro.metrics-style row dicts for the district variants."""
    runs = dict(cf["runs"]["E"])
    for k, v in lad["runs"]["E"].items():
        if k in runs:
            raise RuntimeError(k)
        runs[k] = v
    r = {"runs": {"E": runs}}
    D = ar.n_days(cf, "E")
    blend = [f"{PREFIX[src]}lam{k}" for k in range(N_BLEND)]
    by_m = {m: mkey(src, m) for m in MS}
    keys_all = blend + list(by_m.values())
    L = {k: ar.losses(r, "E", k, 0, D) for k in keys_all}                       # (B, D)
    C = {k: ar.arr(r, "E", k, "cost") for k in keys_all}
    C0 = {k: ar.arr(r, "E", k, "cost_ref") for k in keys_all}
    B = L[blend[0]].shape[0]
    nW = len(starts)
    out = {v: {a: {"cert": np.zeros(nW, bool), "bcert": np.zeros((nW, B), bool), "brisk": np.zeros((nW, B)),
                   "bcost": np.zeros((nW, B)), "bcost0": np.zeros((nW, B)), "sel": {}, "rows": []}
               for a in ALPHAS} for v in VARIANTS}
    mh = {"district_split": [], "pb_split": []}

    def deploy(o, j, s, b, key):
        d0, d1 = s + ro.W, s + ro.W + ro.H
        o["brisk"][j, b] = L[key][b, d0:d1].mean()
        o["bcost"][j, b] = C[key][b, d0:d1].sum()
        o["bcost0"][j, b] = C0[key][b, d0:d1].sum()

    def crc_sel(raw, a):
        return ro.select("crc", raw, a)

    for j, s in enumerate(starts):
        # district rules ------------------------------------------------------------------------------------------
        m_d = choose_m(L, by_m, None, s, s + HALF)
        mh["district_split"].append(m_d)
        fams = {"district": (blend, s, s + ro.W), "district_split": (blend + [by_m[m_d]], s + HALF, s + ro.W)}
        for v, (keys, c0, c1) in fams.items():
            raw = np.stack([L[k][:, c0:c1] for k in keys], axis=-1).reshape(-1, len(keys))
            for a in ALPHAS:
                k = crc_sel(raw, a)
                kk = len(keys) - 1 if k is None else k
                o = out[v][a]
                o["cert"][j] = k is not None
                o["bcert"][j, :] = k is not None
                for b in range(B):
                    deploy(o, j, s, b, keys[kk])
                o["sel"][keys[kk]] = o["sel"].get(keys[kk], 0) + B
                rk, wo, c = ro.week_stats(r, keys[kk], s)
                o["rows"].append({"cert": k is not None, "risk": rk, "worst": wo, "cost": c, "start": s})
        # per-building rules --------------------------------------------------------------------------------------
        mb = []
        for b in range(B):
            m_b = choose_m(L, by_m, b, s, s + HALF)
            mb.append(m_b)
            fams = {"pb": (blend, s, s + ro.W), "pb_split": (blend + [by_m[m_b]], s + HALF, s + ro.W)}
            for v, (keys, c0, c1) in fams.items():
                raw = np.stack([L[k][b, c0:c1] for k in keys], axis=-1)           # (n, K)
                for a in ALPHAS:
                    k = crc_sel(raw, a)
                    kk = len(keys) - 1 if k is None else k
                    o = out[v][a]
                    o["bcert"][j, b] = k is not None
                    deploy(o, j, s, b, keys[kk])
                    nm = keys[kk] + ("" if k is not None else " (abstain)")
                    o["sel"][nm] = o["sel"].get(nm, 0) + 1
        mh["pb_split"].append(mb)
        for v in ("pb", "pb_split"):
            for a in ALPHAS:
                out[v][a]["cert"][j] = bool(out[v][a]["bcert"][j].all())
    return out, mh, B


def metrics(A, alpha, ss=None, ww=None):
    """A: dict of stacked arrays over seeds: cert (S, W), bcert/brisk/bcost/bcost0 (S, W, B). ss, ww: resampled seed and
    window indices (None = all). Building-level quantities per building b are averaged over (seed, window) units."""
    def take(x):
        if ss is None:
            return x
        return x[ss][:, ww]
    cert, bcert, brisk = take(A["cert"]), take(A["bcert"]), take(A["brisk"])
    bc, bc0 = take(A["bcost"]), take(A["bcost0"])
    risk = brisk.mean(-1)                                            # all buildings have 7 deployed days
    cost = bc.sum(-1) / bc0.sum(-1)
    worst = brisk.max(-1)
    m = {"cert_rate": cert.mean(), "risk_all": risk.mean(), "cost_all": cost.mean(),
         "dist_hit_all": (risk <= alpha + EPS).mean(), "R_bound_est": (risk * cert).mean(),
         "worst_week_mean": worst.mean(), "worst_exceed_all": (worst > alpha + EPS).mean(),
         "bcert_rate": bcert.mean(), "bhit_all": (brisk <= alpha + EPS).mean(),
         "bR_bound_mean": (brisk * bcert).mean(), "bR_bound_max": (brisk * bcert).mean((0, 1)).max(),
         "worst_bldg_longrun": brisk.mean((0, 1)).max()}
    m["bhit_cert"] = (brisk[bcert] <= alpha + EPS).mean() if bcert.any() else np.nan
    return {k: float(v) for k, v in m.items()}


def per_building(A, alpha):
    brisk, bcert = A["brisk"], A["bcert"]
    return {"cert_rate": bcert.mean((0, 1)).tolist(), "risk": brisk.mean((0, 1)).tolist(),
            "hit_all": (brisk <= alpha + EPS).mean((0, 1)).tolist(),
            "R_bound": (brisk * bcert).mean((0, 1)).tolist(),
            "hit_cert": [float((brisk[..., b][bcert[..., b]] <= alpha + EPS).mean()) if bcert[..., b].any() else None
                         for b in range(brisk.shape[-1])]}


def boot(As, alpha, rng, n_blocks=6, block=7):
    """As: variant -> stacked arrays. Same draws for every variant (paired differences vs district)."""
    S, nW = As["district"]["cert"].shape
    if nW != n_blocks * block:
        raise ValueError(nW)
    keys = DIST_KEYS + BLD_KEYS
    draws = {v: {k: [] for k in keys} for v in As}
    pdraw = {v: {k: [] for k in PAIR_KEYS} for v in As if v != "district"}
    for _ in range(ro.N_BOOT):
        ss = rng.integers(0, S, size=S) if S > 1 else np.zeros(1, int)
        bb = rng.integers(0, n_blocks, size=n_blocks)
        ww = np.asarray([b * block + t for b in bb for t in range(block)])
        ms = {v: metrics(A, alpha, ss, ww) for v, A in As.items()}
        for v, m in ms.items():
            for k in keys:
                if not np.isnan(m[k]):
                    draws[v][k].append(m[k])
        for v in pdraw:
            for k in PAIR_KEYS:
                pdraw[v][k].append(ms[v][k] - ms["district"][k])

    def ci(x):
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))] if len(x) > ro.N_BOOT * 0.5 else None
    return ({v: {k: ci(x) for k, x in d.items()} for v, d in draws.items()},
            {v: {k: ci(x) for k, x in d.items()} for v, d in pdraw.items()})


def main():
    d, lad_d, out_f, ana_f, split_f = sys.argv[1:6]
    ref_a = json.load(open(ana_f))["counterfactual"]
    ref_s = json.load(open(split_f))["settings"]
    rng = np.random.default_rng(20261119)
    cfs, lads = load_cf(d), load_ladder(lad_d)
    res = {"W": ro.W, "H": ro.H, "half": HALF, "alphas": list(ALPHAS), "ms": list(MS), "n_boot": ro.N_BOOT,
           "rng_seed": 20261119, "n_cal": N_CAL,
           "tie_rule": "m_hat: min empirical anchor-only risk; ties -> |m - 1| smallest, then smaller m",
           "cost_composition": "district cost ratio = sum_b cost_b / sum_b cost_ref_b, both from building b's own member",
           "settings": {}}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in lads if s == S and (s, sd) in cfs)
        if len(seeds) != 10:
            raise RuntimeError(f"{S}: {len(seeds)} seeds")
        C = [cfs[(S, sd)] for sd in seeds]; Lr = [lads[(S, sd)] for sd in seeds]
        D = ar.n_days(C[0], "E")
        starts = list(range(0, D - ro.W - ro.H + 1))
        o = {"seeds": seeds, "n_windows": len(starts), "sources": {}}
        for src in SOURCES:
            per_seed = [seed_arrays(c, l, src, starts) for c, l in zip(C, Lr)]
            B = per_seed[0][2]
            o["n_buildings"] = B
            so = {"m_hat_dist": {}, "variants": {}}
            mds = [m for _, mh, _ in per_seed for m in mh["district_split"]]
            mbs = [m for _, mh, _ in per_seed for row in mh["pb_split"] for m in row]
            so["m_hat_dist"]["district_split"] = {f"{m:.1f}": float(np.mean([x == m for x in mds])) for m in MS}
            so["m_hat_dist"]["pb_split"] = {f"{m:.1f}": float(np.mean([x == m for x in mbs])) for m in MS}
            so["m_hat_pb_split_share_differs_from_district"] = float(np.mean(
                [m != md for (_, mh, _) in per_seed for row, md in zip(mh["pb_split"], mh["district_split"]) for m in row]))
            for a in ALPHAS:
                As = {}
                for v in VARIANTS:
                    As[v] = {k: np.stack([ps[0][v][a][k] for ps in per_seed])
                             for k in ("cert", "bcert", "brisk", "bcost", "bcost0")}
                # reproduction checks -----------------------------------------------------------------------------
                for v, ref in (("district", ref_a[S]["families"][CF_FAMILY[src]]["crc"][str(a)]["point"]),
                               ("district_split", ref_s[S]["sources"][src]["variants"]["split_fb"][str(a)]["point"])):
                    rows = [x for ps in per_seed for x in ps[0][v][a]["rows"]]
                    p = ro.metrics(rows, a)
                    diff = max(abs(ref[k] - p[k]) for k in ref)
                    if set(ref) != set(p) or diff > 1e-9:
                        raise RuntimeError(f"{S} {src} a={a} {v}: differs from reference ({diff})")
                    m = metrics(As[v], a)
                    for k_new, k_ref in (("risk_all", "risk_all"), ("cost_all", "cost_all"), ("cert_rate", "cert_rate")):
                        if abs(m[k_new] - p[k_ref]) > 1e-9:
                            raise RuntimeError(f"{S} {src} a={a} {v}: composed {k_new} {m[k_new]} != {p[k_ref]}")
                    if abs(m["worst_week_mean"] - np.mean([x["worst"] for x in rows])) > 1e-9:
                        raise RuntimeError(f"{S} {src} a={a} {v}: composed worst differs")
                ci, pci = boot(As, a, rng)
                for v in VARIANTS:
                    n = {"district": B * ro.W, "district_split": B * HALF, "pb": ro.W, "pb_split": HALF}[v]
                    sel = {}
                    for ps in per_seed:
                        for k_, c_ in ps[0][v][a]["sel"].items():
                            sel[k_] = sel.get(k_, 0) + c_
                    tot = sum(sel.values())
                    e = {"point": metrics(As[v], a), "block_boot95": ci[v], "per_building": per_building(As[v], a),
                         "feasibility": {"n_cal": n, "min_floor_1_over_n_plus_1": 1 / (n + 1),
                                         "max_admissible_mean_loss": (a * (n + 1) - 1) / n},
                         "selected": {k_: c_ / tot for k_, c_ in sorted(sel.items(), key=lambda kv: -kv[1])[:8]}}
                    if v in ("district", "district_split"):
                        e["point_ro_metrics"] = ro.metrics([x for ps in per_seed for x in ps[0][v][a]["rows"]], a)
                        e["matches_reference"] = True
                    if v != "district":
                        e["paired_minus_district_boot95"] = pci[v]
                    so["variants"].setdefault(v, {})[str(a)] = e
            o["sources"][src] = so
            print(f"{S} {src} done", flush=True)
        res["settings"][S] = o
    json.dump(res, open(out_f, "w"), indent=1)

    for S, o in res["settings"].items():
        for src, so in o["sources"].items():
            print(f"\n{S} {src}  m_hat pb_split: " + " ".join(f"{k}:{v:.2f}" for k, v in so["m_hat_dist"]["pb_split"].items() if v))
            for a in ("0.1", "0.2", "0.3"):
                for v in VARIANTS:
                    e = so["variants"][v][a]; p = e["point"]; c = e["block_boot95"]
                    print(f"  a={a} {v:14s} bhit_all {p['bhit_all']:.3f} bhit_cert {p['bhit_cert']:.3f} "
                          f"bcert {p['bcert_rate']:.2f} worst_wk {p['worst_week_mean']:.3f} worst_lr {p['worst_bldg_longrun']:.3f} "
                          f"bRmax {p['bR_bound_max']:.3f} risk {p['risk_all']:.3f} [{c['risk_all'][0]:.3f},{c['risk_all'][1]:.3f}] "
                          f"cost {p['cost_all']:.3f} [{c['cost_all'][0]:.3f},{c['cost_all'][1]:.3f}] cert {p['cert_rate']:.2f}")
    print("written", out_f)


if __name__ == "__main__":
    main()
