"""Covariate-shift weighted CRC on the counterfactual rolling protocol (offline, no simulation).

Families: SAC blend with the ideal-load anchor (cf runs lam0..lam10) and with the estimated-load anchor (est_lam0..
est_lam10), settings M (6 buildings) and T (20 houses), 10 seeds, 14-day calibration / 7-day deployment windows sliding
by one day (42 windows), alpha in rev1_offline.ALPHAS. Units are building-days, losses the monotone upper envelope of
the raw losses (analyze_rolling.envelope); abstention deploys the anchor (lam10), as in the Letter.

Rules (all select the smallest grid index k whose bound is <= alpha, otherwise abstain):
  standard     analyze_rolling.crc: (sum_i L_i(k) + 1) / (n + 1)  (must reproduce ANALYSIS_R1 'crc' points exactly)
  w<cov>_h<f>  weighted CRC, Angelopoulos et al. (ICLR 2024, arXiv 2208.02814 v4, Sec. on covariate shift, Prop. 2):
               (sum_i w(X_i) L_i(k) + w(x) B) / (sum_i w(X_i) + w(x)) <= alpha with B = 1, x = deployment covariate.
               Kernel weights w(X) = exp(-(X - x)^2 / (2 h^2)), so w(x) = 1; h = f * sd(X over the calibration days)
               (sample sd, ddof = 1), f in {0.5, 1, 2} (f = 1 pre-specified, the others sensitivity).
  hot_<cov>    unweighted CRC (analyze_rolling.crc) on the calibration units with X >= x - h (f = 1); fewer than 3
               days -> the 3 days with the largest X.
Covariates (rev1_weighted_covariates.py):
  temp         daily mean outdoor temperature (shared by buildings); x = mean over the 7 deployment days
  load         June-fitted ridge estimate of the building's daily cooling load; per building b, x_b = mean of the
               building's estimate over the 7 deployment days and h_b from the building's 14 calibration days, i.e.
               each building-day is weighted against its own building's deployment week (building identity has the
               same uniform marginal in calibration and deployment, so the shift is in load given building)
  Deployment covariates use the actual weather of the deployment week (a perfect weather forecast).
Per window: ESS = (sum w)^2 / sum w^2 over the n calibration units and the floor w(x) / (sum w + w(x)) (standard:
1 / (n + 1); hot subset: 1 / (n_sub + 1)); a window is infeasible for a rule when its floor exceeds alpha.

Metrics: rev1_offline.metrics, plus hit / cert / risk by tertile of the deployment week's mean district ideal
cooling load (rev1_offline.strata cut points, WEATHER_LOAD.json). Two-stage block bootstrap (rev1_offline scheme: seeds
with replacement, 6 blocks of 7 windows shared by seeds), 2000 draws, one rng seeded 20261119; paired differences
rule minus standard on the common timeline (same resample for both rules), for metric-level quantities.

Run: python experiments/rev1_weighted_analyze.py <rev1_dir> <covariates_json> <weather_load_json> <ANALYSIS_R1.json>
     <out_json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
from rev1_analyze import as_rolling  # noqa: E402
from rev1_ladder_analyze import load_cf  # noqa: E402

EPS = 1e-12
W, H = ro.W, ro.H
FAMILIES = {"sac_ideal": "", "sac_est": "est_"}
H_FACTORS = (0.5, 1.0, 2.0)
MIN_HOT_DAYS = 3
RULES = ("standard",) + tuple(f"w{c}_h{f:g}" for c in ("temp", "load") for f in H_FACTORS) + ("hot_temp", "hot_load")
METRIC_KEYS = ("cert_rate", "R_bound_est", "R_cert", "hit", "worst_cert", "worst_exceed", "cost_cert", "risk_all",
               "cost_all", "exceed_all", "abstain_risk", "hit_low", "hit_mid", "hit_high", "cert_high", "risk_high",
               "R_bound_high", "cert_low", "risk_low")
DIFF_KEYS = ("cert_rate", "hit", "hit_high", "R_bound_est", "risk_all", "cost_all", "worst_exceed", "exceed_all",
             "cert_high", "risk_high")


# ------------------------------------------------------------------------------------------------------------------
def weighted_crc(E, w, w_test, alpha):
    """E: (n, K) envelope losses (non-increasing in k); w: (n,) weights; w_test: weight of the test covariate."""
    tot = w.sum() + w_test
    bound = (w @ E + w_test * 1.0) / tot
    ok = np.nonzero(bound <= alpha + EPS)[0]
    return int(ok[0]) if len(ok) else None


def kernel(x, x0, h):
    if not h > 0:
        raise ValueError(f"bandwidth {h} <= 0")
    return np.exp(-(x - x0) ** 2 / (2 * h ** 2))


def hot_days(x_cal, x0, h):
    """Indices of calibration days with x >= x0 - h; fewer than MIN_HOT_DAYS -> the MIN_HOT_DAYS largest."""
    idx = np.nonzero(x_cal >= x0 - h)[0]
    if len(idx) < MIN_HOT_DAYS:
        idx = np.sort(np.argsort(-x_cal, kind="stable")[:MIN_HOT_DAYS])
    return idx


def window_rules(Ecal, temp, load, s):
    """Ecal: (B, W, K) envelope losses of the calibration days [s, s + W). Returns {rule: (weights (B, W) or None,
    w_test, unit mask (B, W) or None)} describing each rule's calibration measure."""
    B = Ecal.shape[0]
    out = {"standard": (None, None, None)}
    tc, td = temp[s:s + W], temp[s + W:s + W + H]
    t0, ht = float(td.mean()), float(np.std(tc, ddof=1))
    lc, ld = load[:, s:s + W], load[:, s + W:s + W + H]
    l0 = ld.mean(1)
    hl = np.std(lc, axis=1, ddof=1)
    for f in H_FACTORS:
        out[f"wtemp_h{f:g}"] = (np.repeat(kernel(tc, t0, f * ht)[None, :], B, 0), 1.0, None)
        out[f"wload_h{f:g}"] = (np.stack([kernel(lc[b], l0[b], f * hl[b]) for b in range(B)]), 1.0, None)
    mt = np.zeros((B, W), bool); mt[:, hot_days(tc, t0, ht)] = True
    ml = np.zeros((B, W), bool)
    for b in range(B):
        ml[b, hot_days(lc[b], l0[b], hl[b])] = True
    out["hot_temp"] = (None, None, mt)
    out["hot_load"] = (None, None, ml)
    info = {"temp_shift_sd": (t0 - tc.mean()) / ht, "load_shift_sd": float(np.mean((l0 - lc.mean(1)) / hl))}
    return out, info


def seed_records(r, starts, temp, load, tert):
    """rows[rule][alpha] = list over windows (rev1_offline.records fields + diagnostics)."""
    nl = ar.n_lam(r)
    wk = {k: [ro.week_stats(r, f"lam{k}", s) for s in starts] for k in range(nl)}
    rows = {rule: {a: [] for a in ro.ALPHAS} for rule in RULES}
    diag = {rule: [] for rule in RULES}
    for j, s in enumerate(starts):
        raw3 = ar.loss_cube(r, "E", s, s + W)                       # (B, W, K)
        E3 = ar.envelope(raw3)
        E = E3.reshape(-1, nl)
        specs, info = window_rules(E3, temp, load, s)
        for rule, (wts, wt, mask) in specs.items():
            if rule == "standard":
                n = E.shape[0]; ess, floor = float(n), 1 / (n + 1)
            elif wts is not None:
                w = wts.reshape(-1)
                ess, floor = float(w.sum() ** 2 / (w ** 2).sum()), float(wt / (w.sum() + wt))
            else:
                n = int(mask.sum()); ess, floor = float(n), 1 / (n + 1)
            diag[rule].append({"start": s, "ess": ess, "floor": floor, **info})
            for a in ro.ALPHAS:
                if rule == "standard":
                    k = ro.select("crc", raw3.reshape(-1, nl), a)
                    kw = weighted_crc(E, np.ones(E.shape[0]), 1.0, a)       # same rule through the weighted code
                    if kw != k:
                        raise RuntimeError(f"weighted CRC with unit weights selects {kw}, standard {k} (s={s}, a={a})")
                elif wts is not None:
                    k = weighted_crc(E, wts.reshape(-1), wt, a)
                else:
                    k = ar.crc(E3[mask], a)
                kk = nl - 1 if k is None else k
                rk, wo, c = wk[kk][j]
                rows[rule][a].append({"cert": k is not None, "risk": rk, "worst": wo, "cost": c, "start": s,
                                      "k": kk, "tert": int(tert[j]), "floor": floor, "ess": ess,
                                      "anchor_risk": wk[nl - 1][j][0], "anchor_cost": wk[nl - 1][j][2]})
    return rows, diag


def metrics_ext(rows, alpha):
    m = ro.metrics(rows, alpha)
    for t, name in enumerate(("low", "mid", "high")):
        sub = [x for x in rows if x["tert"] == t]
        if not sub:
            continue
        ms = ro.metrics(sub, alpha)
        m[f"cert_{name}"] = ms["cert_rate"]; m[f"risk_{name}"] = ms["risk_all"]; m[f"R_bound_{name}"] = ms["R_bound_est"]
        if "hit" in ms:
            m[f"hit_{name}"] = ms["hit"]
    return m


def _resample(per_seed_rows, ss, bb, block=7):
    return [per_seed_rows[i][b * block + t] for i in ss for b in bb for t in range(block)]


def boot(per_seed, alpha, rng, ref=None, n_blocks=6, block=7):
    """Block bootstrap 95% CIs of metrics_ext (ref None) or of the paired difference metrics(rule) - metrics(ref)."""
    S = len(per_seed); nw = len(per_seed[0])
    if nw != n_blocks * block:
        raise ValueError(f"{nw} windows, expected {n_blocks * block}")
    keys = METRIC_KEYS if ref is None else DIFF_KEYS
    draws = {k: [] for k in keys}
    for _ in range(ro.N_BOOT):
        ss = rng.integers(0, S, size=S); bb = rng.integers(0, n_blocks, size=n_blocks)
        m = metrics_ext(_resample(per_seed, ss, bb, block), alpha)
        if ref is not None:
            m0 = metrics_ext(_resample(ref, ss, bb, block), alpha)
            m = {k: m[k] - m0[k] for k in keys if k in m and k in m0}
        for k in keys:
            if k in m:
                draws[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) > ro.N_BOOT * 0.5 else None
            for k, v in draws.items()}


def diag_summary(d, alphas=ro.ALPHAS):
    ess = np.array([x["ess"] for x in d]); fl = np.array([x["floor"] for x in d])
    return {"ess_mean": float(ess.mean()), "ess_q10": float(np.quantile(ess, 0.1)), "ess_min": float(ess.min()),
            "floor_mean": float(fl.mean()), "floor_q90": float(np.quantile(fl, 0.9)), "floor_max": float(fl.max()),
            "share_infeasible": {str(a): float((fl > a + EPS).mean()) for a in alphas}}


# ------------------------------------------------------------------------------------------------------------------
def main():
    d, cov_f, wl_f, ref_f, out_f = sys.argv[1:6]
    if len(sys.argv) > 6:                       # smoke test only: fewer bootstrap draws
        ro.N_BOOT = int(sys.argv[6])
    cov = json.load(open(cov_f))["settings"]
    wl = json.load(open(wl_f))
    ref = json.load(open(ref_f))["counterfactual"]
    rng = np.random.default_rng(20261119)
    cfs = load_cf(d)
    res = {"W": W, "H": H, "alphas": list(ro.ALPHAS), "h_factors": list(H_FACTORS), "min_hot_days": MIN_HOT_DAYS,
           "rules": list(RULES), "n_boot": ro.N_BOOT, "rng_seed": 20261119,
           "weighted_rule": "Angelopoulos et al. 2024 (arXiv 2208.02814v4) Prop. 2: inf{lam: (sum_i w(X_i) L_i(lam) "
                            "+ w(x) B) / (sum_i w(X_i) + w(x)) <= alpha}, B = 1, kernel w, w(x) = 1",
           "deployment_covariate": "mean over the 7 deployment days with the actual weather (perfect forecast)",
           "settings": {}}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in cfs if s == S)
        if len(seeds) != 10:
            raise RuntimeError(f"{S}: {len(seeds)} seeds")
        C = [cfs[(S, sd)] for sd in seeds]
        c = cov[S]
        names = sorted(C[0]["runs"]["E"]["lam0"]["daily"])
        if names != c["buildings"]:
            raise RuntimeError(f"{S}: building order differs between cf records and covariates")
        temp = np.asarray(c["temp"], float); load = np.asarray(c["est_load"], float)
        D = ar.n_days(C[0], "E")
        if D != len(temp) or D != load.shape[1]:
            raise RuntimeError(f"{S}: {D} record days, covariates {len(temp)} / {load.shape}")
        starts = list(range(0, D - W - H + 1))
        dl = wl[S]["daily_eval"]
        v = np.array([np.mean(dl["load"][s + W:s + W + H]) for s in starts])
        cuts = np.quantile(np.tile(v, len(seeds)), [1 / 3, 2 / 3])
        tert = np.digitize(v, cuts)
        o = {"seeds": seeds, "n_windows": len(starts), "n_buildings": len(names), "load_tertile_cuts": cuts.tolist(),
             "covariate_checks": {k: c[k] for k in ("temp_check_max_abs_diff",)},
             "daily_r2_est_vs_ideal_median": float(np.median(c["daily_r2_est_vs_ideal"])),
             "corr_est_load_temp_median": float(np.median(c["corr_est_load_temp"])), "families": {}}
        for fam, prefix in FAMILIES.items():
            recs = [as_rolling(cf, prefix) for cf in C]
            per = [seed_records(r, starts, temp, load, tert) for r in recs]
            fo = {"diagnostics": {}, "rules": {}}
            for rule in RULES:
                dd = [x for _, dg in per for x in dg[rule]]
                fo["diagnostics"][rule] = diag_summary(dd)
            ws = [x for _, dg in per for x in dg["standard"]]
            fo["diagnostics"]["shift"] = {
                "temp_shift_sd_mean": float(np.mean([x["temp_shift_sd"] for x in ws])),
                "load_shift_sd_mean": float(np.mean([x["load_shift_sd"] for x in ws]))}
            for rule in RULES:
                fo["rules"][rule] = {}
                for a in ro.ALPHAS:
                    rows_s = [rw[rule][a] for rw, _ in per]
                    allrows = [x for rr in rows_s for x in rr]
                    point = metrics_ext(allrows, a)
                    e = {"point": point, "block_boot95": boot(rows_s, a, rng)}
                    sel = {}
                    for x in allrows:
                        key = f"lam{x['k']}" + ("" if x["cert"] else " (abstain)")
                        sel[key] = sel.get(key, 0) + 1 / len(allrows)
                    e["selected"] = dict(sorted(sel.items(), key=lambda kv: -kv[1]))
                    if rule == "standard":
                        rp = ref[S]["families"][fam]["crc"][str(a)]["point"]
                        diff = max(abs(rp[k] - point[k]) for k in rp)
                        if diff > 1e-12:
                            raise RuntimeError(f"{S} {fam} a={a}: standard differs from ANALYSIS_R1 ({diff})")
                        e["matches_ANALYSIS_R1_max_abs_diff"] = diff
                    else:
                        base = [rw["standard"][a] for rw, _ in per]
                        p0 = metrics_ext([x for rr in base for x in rr], a)
                        e["paired_minus_standard"] = {
                            "point": {k: point[k] - p0[k] for k in DIFF_KEYS if k in point and k in p0},
                            "block_boot95": boot(rows_s, a, rng, ref=base)}
                    fo["rules"][rule][str(a)] = e
            o["families"][fam] = fo
            print(f"{S} {fam} done", flush=True)
        res["settings"][S] = o
    os.makedirs(os.path.dirname(out_f), exist_ok=True)
    json.dump(res, open(out_f, "w"), indent=1)

    for S, o in res["settings"].items():
        for fam, fo in o["families"].items():
            print(f"\n=== {S} {fam}  shift {fo['diagnostics']['shift']}")
            for rule in RULES:
                dg = fo["diagnostics"][rule]
                print(f"  {rule:12s} ESS mean {dg['ess_mean']:.1f} q10 {dg['ess_q10']:.1f} floor mean "
                      f"{dg['floor_mean']:.3f} q90 {dg['floor_q90']:.3f} infeasible {dg['share_infeasible']}")
            for a in ("0.1", "0.2", "0.3"):
                for rule in RULES:
                    p = fo["rules"][rule][a]["point"]; ci = fo["rules"][rule][a]["block_boot95"]
                    pd = fo["rules"][rule][a].get("paired_minus_standard")
                    extra = ""
                    if pd:
                        b = pd["block_boot95"]
                        extra = (f" | d_hit {pd['point'].get('hit', float('nan')):+.3f} {b.get('hit')} d_risk "
                                 f"{pd['point']['risk_all']:+.4f} {b['risk_all']} d_cost {pd['point']['cost_all']:+.4f}"
                                 f" {b['cost_all']}")
                    print(f"  a={a} {rule:12s} cert {p['cert_rate']:.3f} hit {p.get('hit', float('nan')):.3f} "
                          f"hit_hi {p.get('hit_high', float('nan')):.3f} risk {p['risk_all']:.4f} cost "
                          f"{p['cost_all']:.4f} Rb {p['R_bound_est']:.4f} {ci['R_bound_est']} worst_exc "
                          f"{p.get('worst_exceed', float('nan')):.3f}{extra}")
    print("written", out_f)


if __name__ == "__main__":
    main()
