"""Cost-matched comparison for rev1_weighted_analyze.py (offline, no simulation).

Question: at a target alpha, does a covariate rule (weighted CRC or hot-day subset) do better than simply running the
standard CRC at a tighter level alpha' <= alpha that spends the same cost? For each setting, family and target alpha in
(0.1, 0.2, 0.3), the standard CRC is run at alpha' on a grid (step 0.0025 from alpha - 0.10 to alpha); every rule's
deployed weeks are scored against the TARGET alpha: share of weeks with district risk <= alpha (all weeks, and weeks
of the high-load tertile), mean risk, mean cost, certification rate. The alpha' whose cost_all is closest to the rule's
cost_all is reported with the paired block-bootstrap difference (rule minus cost-matched standard), rng 20261120.

Run: python experiments/rev1_weighted_costmatch.py <rev1_dir> <covariates_json> <weather_load_json> <out_json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
import rev1_weighted_analyze as wa  # noqa: E402
from rev1_analyze import as_rolling  # noqa: E402
from rev1_ladder_analyze import load_cf  # noqa: E402

EPS = 1e-12
TARGETS = (0.10, 0.20, 0.30)
RULES = ("wtemp_h1", "wload_h1", "hot_temp", "hot_load")


def rows_for(r, starts, temp, load, tert, alphas):
    nl = ar.n_lam(r)
    wk = {k: [ro.week_stats(r, f"lam{k}", s) for s in starts] for k in range(nl)}
    out = {}
    for j, s in enumerate(starts):
        raw3 = ar.loss_cube(r, "E", s, s + ro.W)
        E3 = ar.envelope(raw3); E = E3.reshape(-1, nl)
        specs, _ = wa.window_rules(E3, temp, load, s)
        for a in alphas:
            k = ar.crc(E, a)
            kk = nl - 1 if k is None else k
            out.setdefault(("std", a), []).append((k is not None, wk[kk][j][0], wk[kk][j][2], int(tert[j])))
        for a in TARGETS:
            for rule in RULES:
                wts, wt, mask = specs[rule]
                k = wa.weighted_crc(E, wts.reshape(-1), wt, a) if wts is not None else ar.crc(E3[mask], a)
                kk = nl - 1 if k is None else k
                out.setdefault((rule, a), []).append((k is not None, wk[kk][j][0], wk[kk][j][2], int(tert[j])))
    return out


def summ(rows, target):
    c = np.array([x[0] for x in rows]); rk = np.array([x[1] for x in rows]); co = np.array([x[2] for x in rows])
    t = np.array([x[3] for x in rows])
    ok = rk <= target + EPS
    return {"cert_rate": float(c.mean()), "risk_all": float(rk.mean()), "cost_all": float(co.mean()),
            "share_ok": float(ok.mean()),
            "share_ok_high": float(ok[t == 2].mean()) if (t == 2).any() else float("nan"),
            "share_ok_low": float(ok[t == 0].mean()) if (t == 0).any() else float("nan")}


def paired(a_s, b_s, target, rng, n_blocks=6, block=7):
    S = len(a_s)
    def d(ss, bb):
        A = [a_s[i][b * block + t] for i in ss for b in bb for t in range(block)]
        B = [b_s[i][b * block + t] for i in ss for b in bb for t in range(block)]
        x, y = summ(A, target), summ(B, target)
        return {k: x[k] - y[k] for k in x}
    pt = d(range(S), range(n_blocks))
    dr = [d(rng.integers(0, S, size=S), rng.integers(0, n_blocks, size=n_blocks)) for _ in range(ro.N_BOOT)]
    out = {}
    for k in pt:                      # resamples without a week of the stratum are dropped (count reported)
        v = np.array([x[k] for x in dr]); v = v[~np.isnan(v)]
        out[k] = {"mean": pt[k], "n_valid": int(len(v)),
                  "ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) > ro.N_BOOT // 2
                  else None}
    return out


def main():
    d, cov_f, wl_f, out_f = sys.argv[1:5]
    cov = json.load(open(cov_f))["settings"]; wl = json.load(open(wl_f))
    rng = np.random.default_rng(20261120)
    cfs = load_cf(d)
    grid = sorted({round(t - 0.0025 * i, 4) for t in TARGETS for i in range(41) if t - 0.0025 * i > 0.004})
    res = {"targets": list(TARGETS), "alpha_grid": grid, "n_boot": ro.N_BOOT, "rng_seed": 20261120, "settings": {}}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in cfs if s == S)
        C = [cfs[(S, sd)] for sd in seeds]
        temp = np.asarray(cov[S]["temp"], float); load = np.asarray(cov[S]["est_load"], float)
        D = ar.n_days(C[0], "E"); starts = list(range(0, D - ro.W - ro.H + 1))
        v = np.array([np.mean(wl[S]["daily_eval"]["load"][s + ro.W:s + ro.W + ro.H]) for s in starts])
        tert = np.digitize(v, np.quantile(np.tile(v, len(seeds)), [1 / 3, 2 / 3]))
        res["settings"][S] = {}
        for fam, prefix in wa.FAMILIES.items():
            per = [rows_for(as_rolling(cf, prefix), starts, temp, load, tert, grid) for cf in C]
            fo = {}
            for t in TARGETS:
                std_curve = {a: summ([x for p in per for x in p[("std", a)]], t) for a in grid if a <= t + 1e-9}
                to = {"standard_at_target": std_curve[t], "standard_curve": {str(a): v for a, v in std_curve.items()}}
                for rule in RULES:
                    rs = summ([x for p in per for x in p[(rule, t)]], t)
                    a_m = min(std_curve, key=lambda a: (abs(std_curve[a]["cost_all"] - rs["cost_all"]), -a))
                    to[rule] = {"rule": rs, "matched_alpha": a_m, "matched_standard": std_curve[a_m],
                                "paired_rule_minus_matched": paired([p[(rule, t)] for p in per],
                                                                    [p[("std", a_m)] for p in per], t, rng)}
                fo[str(t)] = to
            res["settings"][S][fam] = fo
            print(f"{S} {fam} done", flush=True)
    json.dump(res, open(out_f, "w"), indent=1)
    for S, so in res["settings"].items():
        for fam, fo in so.items():
            for t, to in fo.items():
                s0 = to["standard_at_target"]
                print(f"{S} {fam} a={t} standard: ok {s0['share_ok']:.3f} okH {s0['share_ok_high']:.3f} "
                      f"risk {s0['risk_all']:.4f} cost {s0['cost_all']:.4f}")
                for rule in RULES:
                    e = to[rule]; r_, m_ = e["rule"], e["matched_standard"]; p = e["paired_rule_minus_matched"]
                    print(f"   {rule:9s} ok {r_['share_ok']:.3f} okH {r_['share_ok_high']:.3f} risk {r_['risk_all']:.4f} "
                          f"cost {r_['cost_all']:.4f} | std@{e['matched_alpha']}: ok {m_['share_ok']:.3f} okH "
                          f"{m_['share_ok_high']:.3f} risk {m_['risk_all']:.4f} cost {m_['cost_all']:.4f} | d_ok "
                          f"{p['share_ok']['mean']:+.3f} {p['share_ok']['ci95']} d_okH {p['share_ok_high']['mean']:+.3f} "
                          f"{p['share_ok_high']['ci95']} d_cost {p['cost_all']['mean']:+.4f} d_risk "
                          f"{p['risk_all']['mean']:+.4f} {p['risk_all']['ci95']}")
    print("written", out_f)


if __name__ == "__main__":
    main()
