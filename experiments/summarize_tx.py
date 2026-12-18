"""Headline numbers of setting T (Texas) next to setting M, read from the two ANALYSIS.json files written by
analyze_rolling.py. Nothing is typed by hand. Writes <T dir>/SUMMARY_T_vs_M.md and prints it.

Run: python experiments/summarize_tx.py results_rolling results_tx
"""
import json
import os
import sys

import numpy as np

MARGIN_BINS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 1.0))   # as make_tables_v2.py
ALPHAS = ("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")
BASE = ["Grid-only SAC", "Comfort-weighted SAC", "Shielded SAC", "Demand-follow anchor", "BasicRBC"]


def f(x, d=3):
    return "--" if x is None else f"{x:.{d}f}"


def pct(x):
    return "--" if x is None else f"{100 * x:.0f}%"


def margin_hits(a):
    pts = [p for W in a["rolling"] for v in a["rolling"][W].values() for p in v["margins_hits"]]
    out = []
    for lo, hi in MARGIN_BINS:
        sel = [h for m_, h in pts if lo <= m_ < hi]
        out.append((len(sel), float(np.mean(sel)) if sel else None))
    neg = [h for m_, h in pts if m_ < 0]
    return out, (len(neg), float(np.mean(neg)) if neg else None)


def section(a, s):
    L = [f"### Setting {s}: seeds {a['seeds']}, buildings {len(a['fixed']['0.2'][0]['bldg_risk'])}, "
         f"anchor gain {a['anchor_gain_chosen']} (training-period violation by gain: "
         + ", ".join(f"{g}: {v:.3f}" for g, v in (a.get('anchor_train_violation') or {}).items()) + ")", ""]
    fc = a["facts"]
    L.append(f"Rolling configurations with E[L*1(cert)] <= alpha: **{fc['n_configs_bounded']}/{fc['n_configs']}** "
             f"(never certified: {fc['n_configs_never_certified']}).")
    worst = max(((v["risk_times_cert_mean"] - float(al), W, al) for W, pa in a["rolling"].items() for al, v in pa.items()))
    L.append(f"Largest E[L*1(cert)] - alpha over configs: {worst[0]:+.4f} (W={worst[1]}, alpha={worst[2]}).")
    L.append(f"Reference (no-control, ideal load) comfort risk: cal {a['reference_comfort']['cal']:.4f}, "
             f"dep {a['reference_comfort']['dep']:.4f}. Non-monotone share of calibration loss curves: "
             f"{a['nonmonotone_share_cal']:.3f}.")
    L += ["", "Rolling windows (pooled CRC), all W:", "",
          "| W | alpha | cert rate (1-abstention) | E[L*1c] | E[L|cert] | week hit rate (cert) | some bldg > alpha (cert) "
          "| per-bldg CRC cert | per-bldg hit | plug-in env hit | plug-in raw hit |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for W, pa in a["rolling"].items():
        for al in ALPHAS:
            v = pa[al]
            L.append(f"| {W} | {al} | {f(v['cert_rate'], 2)} | {f(v['risk_times_cert_mean'])} | {f(v['risk_mean_certified'])} | "
                     f"{pct(v['hit_rate_certified'])} | {pct(v['max_bldg_exceed_rate_certified'])} | {f(v['perb_cert_rate'], 2)} | "
                     f"{pct(v['perb_hit_rate_certified'])} | {pct(v['plugin_env_hit_rate'])} | {pct(v['plugin_raw_hit_rate'])} |")
    mh, neg = margin_hits(a)
    L += ["", "Per-week hit rate of certified deployments by margin (alpha - window floor), all W and alpha pooled: "
          + "; ".join(f"[{lo:.2f},{hi if hi < 1 else 'inf'}): {pct(h)} (n={n})" for (lo, hi), (n, h) in zip(MARGIN_BINS, mh))
          + (f"; negative margin: {pct(neg[1])} (n={neg[0]})" if neg[0] else ""), ""]
    L += ["Fixed split (calibrate first month, deploy second):", "",
          "| alpha | certified seeds | lambda-hat | risk dep. | worst bldg dep. (mean over seeds) | cost dep. | per-bldg CRC worst bldg |",
          "|---|---|---|---|---|---|---|"]
    for al in ALPHAS:
        rows = a["fixed"][al]
        L.append(f"| {al} | {sum(r['certified'] for r in rows)}/{len(rows)} | {a['lambda_hat_by_seed'][al]} | "
                 f"{np.mean([r['risk'] for r in rows]):.3f} | {np.mean([max(r['bldg_risk']) for r in rows]):.3f} | "
                 f"{np.mean([r['cost'] for r in rows]):.3f} | {np.mean([max(p['risk'] for p in r['perb']) for r in rows]):.3f} |")
    L += ["", "Baselines (fixed split; risk cal. = first month, dep. = second month):", "",
          "| controller | risk cal. | risk dep. | worst bldg dep. | cost dep. |", "|---|---|---|---|---|"]
    for name in BASE + sorted(k for k in a["baselines"] if k.startswith("Lagrangian")):
        rows = a["baselines"][name]
        L.append(f"| {name} | {np.mean([r['risk_cal'] for r in rows]):.3f} | {np.mean([r['risk_dep'] for r in rows]):.3f} | "
                 f"{np.mean([r['max_bldg_dep'] for r in rows]):.3f} | {np.mean([r['cost_dep'] for r in rows]):.3f} |")
    L += ["", "Anchor gains (seed 0): " + "; ".join(
        f"g={g}: cal {v['risk_cal']:.3f}, dep {v['risk_dep']:.3f}, cost {v['cost_dep']:.3f}, floor {v['floor']:.3f}"
        for g, v in a["anchor_gains"].items()), ""]
    sv = a["savings_split"]
    L.append(f"Savings vs no-control reference (split-sample, lambda at alpha=0.2 on odd days, floor on even days, "
             f"n={sv['n_floor_units']}): cal mean {sv['cal_mean']:.3f}, dep mean {sv['dep_mean']:.3f}; " + "; ".join(
                 f"1-alpha={1 - float(al):.2f}: floor {v['floor']:.3f}, coverage {v['cov']:.3f} (Gaussian {v['gauss_cov']:.3f}, "
                 f"mean {v['mean_cov']:.3f})" for al, v in sorted(sv["levels"].items(), key=lambda x: float(x[0]))))
    for ref in ("nocontrol", "basic_rbc"):
        s_ = a["savings_fixed"][ref]
        L.append(f"Savings vs {ref} (fixed split, deployed CRC alpha=0.2): daily cal mean {s_['daily_cal_mean']:.3f}, "
                 f"dep mean {s_['daily_dep_mean']:.3f}; 90% floor {s_['levels']['0.1']['floor']:.3f}, "
                 f"coverage {s_['levels']['0.1']['cov']:.3f}; per-building dep mean min {min(s_['bldg_dep']):.3f}.")
    lg = a.get("lagrangian") or {}
    if lg:
        L += ["", "Lagrangian SAC: " + "; ".join(
            f"tau={t}: training final rate {lg[f'train_final_rate_{t}']:.3f}, deterministic policy on training month "
            f"{lg.get(f'train_det_risk_{t}', float('nan')):.3f}, deployment weeks (W=14 starts) risk {lg[f'14_{t}']['risk_mean']:.3f}, "
            f"weeks meeting tau {pct(lg[f'14_{t}']['hit_rate'])}" for t in ("0.1", "0.2"))]
    ab = a.get("ablation_noop") or {}
    if ab:
        L += ["", "Do-nothing ablation vs SAC blend:", "",
              "| alpha | SAC blend fixed (lambda; risk; cost) | do-nothing fixed (lambda; risk; cost) | "
              "SAC blend W=14 (cert; hit; risk|cert; cost|cert) | do-nothing W=14 (cert; hit; risk|cert; cost|cert) |",
              "|---|---|---|---|---|"]
        for al in ALPHAS:
            rows = a["fixed"][al]; v = ab["fixed"][al]; w = ab["rolling14"][al]; r14 = a["rolling"]["14"][al]
            lam = sorted({r["lambda"] for r in rows})
            L.append(f"| {al} | {lam}; {np.mean([r['risk'] for r in rows]):.3f}; {np.mean([r['cost'] for r in rows]):.3f} | "
                     f"{v['lambda'] if v['certified'] else 'abstain'}; {v['risk']:.3f}; {v['cost']:.3f} | "
                     f"{f(r14['cert_rate'], 2)}; {pct(r14['hit_rate_certified'])}; {f(r14['risk_mean_certified'])}; "
                     f"{f(r14['cost_mean_certified'])} | {f(w['cert_rate'], 2)}; {pct(w['hit_rate'])}; {f(w['risk_cert'])}; "
                     f"{f(w['cost_cert'])} |")
    return L


def main():
    dm = sys.argv[1] if len(sys.argv) > 1 else "results_rolling"
    dt = sys.argv[2] if len(sys.argv) > 2 else "results_tx"
    am = json.load(open(os.path.join(dm, "ANALYSIS.json")))
    at = json.load(open(os.path.join(dt, "ANALYSIS.json")))
    L = ["# Setting T (Texas, tx_travis_county_neighborhood) next to setting M",
         "", f"Generated by experiments/summarize_tx.py from {dm}/ANALYSIS.json and {dt}/ANALYSIS.json. "
         "Cost for T = grid-import energy (no price signal in the dataset); cost for M = CityLearn price-weighted cost.", ""]
    L += section(at["T"], "T") + ["", ""] + section(am["M"], "M")
    out = "\n".join(L) + "\n"
    open(os.path.join(dt, "SUMMARY_T_vs_M.md"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
