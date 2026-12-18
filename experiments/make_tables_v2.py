"""Tables and text macros for the ERE manuscript from results_rolling/ANALYSIS.json (v2 protocol, settings M and X)
and, when present next to it, results_tx/ANALYSIS.json (setting T, Texas), results_tx/WEATHER.json and
results_tx_nomonth/ANALYSIS_nomonth.json (the no-month diagnostic of setting T).
No number in the manuscript is typed by hand.

Run: python experiments/make_tables_v2.py [results_rolling] [paper_ere/tables]
"""
import json
import os
import sys

import numpy as np

import string

NAMES = {"M": "M", "X": "X", "T": "T"}
ROLL_NAME = {"M": "M", "X": "M3", "T": "T"}  # X rolled within R2 = 3-building subset of the same record
ORDER = ("M", "X", "T")
LETTERS = string.ascii_uppercase


def order(an):
    """Settings in manuscript order: M, X (rolled as M3), T."""
    return [s for s in ORDER if s in an]
BASE = ["Grid-only SAC", "Comfort-weighted SAC", "Shielded SAC", "Demand-follow anchor", "BasicRBC"]


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def sf3(x):
    """three decimals with a typographic minus sign"""
    return f"{x:.3f}".replace("-", "$-$")


def f2(x):
    return "--" if x is None else f"{x:.2f}"


def mean(rows, k):
    return float(np.mean([r[k] for r in rows]))


def fixed_table(an, alphas=("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")):
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Setting & Controller & Certified & Risk (cal.) & Risk (dep.) & Worst bldg (dep.) & Cost (dep.) \\",
         r"\midrule"]
    for s in order(an):
        a = an[s]; first = True
        nm = (EXTRA.get("nomonth") or {}).get("no_month", {}) if s == "T" and not EXTRA.get("t_uniform") else {}
        nm_rows = {"Comfort-weighted SAC": "cw_sac", "Lagrangian SAC, threshold 0.1": "lagr_0.1",
                   "Lagrangian SAC, threshold 0.2": "lagr_0.2"}
        for name in BASE + sorted(k for k in a["baselines"] if k.startswith("Lagrangian")):
            if nm.get(nm_rows.get(name)):
                # setting T: these controllers are reported with the month removed from the observation (tab_nomonth)
                v = nm[nm_rows[name]]["mean"]
                L.append(f"{s if first else ''} & {name}$^{{\\dagger}}$ & -- & {v['risk_july']:.3f} & {v['risk_aug']:.3f} & "
                         f"{v['worst_bldg_aug']:.3f} & {v['cost_aug']:.3f} \\\\")
                first = False
                continue
            rows = a["baselines"][name]
            L.append(f"{s if first else ''} & {name} & -- & {mean(rows, 'risk_cal'):.3f} & {mean(rows, 'risk_dep'):.3f} & "
                     f"{mean(rows, 'max_bldg_dep'):.3f} & {mean(rows, 'cost_dep'):.3f} \\\\")
            first = False
        L.append(r"\cmidrule(l){2-7}")
        for al in alphas:
            rows = a["fixed"][al]
            nc = sum(r["certified"] for r in rows); n = len(rows)
            lam = sorted({r["lambda"] for r in rows})
            lam_s = "/".join(f"{x:.1f}" for x in lam)
            if nc == 0:
                L.append(f" & CRC, $\\alpha={float(al):g}$ (abstains; anchor) & 0/{n} & -- & {mean(rows, 'risk'):.3f} & "
                         f"{np.mean([max(r['bldg_risk']) for r in rows]):.3f} & {mean(rows, 'cost'):.3f} \\\\")
                continue
            L.append(f" & CRC, $\\alpha={float(al):g}$ ($\\hat\\lambda={lam_s}$) & {nc}/{n} & {mean(rows, 'cal_env_risk'):.3f} & "
                     f"{mean(rows, 'risk'):.3f} & {np.mean([max(r['bldg_risk']) for r in rows]):.3f} & {mean(rows, 'cost'):.3f} \\\\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def rolling_table(an, W="14", alphas=("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")):
    L = [r"\begin{tabular}{llcccccccc}", r"\toprule",
         r"& & \multicolumn{6}{c}{Pooled CRC} & \multicolumn{2}{c}{Per-building CRC} \\",
         r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}",
         r"Setting & $\alpha$ & Cert. & $R_{\mathrm{bound}}$ & $R_{\mathrm{cert}}$ & "
         r"Deployed & Weeks $\le\alpha$ & Some bldg $>\alpha$ & Cert. & Weeks $\le\alpha$ \\",
         r"\midrule"]
    for s in order(an):
        pa = an[s]["rolling"][W]
        for j, al in enumerate(alphas):
            v = pa[al]
            L.append(f"{ROLL_NAME[s] if j == 0 else ''} & {float(al):g} & {f2(v['cert_rate'])} & {f3(v['risk_times_cert_mean'])} & "
                     f"{f3(v['risk_mean_certified'])} & {f3(v['risk_mean_deployed'])} & "
                     f"{f2(v['hit_rate_certified'])} & {f2(v['max_bldg_exceed_rate_certified'])} & "
                     f"{f2(v['perb_cert_rate'])} & {f2(v['perb_hit_rate_certified'])} \\\\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def window_table(an, alphas=("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")):
    Ws = ("7", "14", "28")
    L = [r"\begin{tabular}{ll" + "ccc" * len(Ws) + "}", r"\toprule",
         r"& & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$W={w}$ d}}" for w in Ws) + r" \\",
         " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(Ws))),
         r"Setting & $\alpha$ & " + " & ".join([r"cert. & $R_{\mathrm{bound}}$ & $\le\alpha$"] * len(Ws)) + r" \\",
         r"\midrule"]
    for s in order(an):
        for j, al in enumerate(alphas):
            cells = []
            for W in Ws:
                v = an[s]["rolling"][W][al]
                cells += [f2(v["cert_rate"]), f3(v["risk_times_cert_mean"]), f2(v["hit_rate_certified"])]
            L.append(f"{ROLL_NAME[s] if j == 0 else ''} & {float(al):g} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


MARGIN_BINS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 1.0))


def margin_hits(an, s):
    pts = [p for W in an[s]["rolling"] for al, v in an[s]["rolling"][W].items() for p in v["margins_hits"]]
    out = []
    for lo, hi in MARGIN_BINS:
        sel = [h for m_, h in pts if lo <= m_ < hi]
        out.append((len(sel), float(np.mean(sel)) if sel else None))
    return out


def margin_table(an):
    heads = [f"{lo:.2f}--{hi:.2f}" if hi < 1 else f"$\\ge{lo:.2f}$" for lo, hi in MARGIN_BINS]
    L = [r"\begin{tabular}{l" + "c" * len(MARGIN_BINS) + "}", r"\toprule",
         r"Setting & " + " & ".join(heads) + r" \\", r"\midrule"]
    for s in order(an):
        cells = [("--" if h is None else f"{100 * h:.0f}\\% ({n})") for n, h in margin_hits(an, s)]
        L.append(f"{ROLL_NAME[s]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def lagr_table(an):
    ls = an.get("M", {}).get("lagrangian_sensitivity", {})
    names = (("lr10_ep25", r"$\eta=10$, 25 episodes (main)"), ("lr3_ep25", r"$\eta=3$, 25 episodes"),
             ("lr30_ep25", r"$\eta=30$, 25 episodes"), ("lr10_ep50", r"$\eta=10$, 50 episodes"))
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Configuration & Seeds & Training rate & June (det.) & July & August & Weeks $\le0.10$ \\", r"\midrule"]
    for k, lab in names:
        if k in ls:
            v = ls[k]
            L.append(f"{lab} & {v['n_seeds']} & {v['train_final_rate']:.3f} & {v['train_det_risk']:.3f} & "
                     f"{v['july_risk']:.3f} & {v['aug_risk']:.3f} & {100 * v['week_hit']:.0f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def plugin_table(an, alphas=("0.05", "0.075", "0.1", "0.15", "0.2", "0.3")):
    L = [r"\begin{tabular}{llccccccccc}", r"\toprule",
         r"& & \multicolumn{3}{c}{CRC (envelope, $+1/(n{+}1)$)} & \multicolumn{3}{c}{Plug-in, envelope} & \multicolumn{3}{c}{Plug-in, raw loss} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Setting & $\alpha$ & sel. & $\le\alpha$ & $\mathbb{E}[L\mid\mathrm{sel}]$ & sel. & $\le\alpha$ & $\mathbb{E}[L\mid\mathrm{sel}]$ & sel. & $\le\alpha$ & $\mathbb{E}[L\mid\mathrm{sel}]$ \\",
         r"\midrule"]
    for s in order(an):
        pa = an[s]["rolling"]["14"]
        for j, al in enumerate(alphas):
            v = pa[al]
            cells = [f2(v["cert_rate"]), f2(v["hit_rate_certified"]), f3(v["risk_mean_certified"])]
            for nm in ("env", "raw"):
                cells += [f2(v[f"plugin_{nm}_sel_rate"]), f2(v[f"plugin_{nm}_hit_rate"]), f3(v[f"plugin_{nm}_cond_risk"])]
            L.append(f"{ROLL_NAME[s] if j == 0 else ''} & {float(al):g} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def ablation_table(an, alphas=("0.1", "0.15", "0.2", "0.25", "0.3")):
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"& & \multicolumn{3}{c}{SAC blend (fixed split)} & \multicolumn{3}{c}{Do-nothing blend (fixed split)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Setting & $\alpha$ & $\hat\lambda$ & Risk & Cost & $\hat\lambda$ & Risk & Cost \\", r"\midrule"]
    for s in order(an):
        ab = an[s].get("ablation_noop", {})
        if not ab:
            continue
        for j, al in enumerate(alphas):
            rows = an[s]["fixed"][al]
            lam = "/".join(f"{x:.1f}" for x in sorted({r["lambda"] for r in rows}))
            sac = (lam, f"{mean(rows, 'risk'):.3f}", f"{mean(rows, 'cost'):.3f}") if all(r["certified"] for r in rows) else ("--", f"{mean(rows, 'risk'):.3f}", f"{mean(rows, 'cost'):.3f}")
            v = ab["fixed"][al]
            no = (f"{v['lambda']:.1f}" if v["certified"] else "--", f"{v['risk']:.3f}", f"{v['cost']:.3f}")
            L.append(f"{s if j == 0 else ''} & {float(al):g} & " + " & ".join(sac + no) + r" \\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def gain_table(an):
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Setting & Anchor gain $g$ & Risk (cal.) & Risk (dep.) & Cost (dep.) & Feasibility floor \\", r"\midrule"]
    for s in order(an):
        gs = an[s]["anchor_gains"]; chosen = an[s]["anchor_gain_chosen"]
        for j, g in enumerate(sorted(gs, key=float)):
            v = gs[g]; mark = r"$^{\ast}$" if float(g) == chosen else ""
            L.append(f"{s if j == 0 else ''} & {float(g):.1f}{mark} & {v['risk_cal']:.3f} & {v['risk_dep']:.3f} & "
                     f"{v['cost_dep']:.3f} & {v['floor']:.3f} \\\\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def savings_table(an):
    L = [r"\begin{tabular}{lccccccc}", r"\toprule",
         r"& \multicolumn{2}{c}{Mean daily saving} & & \multicolumn{4}{c}{Coverage on deployment} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){5-8}",
         r"Setting & cal. & dep. & $1-\alpha$ & Conformal $\hat s$ & Conformal & Gaussian & Mean \\", r"\midrule"]
    for s in order(an):
        sv = an[s]["savings_split"]
        for j, al in enumerate(sorted(sv["levels"], key=float)):
            v = sv["levels"][al]
            head = f"{s} & {sv['cal_mean']:.3f} & {sv['dep_mean']:.3f}" if j == 0 else " & & "
            L.append(f"{head} & {1 - float(al):.2f} & {sf3(v['floor'])} & {v['cov']:.3f} & {v['gauss_cov']:.3f} & "
                     f"{v['mean_cov']:.3f} \\\\")
        L.append(r"\midrule" if s != order(an)[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


EXTRA = {}   # filled in main(): "nomonth" (ANALYSIS_nomonth.json), "weather" (WEATHER.json), "tx_selection"

NM_ARMS = (("cw_sac", "Comfort-weighted SAC", "CW", None), ("lagr_0.1", r"Lagrangian SAC, $\tau=0.10$", "LagTen", 0.1),
           ("lagr_0.2", r"Lagrangian SAC, $\tau=0.20$", "LagTwenty", 0.2))


def nomonth_table(an):
    """Setting T: learned controllers with the default observation (incl. month) and with month removed."""
    nm = EXTRA.get("nomonth")
    L = [r"\begin{tabular}{llccccccc}", r"\toprule",
         r"Controller & Observation & Seeds & June (det.) & July & August & Worst house (Aug.) & Cost (Aug.) & Weeks $\le\tau$ \\",
         r"\midrule"]
    for arm, lab, _, thr in NM_ARMS:
        for j, (var, vlab) in enumerate((("with_month", "default (with month)"), ("no_month", "month removed"))):
            v = (nm or {}).get(var, {}).get(arm)
            head = lab if j == 0 else ""
            if v is None:
                L.append(f"{head} & {vlab} & -- & -- & -- & -- & -- & -- & -- \\\\")
                continue
            mm = v["mean"]
            jun = f3(mm.get("risk_train_det"))
            wk = "--" if thr is None else f"{100 * mm[f'week_share_le_{thr:g}']:.0f}\\%"
            L.append(f"{head} & {vlab} & {v['n_seeds']} & {jun} & {mm['risk_july']:.3f} & {mm['risk_aug']:.3f} & "
                     f"{mm['worst_bldg_aug']:.3f} & {mm['cost_aug']:.3f} & {wk} \\\\")
        L.append(r"\midrule" if arm != NM_ARMS[-1][0] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def chained_table(an):
    """Chained (state-continuous) deployment against the independent-trajectory scoring of the same weeks."""
    ch = EXTRA.get("chained")
    L = [r"\begin{tabular}{llccccccccc}", r"\toprule",
         r"& & & \multicolumn{2}{c}{$R_{\mathrm{bound}}$} & \multicolumn{2}{c}{Weeks $\le\alpha$} & "
         r"\multicolumn{2}{c}{$R_{\mathrm{cert}}$} & & \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Setting & $\alpha$ & Cert. & indep. & chained & indep. & chained & indep. & chained & mean $|\Delta|$ & max $|\Delta|$ \\",
         r"\midrule"]
    if not ch:
        return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])
    sts = [s for s in ORDER if s in ch["settings"]]
    for s in sts:
        pa = ch["settings"][s]["per_alpha"]
        for j, al in enumerate(sorted(pa, key=float)):
            v = pa[al]; i, c, d = v["ind"], v["ch"], v["diff"]
            L.append(f"{ROLL_NAME[s] if j == 0 else ''} & {float(al):g} & {f2(v['cert_rate'])} & "
                     f"{f3(i['risk_times_cert_mean'])} & {f3(c['risk_times_cert_mean'])} & {f2(i['hit_rate'])} & "
                     f"{f2(c['hit_rate'])} & {f3(i['risk_cond'])} & {f3(c['risk_cond'])} & {f3(d['risk_mean_abs'])} & "
                     f"{f3(d['risk_max_abs'])} \\\\")
        L.append(r"\midrule" if s != sts[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def chained_macros(pct):
    import datetime as _dt
    ch = EXTRA.get("chained")
    m = {}
    if not ch:
        return m
    st = ch["settings"]
    m["resChNConfigs"] = str(ch["n_configs_total"]); m["resChNBounded"] = str(ch["n_bounded_chained_total"])
    m["resChNBoundedInd"] = str(ch["n_bounded_independent_total"])
    m["resChMaxExcess"] = f"{max(v['max_excess_chained'] for v in st.values()):.3f}".replace("-", "$-$")
    m["resChNWeeks"] = str(next(iter(next(iter(st.values()))["per_alpha"].values()))["n_weeks"])
    m["resChMechOK"] = "yes" if all(v["mechanics_identical_all"] for v in st.values()) else "no"
    m["resChNSims"] = str(sum(v["n_chained_sims"] for v in st.values()))
    allabs = [p["diff"]["risk_mean_abs"] for v in st.values() for p in v["per_alpha"].values()]
    allmax = [p["diff"]["risk_max_abs"] for v in st.values() for p in v["per_alpha"].values()]
    m["resChMeanAbsMax"] = f"{max(allabs):.3f}"; m["resChMeanAbsMin"] = f"{min(allabs):.3f}"
    m["resChMaxAbs"] = f"{max(allmax):.3f}"
    allp = [p for v in st.values() for p in v["per_alpha"].values()]
    sw = [p["switch_share"] for p in allp]
    m["resChSwitchMin"] = pct(min(sw)); m["resChSwitchMax"] = pct(max(sw))
    m["resChFirstDayMax"] = f"{max(p['diff']['day1_mean_abs'] for p in allp):.3f}"
    m["resChRestMax"] = f"{max(p['diff']['rest_mean_abs'] for p in allp):.3f}"
    m["resChCostDiffMax"] = f"{max(abs(p['diff']['cost_mean']) for p in allp):.3f}"
    m["resChCostAbsMax"] = f"{max(p['diff']['cost_mean_abs'] for p in allp):.3f}"
    m["resChNNegSigned"] = str(sum(p["diff"]["risk_mean"] < 0 for p in allp))
    m["resChNHitToMiss"] = str(sum(p["diff"]["n_hit_to_miss"] for p in allp))
    m["resChNMissToHit"] = str(sum(p["diff"]["n_miss_to_hit"] for p in allp))
    for s, v in st.items():
        pa = v["per_alpha"]
        m[f"resCh{s}NBounded"] = str(v["n_bounded_chained"])
        m[f"resCh{s}MaxExcess"] = f"{v['max_excess_chained']:.3f}".replace("-", "$-$")
        ab = [p["diff"]["risk_mean_abs"] for p in pa.values()]
        m[f"resCh{s}MeanAbsMax"] = f"{max(ab):.3f}"
        m[f"resCh{s}MeanSignedMin"] = f"{min(p['diff']['risk_mean'] for p in pa.values()):+.3f}".replace("-", "$-$")
        m[f"resCh{s}MeanSignedMax"] = f"{max(p['diff']['risk_mean'] for p in pa.values()):+.3f}".replace("-", "$-$")
        m[f"resCh{s}DayOneAbsMax"] = f"{max(p['diff']['day1_mean_abs'] for p in pa.values()):.3f}"
        m[f"resCh{s}RestAbsMax"] = f"{max(p['diff']['rest_mean_abs'] for p in pa.values()):.3f}"
        m[f"resCh{s}HitToMiss"] = str(sum(p["diff"]["n_hit_to_miss"] for p in pa.values()))
        m[f"resCh{s}MissToHit"] = str(sum(p["diff"]["n_miss_to_hit"] for p in pa.values()))
        m[f"resCh{s}NCertWeeks"] = str(int(round(sum(p["cert_rate"] * p["n_weeks"] for p in pa.values()))))
        # certified weeks whose hit/miss status differs between the two scorings, when they are one calendar week
        for al, tag in (("0.1", "Ten"), ("0.15", "Fifteen")):
            fl = [r for r in v["rows"].get(al, []) if r["certified"]
                  and (r["ind_risk"] <= float(al) + 1e-12) != (r["ch_risk"] <= float(al) + 1e-12)]
            if fl and len({r["start"] for r in fl}) == 1:
                d0 = _dt.date(2023, 7, 1) + _dt.timedelta(days=int(fl[0]["start"]))
                m[f"resCh{s}{tag}FlipDate"] = f"{d0.day}~{d0:%B}"
                m[f"resCh{s}{tag}FlipN"] = str(len(fl))
                m[f"resCh{s}{tag}FlipLam"] = "/".join(f"{x:.1f}" for x in sorted({r["lambda"] for r in fl}))
                m[f"resCh{s}{tag}FlipInd"] = f"{np.mean([r['ind_risk'] for r in fl]):.3f}"
                m[f"resCh{s}{tag}FlipCh"] = f"{np.mean([r['ch_risk'] for r in fl]):.3f}"
        for al, tag in (("0.05", "Five"), ("0.075", "SevenFive"), ("0.1", "Ten"), ("0.15", "Fifteen"),
                        ("0.2", "Twenty"), ("0.25", "TwentyFive"), ("0.3", "Thirty")):
            if al not in pa:
                continue
            p = pa[al]
            for q, nm in (("ind", "Ind"), ("ch", "Ch")):
                x = p[q]
                m[f"resCh{s}{tag}{nm}ELc"] = f3(x["risk_times_cert_mean"])
                m[f"resCh{s}{tag}{nm}HitPct"] = "--" if x["hit_rate"] is None else pct(x["hit_rate"])
                m[f"resCh{s}{tag}{nm}Cond"] = f3(x["risk_cond"])
                m[f"resCh{s}{tag}{nm}CostCert"] = f3(x["cost_cert"])
                m[f"resCh{s}{tag}{nm}SavCertPct"] = "--" if x["saving_cert"] is None else pct(x["saving_cert"])
                m[f"resCh{s}{tag}{nm}Deployed"] = f3(x["deployed_mean"])
            m[f"resCh{s}{tag}Cert"] = f2(p["cert_rate"]); m[f"resCh{s}{tag}CertPct"] = pct(p["cert_rate"])
            m[f"resCh{s}{tag}CostDiff"] = f"{p['diff']['cost_mean']:+.3f}".replace("-", "$-$")
            m[f"resCh{s}{tag}Switch"] = pct(p["switch_share"])
        if "sliding_stored" in v:
            dE = [abs(v["sliding_fresh"][a]["risk_times_cert_mean"] - v["sliding_stored"][a]["risk_times_cert_mean"]) for a in pa]
            dH = [abs(v["sliding_fresh"][a]["hit_rate_certified"] - v["sliding_stored"][a]["hit_rate_certified"])
                  for a in pa if v["sliding_fresh"][a]["hit_rate_certified"] is not None
                  and v["sliding_stored"][a]["hit_rate_certified"] is not None]
            dC = [abs(v["sliding_fresh"][a]["cert_rate"] - v["sliding_stored"][a]["cert_rate"]) for a in pa]
            m[f"resCh{s}RetrainELcMax"] = f"{max(dE):.3f}"; m[f"resCh{s}RetrainHitMaxPct"] = pct(max(dH)) if dH else "--"
            m[f"resCh{s}RetrainCertMax"] = f"{max(dC):.2f}"
            m[f"resCh{s}RetrainNBounded"] = str(sum(v["sliding_fresh"][a]["risk_times_cert_mean"] <= float(a) + 1e-12 for a in pa))
    return m


def extra_macros(an, pct, spct):
    m = {}
    for s in order(an):
        a = an[s]; f = a["facts"]
        m[f"res{s}NConfigs"] = str(f["n_configs"]); m[f"res{s}NConfigsBounded"] = str(f["n_configs_bounded"])
        m[f"res{s}NConfigsNever"] = str(f["n_configs_never_certified"])
        exc = [v["risk_times_cert_mean"] - float(al) for pa in a["rolling"].values() for al, v in pa.items()]
        m[f"res{s}MaxExcess"] = f"{max(exc):.3f}".replace("-", "$-$")
        nb = len(a["fixed"]["0.2"][0]["bldg_risk"])
        m[f"res{s}NBldg"] = str(nb)
        cp, a0, a1 = a["fixed_split"]["cal"]; dp, b0, b1 = a["fixed_split"]["dep"]
        m[f"res{s}UnitsCal"] = str(nb * (a1 - a0))
        m[f"res{s}UnitsDep"] = str(nb * (b1 - b0)) if b1 is not None else "--"
        tv = a.get("anchor_train_violation") or {}
        g = f"{a['anchor_gain_chosen']:g}"
        for k in (g, f"{a['anchor_gain_chosen']:.1f}"):
            if k in tv:
                m[f"res{s}AnchorTrainViol"] = f"{tv[k]:.3f}"
        hits = [v["hit_rate_certified"] for pa in a["rolling"].values() for v in pa.values() if v["hit_rate_certified"] is not None]
        m[f"res{s}RollHitMinPct"] = pct(min(hits)); m[f"res{s}RollHitMaxPct"] = pct(max(hits))
        h14 = [v["hit_rate_certified"] for v in a["rolling"]["14"].values() if v["hit_rate_certified"] is not None]
        m[f"res{s}RollFourteenHitMinPct"] = pct(min(h14))
        cr = [v["cert_rate"] for pa in a["rolling"].values() for v in pa.values()]
        m[f"res{s}RollCertMin"] = f"{min(cr):.2f}"
        sm = [v["max_bldg_exceed_rate_certified"] for v in a["rolling"]["14"].values() if v["max_bldg_exceed_rate_certified"] is not None]
        m[f"res{s}RollFourteenSomeMinPct"] = pct(min(sm))
        for al, tag in (("0.15", "Fifteen"), ("0.2", "Twenty"), ("0.3", "Thirty")):
            rows = a["fixed"][al]; p = f[f"perb_{al}"]
            m[f"res{s}Pb{tag}WorstPerb"] = f"{np.mean([max(q['risk'] for q in r['perb']) for r in rows]):.3f}"
            m[f"res{s}Pb{tag}CertPairs"] = str(sum(x["perb_cert_seeds"] for x in p))
            m[f"res{s}Pb{tag}ExceedPairs"] = str(sum(x["perb_exceed_seeds"] for x in p))
            m[f"res{s}Pb{tag}NeverCert"] = str(sum(x["perb_cert_seeds"] == 0 for x in p))
            m[f"res{s}Pb{tag}PooledOver"] = str(sum(x["pooled"] > float(al) + 1e-12 for x in p))
            m[f"res{s}Pb{tag}PerbOver"] = str(sum(x["perb"] > float(al) + 1e-12 for x in p))
            m[f"res{s}Pb{tag}PooledMax"] = f"{max(x['pooled'] for x in p):.2f}"
            m[f"res{s}Pb{tag}PerbMax"] = f"{max(x['perb'] for x in p):.2f}"
        sv = a["savings_fixed"]["nocontrol"]
        m[f"res{s}SavBldgDepMinPct"] = spct(min(sv["bldg_dep"]))
        m[f"res{s}SavBldgDepNeg"] = str(sum(x < 0 for x in sv["bldg_dep"]))
        m[f"res{s}SavCovNinetyPctFixed"] = pct(sv["levels"]["0.1"]["cov"])
        sp = a["savings_split"]
        for al, tag in (("0.05", "NinetyFive"), ("0.2", "Eighty")):
            m[f"res{s}SplitFloor{tag}Pct"] = spct(sp["levels"][al]["floor"])
        if "basic_rbc" in a["savings_fixed"]:
            rb = a["savings_fixed"]["basic_rbc"]
            m[f"res{s}SavRbcDepPct"] = pct(rb["daily_dep_mean"])
            m[f"res{s}SavRbcFloorNinetyPct"] = spct(rb["levels"]["0.1"]["floor"])
        fr = a["facts"]
        rk = [fr[f"fixed_{al}"]["seed_max"] for al in ("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")
              if fr[f"fixed_{al}"]["seed_max"] is not None]
        m[f"res{s}FixAllCert"] = "yes" if all(fr[f"fixed_{al}"]["n_cert"] == len(a["seeds"]) for al in
                                             ("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")) else "no"
        m[f"res{s}NonmonoPct"] = pct(a["nonmonotone_share_cal"])
    mx = [an[s]["facts"] for s in ("M", "X") if s in an]
    m["resNConfigsMMthree"] = str(sum(f["n_configs"] for f in mx))
    sel = EXTRA.get("tx_selection")
    if sel:
        m["resTNHouses"] = str(sel["n_buildings"]); m["resTNEligible"] = str(sel["n_eligible"])
        m["resTSelSeed"] = str(sel["seed"])
    w = EXTRA.get("weather")
    if w:
        for k, v in w.items():
            if isinstance(v, (int, float)):
                m["resWeather" + k] = f"{v:.1f}"
    nm = EXTRA.get("nomonth")
    if nm:
        for arm, _, tag, thr in NM_ARMS:
            for var, vt in (("with_month", "With"), ("no_month", "No")):
                v = nm.get(var, {}).get(arm)
                if v is None:
                    continue
                mm = v["mean"]; rg = v["range"]
                for k, key in (("June", "risk_train_det"), ("July", "risk_july"), ("Aug", "risk_aug"),
                               ("Worst", "worst_bldg_aug"), ("Cost", "cost_aug"), ("Weeks", "week_risk_mean")):
                    if key in mm:
                        m[f"resTNm{tag}{vt}{k}"] = f"{mm[key]:.3f}"
                        m[f"resTNm{tag}{vt}{k}Min"] = f"{rg[key][0]:.3f}"; m[f"resTNm{tag}{vt}{k}Max"] = f"{rg[key][1]:.3f}"
                for lv, lt in ((0.1, "Ten"), (0.2, "Twenty")):
                    m[f"resTNm{tag}{vt}WeekHit{lt}Pct"] = pct(mm[f"week_share_le_{lv:g}"])
                m[f"resTNm{tag}{vt}Seeds"] = str(v["n_seeds"])
        if "no_month" in nm and nm["no_month"]:
            augs = [nm["no_month"][a_]["mean"]["risk_aug"] for a_ in nm["no_month"]]
            m["resTNmAugMin"] = f"{min(augs):.3f}"; m["resTNmAugMax"] = f"{max(augs):.3f}"
            m["resTNmNArms"] = str(len(augs))
    return m


CMP_RULES = (("crc_sac", r"CRC, SAC blend (method)", "CrcSac"), ("plugin_sac", r"Plug-in, SAC blend", "PlugSac"),
             ("crc_anchor", r"CRC, scaled anchor", "CrcAnc"), ("plugin_anchor", r"Plug-in, scaled anchor", "PlugAnc"))
CMP_FIXED = (("Grid-only SAC", r"Grid-only SAC ($\lambda=0$)", "SAC"), ("Comfort-weighted SAC", "Comfort-weighted SAC", "CW"),
             ("Shielded SAC", "Shielded SAC", "Shield"),
             ("Lagrangian SAC, threshold 0.1", r"Lagrangian SAC, $\tau=0.10$", "LagTen"),
             ("Lagrangian SAC, threshold 0.2", r"Lagrangian SAC, $\tau=0.20$", "LagTwenty"),
             ("Demand-follow anchor", r"Anchor ($\lambda=1$)", "Anchor"))
CMP_TAGS = (("0.1", "Ten"), ("0.15", "Fifteen"), ("0.2", "Twenty"), ("0.25", "TwentyFive"), ("0.3", "Thirty"))


def compare_table(an, alphas=("0.1", "0.2"), settings=ORDER, rules=None, fixed=None):
    """Main comparison: selection rules and fixed controllers on the rolling deployment weeks (results_compare)."""
    cmp_ = (EXTRA.get("compare") or {}).get("settings", {})
    rules = CMP_RULES if rules is None else [r for r in CMP_RULES if r[0] in rules]
    fixed = CMP_FIXED if fixed is None else [r for r in CMP_FIXED if r[0] in fixed]
    cols = r"Cert. & $R_{\mathrm{bound}}$ & $R_{\mathrm{cert}}$ & Weeks $\le\alpha$ & Worst bldg & Cost"
    L = [r"\begin{tabular}{ll" + "cccccc" * len(alphas) + "}", r"\toprule",
         r"& & " + " & ".join(f"\\multicolumn{{6}}{{c}}{{$\\alpha={float(a):.2f}$}}" for a in alphas) + r" \\",
         " ".join(f"\\cmidrule(lr){{{3 + 6 * i}-{8 + 6 * i}}}" for i in range(len(alphas))),
         r"Setting & Rule or controller & " + " & ".join([cols] * len(alphas)) + r" \\", r"\midrule"]
    sts = [s for s in settings if s in cmp_]
    for s in sts:
        c = cmp_[s]; first = True
        for key, lab, _ in rules:
            if key not in c["select"]:
                continue
            cells = []
            for al in alphas:
                v = c["select"][key][al]
                cells += [f2(v["sel_rate"]), f3(v["bound"]), f3(v["cond"]),
                          "--" if v["hit"] is None else f"{100 * v['hit']:.0f}\\%", f3(v["worst"]), f3(v["cost_sel"])]
            L.append(f"{ROLL_NAME[s] if first else ''} & {lab} & " + " & ".join(cells) + r" \\"); first = False
        L.append(r"\cmidrule(l){2-" + str(2 + 6 * len(alphas)) + "}")
        for key, lab, _ in fixed:
            v = c["fixed"].get(key)
            if v is None:
                continue
            cells = []
            for al in alphas:
                cells += ["--", "--", f3(v["risk"]), f"{100 * v['hit'][al]:.0f}\\%", f3(v["worst"]), f3(v["cost"])]
            L.append(f" & {lab} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule" if s != sts[-1] else r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L)


def compare_table_letter(an):
    """Shortened main comparison for the Electronics Letters version: settings M and T, the method, its plug-in
    counterpart, CRC on the scaled anchor, the Lagrangian SACs and the anchor (full table: compare_table)."""
    return compare_table(an, settings=("M", "T"), rules=("crc_sac", "plugin_sac", "crc_anchor"),
                         fixed=("Lagrangian SAC, threshold 0.1", "Lagrangian SAC, threshold 0.2", "Demand-follow anchor"))


def compare_macros(pct):
    cmp_ = (EXTRA.get("compare") or {}).get("settings", {})
    m = {}
    for s, c in cmp_.items():
        for key, _, rt in CMP_RULES:
            for al, tag in CMP_TAGS:
                v = c["select"].get(key, {}).get(al)
                if v is None:
                    continue
                p = f"resCmp{s}{rt}{tag}"
                m[p + "SelPct"] = pct(v["sel_rate"])
                m[p + "Sel"] = f2(v["sel_rate"]); m[p + "Bound"] = f3(v["bound"]); m[p + "Cond"] = f3(v["cond"])
                m[p + "HitPct"] = "--" if v["hit"] is None else pct(v["hit"])
                m[p + "Worst"] = f3(v["worst"]); m[p + "Cost"] = f3(v["cost_sel"])
                m[p + "WorstExceedPct"] = "--" if v["worst_exceed"] is None else pct(v["worst_exceed"])
        for key, _, ft in CMP_FIXED:
            v = c["fixed"].get(key)
            if v is None:
                continue
            p = f"resCmp{s}Fix{ft}"
            m[p + "Risk"] = f3(v["risk"]); m[p + "Worst"] = f3(v["worst"]); m[p + "Cost"] = f3(v["cost"])
            for al, tag in CMP_TAGS:
                m[p + f"Hit{tag}Pct"] = pct(v["hit"][al])
    # summaries quoted in the abstract, introduction and conclusion
    tags = [al for al, _ in CMP_TAGS]
    two = [s for s in ("M", "X") if s in cmp_]
    if two:
        gaps = [abs(cmp_[s]["select"]["crc_sac"][al]["cost_sel"] - cmp_[s]["select"]["crc_anchor"][al]["cost_sel"])
                for s in two for al in tags]
        m["resCmpTwoThreeMaxCostGap"] = f"{max(gaps):.3f}"
        m["resCmpTwoThreeNConf"] = str(len(gaps))
        d_hit = [cmp_[s]["select"]["crc_anchor"][al]["hit"] - cmp_[s]["select"]["crc_sac"][al]["hit"]
                 for s in two for al in tags]
        m["resCmpTwoThreeAncHitGeN"] = str(sum(x >= -1e-12 for x in d_hit))
        m["resCmpTwoThreeAncHitMinDiffPct"] = pct(-min(d_hit)) if min(d_hit) < 0 else "0\\%"
    if "T" in cmp_:
        ct = cmp_["T"]["select"]
        gap = [ct["crc_anchor"][al]["cost_sel"] - ct["crc_sac"][al]["cost_sel"] for al in tags]
        m["resCmpTCostGapMin"] = f"{min(gap):.3f}"; m["resCmpTCostGapMax"] = f"{max(gap):.3f}"
        hs = [ct["crc_sac"][al]["hit"] for al in tags]; ha = [ct["crc_anchor"][al]["hit"] for al in tags]
        m["resCmpTSacHitMinPct"] = pct(min(hs)); m["resCmpTSacHitMaxPct"] = pct(max(hs))
        m["resCmpTAncHitMinPct"] = pct(min(ha)); m["resCmpTAncHitMaxPct"] = pct(max(ha))
        m["resCmpTAncHitHigherN"] = str(sum(a > b + 1e-12 for a, b in zip(ha, hs)))
        m["resCmpTNTargets"] = str(len(tags))
        ws = [ct["crc_sac"][al]["worst"] for al in tags]; wa = [ct["crc_anchor"][al]["worst"] for al in tags]
        m["resCmpTSacWorstMin"] = f3(min(ws)); m["resCmpTSacWorstMax"] = f3(max(ws))
        m["resCmpTAncWorstMin"] = f3(min(wa)); m["resCmpTAncWorstMax"] = f3(max(wa))
    drops = [c["select"][f"crc_{fam}"][al]["hit"] - c["select"][f"plugin_{fam}"][al]["hit"]
             for c in cmp_.values() for fam in ("sac", "anchor") for al in tags
             if c["select"].get(f"crc_{fam}") and c["select"][f"crc_{fam}"][al]["hit"] is not None
             and c["select"][f"plugin_{fam}"][al]["hit"] is not None]
    if drops:
        m["resCmpPlugHitDropMaxPct"] = f"{100 * max(drops):.0f}"
    lag_hits = [c["fixed"][k]["hit"][t] for c in cmp_.values()
                for k, t in (("Lagrangian SAC, threshold 0.1", "0.1"), ("Lagrangian SAC, threshold 0.2", "0.2"))
                if k in c["fixed"]]
    if lag_hits:
        m["resCmpLagWeekHitMaxPct"] = pct(max(lag_hits))
    m["resCmpNWindows"] = str(next(iter(cmp_.values()))["n_windows"]) if cmp_ else "--"
    return m


def macros(an):
    m = {}
    for s in order(an):
        a = an[s]; t = s
        b = a["baselines"]
        for name, tag in (("Grid-only SAC", "SAC"), ("Comfort-weighted SAC", "CW"), ("Shielded SAC", "Shield"),
                          ("Demand-follow anchor", "Anchor"), ("BasicRBC", "RBC")):
            m[f"res{t}{tag}Riskcal"] = f"{mean(b[name], 'risk_cal'):.3f}"
            m[f"res{t}{tag}Riskdep"] = f"{mean(b[name], 'risk_dep'):.3f}"
            m[f"res{t}{tag}Cost"] = f"{mean(b[name], 'cost_dep'):.3f}"
            m[f"res{t}{tag}Worst"] = f"{mean(b[name], 'max_bldg_dep'):.3f}"
        m[f"res{t}Gain"] = f"{a['anchor_gain_chosen']:.1f}"
        m[f"res{t}Nonmono"] = f"{100 * a['nonmonotone_share_cal']:.0f}"
        m[f"res{t}RefComfort"] = f"{max(a['reference_comfort'].values()):.4f}"
        for al, tag in (("0.1", "Ten"), ("0.15", "Fifteen"), ("0.2", "Twenty"), ("0.25", "TwentyFive"), ("0.3", "Thirty")):
            rows = a["fixed"][al]
            m[f"res{t}Fix{tag}Risk"] = f"{mean(rows, 'risk'):.3f}"
            m[f"res{t}Fix{tag}Cost"] = f"{mean(rows, 'cost'):.3f}"
            m[f"res{t}Fix{tag}Worst"] = f"{np.mean([max(r['bldg_risk']) for r in rows]):.3f}"
            m[f"res{t}Fix{tag}Cert"] = f"{sum(r['certified'] for r in rows)}"
            v = a["rolling"]["14"][al]
            m[f"res{t}Roll{tag}Cert"] = f2(v["cert_rate"])
            m[f"res{t}Roll{tag}ELc"] = f3(v["risk_times_cert_mean"])
            m[f"res{t}Roll{tag}Hit"] = f2(v["hit_rate_certified"])
            m[f"res{t}Roll{tag}Some"] = f2(v["max_bldg_exceed_rate_certified"])
            m[f"res{t}Roll{tag}PbHit"] = f2(v["perb_hit_rate_certified"])
            for k_, src in (("Cert", "cert_rate"), ("Hit", "hit_rate_certified"), ("Some", "max_bldg_exceed_rate_certified"),
                            ("PbHit", "perb_hit_rate_certified")):
                m[f"res{t}Roll{tag}{k_}Pct"] = "--" if v[src] is None else f"{100 * v[src]:.0f}\\%"
            m[f"res{t}Fix{tag}WorstPct"] = f"{100 * np.mean([max(r['bldg_risk']) for r in rows]):.0f}\\%"
        sv = a["savings_fixed"]["nocontrol"]
        m[f"res{t}SavCal"] = f"{sv['daily_cal_mean']:.3f}"
        m[f"res{t}SavDep"] = f"{sv['daily_dep_mean']:.3f}"
        m[f"res{t}SavFloorNinety"] = f"{sv['levels']['0.1']['floor']:.3f}"
        m[f"res{t}SavCovNinety"] = f"{sv['levels']['0.1']['cov']:.2f}"
        m[f"res{t}SavCovNinetyPct"] = f"{100 * sv['levels']['0.1']['cov']:.0f}\\%"
    # ---- facts that the running text quotes ----
    import datetime as _dt

    def pct(x):
        return f"{100 * x:.0f}\\%"

    def spct(x):
        """one-decimal percentage with a typographic minus sign"""
        return (f"$-${100 * abs(x):.1f}" if x < 0 else f"{100 * x:.1f}") + "\\%"

    def day_ranges(days):
        """E day index -> 'd1--d2 Month' strings (E starts on 1 July)."""
        if not days:
            return "--"
        dates = [_dt.date(2023, 7, 1) + _dt.timedelta(days=int(d)) for d in days]
        groups, cur = [], [dates[0]]
        for d in dates[1:]:
            if (d - cur[-1]).days == 1:
                cur.append(d)
            else:
                groups.append(cur); cur = [d]
        groups.append(cur)
        out = []
        for g in groups:
            if len(g) == 1:
                out.append(f"{g[0].day}~{g[0]:%B}")
            elif g[0].month == g[-1].month:
                out.append(f"{g[0].day}--{g[-1].day}~{g[0]:%B}")
            else:
                out.append(f"{g[0].day}~{g[0]:%B}--{g[-1].day}~{g[-1]:%B}")
        return " and ".join(out)

    tot, bnd, nev = 0, 0, 0
    for s in order(an):
        a = an[s]; f = a["facts"]; t = s
        tot += f["n_configs"]; bnd += f["n_configs_bounded"]; nev += f["n_configs_never_certified"]
        pairs = [(al, f[f"fixed_{al}"]) for al in ("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")]
        m[f"res{t}FixPairs"] = str(sum(v["n_cert"] for _, v in pairs))
        m[f"res{t}FixPairsExceed"] = str(sum(v["n_exceed"] for _, v in pairs))
        mins = [v["seed_min"] for _, v in pairs if v["seed_min"] is not None]
        maxs = [v["seed_max"] for _, v in pairs if v["seed_max"] is not None]
        m[f"res{t}FixSeedMin"] = f"{min(mins):.3f}"; m[f"res{t}FixSeedMax"] = f"{max(maxs):.3f}"
        fl = [v["floor"] for v in a["anchor_gains"].values()]
        m[f"res{t}FloorMin"] = f"{min(fl):.3f}"; m[f"res{t}FloorMax"] = f"{max(fl):.3f}"
        m[f"res{t}FloorRatio"] = f"{f['floor_ratio']:.1f}"
        chosen = a["anchor_gains"][str(a["anchor_gain_chosen"])] if str(a["anchor_gain_chosen"]) in a["anchor_gains"] else \
            a["anchor_gains"][f"{a['anchor_gain_chosen']:g}"]
        m[f"res{t}FloorChosen"] = f"{chosen['floor']:.3f}"
        for b, v in enumerate(chosen["bldg_cal"]):
            m[f"res{t}AnchorCalB{LETTERS[b]}"] = f"{v:.2f}"
        for al, tag in (("0.2", "Twenty"), ("0.3", "Thirty")):
            for e in f[f"perb_{al}"]:
                L_ = LETTERS[e["bldg"] - 1]
                m[f"res{t}Pb{tag}B{L_}Pooled"] = f"{e['pooled']:.2f}"
                m[f"res{t}Pb{tag}B{L_}PooledPct"] = pct(e["pooled"])
                m[f"res{t}Pb{tag}B{L_}Perb"] = f"{e['perb']:.2f}"
                m[f"res{t}Pb{tag}B{L_}CertSeeds"] = str(e["perb_cert_seeds"])
                m[f"res{t}Pb{tag}B{L_}ExceedSeeds"] = str(e["perb_exceed_seeds"])
        # tightest-target failures and window dependence
        for W, wn in (("7", "Seven"), ("14", "Fourteen"), ("28", "TwentyEight")):
            v = a["rolling"][W]["0.1"]
            m[f"res{t}RollTenHitW{wn}Pct"] = "--" if v["hit_rate_certified"] is None else pct(v["hit_rate_certified"])
        for al, tag in (("0.05", "Five"), ("0.075", "SevenFive"), ("0.1", "Ten"), ("0.15", "Fifteen")):
            v = a["rolling"]["14"][al]
            m[f"res{t}Roll{tag}Cond"] = f3(v["risk_mean_certified"])
            m[f"res{t}Roll{tag}Deployed"] = f3(v["risk_mean_deployed"])
            m[f"res{t}Roll{tag}FailWeeks"] = day_ranges(v["fail_deploy_start_days"])
        for al, tag in (("0.2", "Twenty"), ("0.3", "Thirty")):
            m[f"res{t}Roll{tag}FailWeeks"] = day_ranges(a["rolling"]["14"][al]["fail_deploy_start_days"])
        # hit rate for targets at least 0.1 above the chosen anchor's floor, over all window lengths
        thr = chosen["floor"] + 0.1
        hits = [v["hit_rate_certified"] for W, pa in a["rolling"].items() for al, v in pa.items()
                if float(al) >= thr and v["hit_rate_certified"] is not None]
        m[f"res{t}HitAboveFloorMinPct"] = pct(min(hits))
        sv = a["savings_fixed"]["nocontrol"]
        m[f"res{t}SavDepPct"] = pct(sv["daily_dep_mean"])
        m[f"res{t}SavFloorNinetyPct"] = spct(sv["levels"]["0.1"]["floor"])
        m[f"res{t}SavMeanFailPct"] = pct(1 - sv["levels"]["0.1"]["mean_cov"])
        m[f"res{t}SavCovNinetyFive"] = f"{sv['levels']['0.05']['cov']:.3f}"
        m[f"res{t}SavNcal"] = str(sv["n_cal"])
        m[f"res{t}SavSeedCovMin"] = f"{min(sv['per_seed_cov90']):.2f}"
        m[f"res{t}SavSeedCovMax"] = f"{max(sv['per_seed_cov90']):.2f}"
        m[f"res{t}RBCCostTimes"] = f"{np.mean([x['cost_dep'] for x in a['baselines']['BasicRBC']]):.1f}"
        m[f"res{t}RBCRiskTwo"] = f"{np.mean([x['risk_dep'] for x in a['baselines']['BasicRBC']]):.2f}"
    for s in order(an):
        for tag, (c, h) in an[s].get("_hotcold", {}).items():
            m[f"res{s}Anchor{tag}Cold"] = str(c); m[f"res{s}Anchor{tag}Hot"] = str(h)
            m[f"res{s}Anchor{tag}ColdPct"] = pct(c / max(c + h, 1))
    for s in order(an):
        a = an[s]
        g1 = a["anchor_gains"]["1.0"]
        m[f"res{s}GOneRiskCal"] = f"{g1['risk_cal']:.3f}"; m[f"res{s}GOneRiskDep"] = f"{g1['risk_dep']:.3f}"
        m[f"res{s}GOneCostDep"] = f"{g1['cost_dep']:.3f}"
        sp = a["savings_split"]
        m[f"res{s}SplitFloorNinetyPct"] = spct(sp["levels"]["0.1"]["floor"])
        m[f"res{s}SplitCovNinetyPct"] = pct(sp["levels"]["0.1"]["cov"])
        m[f"res{s}SplitCovNinetyFive"] = f"{sp['levels']['0.05']['cov']:.3f}"
        m[f"res{s}SplitCovEighty"] = f"{sp['levels']['0.2']['cov']:.3f}"
        m[f"res{s}SplitDepPct"] = pct(sp["dep_mean"])
        m[f"res{s}SplitMeanFailPct"] = pct(1 - sp["levels"]["0.1"]["mean_cov"])
        m[f"res{s}SplitNfloor"] = str(sp["n_floor_units"])
        m[f"res{s}SplitLambda"] = "/".join(f"{x:.1f}" for x in sp["lambda_selected"])
        for (n_, h), tag in zip(margin_hits(an, s), ("A", "B", "C", "D")):
            m[f"res{s}MarginHit{tag}Pct"] = "--" if h is None else pct(h)
    for s_ in ("M", "T"):
        lg = an.get(s_, {}).get("lagrangian", {})
        if not lg:
            continue
        b = an[s_]["baselines"]
        for t, tag in (("0.1", "Ten"), ("0.2", "Twenty")):
            rows = b[f"Lagrangian SAC, threshold {float(t):g}"]
            m[f"res{s_}Lag{tag}Riskcal"] = f"{mean(rows, 'risk_cal'):.3f}"
            m[f"res{s_}Lag{tag}Riskdep"] = f"{mean(rows, 'risk_dep'):.3f}"
            m[f"res{s_}Lag{tag}Cost"] = f"{mean(rows, 'cost_dep'):.3f}"
            m[f"res{s_}Lag{tag}Worst"] = f"{mean(rows, 'max_bldg_dep'):.3f}"
            m[f"res{s_}Lag{tag}TrainRate"] = f"{lg[f'train_final_rate_{t}']:.3f}"
            m[f"res{s_}Lag{tag}Mu"] = f"{lg[f'train_final_mu_{t}']:.1f}"
            if f"train_det_risk_{t}" in lg:
                m[f"res{s_}Lag{tag}TrainDet"] = f"{lg[f'train_det_risk_{t}']:.3f}"
            m[f"res{s_}Lag{tag}RollHitPct"] = pct(lg[f"14_{t}"]["hit_rate"])
            m[f"res{s_}Lag{tag}RollRisk"] = f"{lg[f'14_{t}']['risk_mean']:.3f}"
    fac = [mean(an[s_]["baselines"][f"Lagrangian SAC, threshold {float(t):g}"], k) / float(t)
           for s_ in ("M", "T") if an.get(s_, {}).get("lagrangian") for t in ("0.1", "0.2") for k in ("risk_cal", "risk_dep")]
    if fac:   # deployed risk over threshold, July and August of the fixed split, settings M and T
        m["resLagFactorMin"] = f"{min(fac):.1f}"; m["resLagFactorMax"] = f"{max(fac):.1f}"
    ls = an.get("M", {}).get("lagrangian_sensitivity", {})
    if ls:
        jul = [v["july_risk"] for v in ls.values()]; trd = [v["train_det_risk"] for v in ls.values()]
        m["resLagSensJulyMin"] = f"{min(jul):.3f}"; m["resLagSensJulyMax"] = f"{max(jul):.3f}"
        m["resLagSensTrainMin"] = f"{min(trd):.3f}"; m["resLagSensTrainMax"] = f"{max(trd):.3f}"
        m["resLagSensWeekMaxPct"] = pct(max(v["week_hit"] for v in ls.values()))
    for s in order(an):
        pa = an[s]["rolling"]["14"]
        for al, tag in (("0.1", "Ten"), ("0.15", "Fifteen"), ("0.2", "Twenty")):
            for nm in ("env", "raw"):
                h = pa[al][f"plugin_{nm}_hit_rate"]
                m[f"res{s}Plug{nm.capitalize()}{tag}HitPct"] = "--" if h is None else pct(h)
                m[f"res{s}Plug{nm.capitalize()}{tag}Cond"] = f3(pa[al][f"plugin_{nm}_cond_risk"])
            m[f"res{s}Roll{tag}CondCert"] = f3(pa[al]["risk_mean_certified"])
        ab = an[s].get("ablation_noop", {})
        for al, tag in (("0.15", "Fifteen"), ("0.2", "Twenty"), ("0.25", "TwentyFive"), ("0.3", "Thirty")):
            if ab:
                v = ab["fixed"][al]
                m[f"res{s}AbNoop{tag}Risk"] = f"{v['risk']:.3f}"; m[f"res{s}AbNoop{tag}Cost"] = f"{v['cost']:.3f}"
                m[f"res{s}AbNoop{tag}Lam"] = f"{v['lambda']:.1f}"
                w = ab["rolling14"][al]
                m[f"res{s}AbNoop{tag}RollHitPct"] = "--" if w["hit_rate"] is None else pct(w["hit_rate"])
                m[f"res{s}AbNoop{tag}RollCost"] = "--" if w["cost_cert"] is None else f"{w['cost_cert']:.3f}"
            rows = an[s]["fixed"][al]
            m[f"res{s}Fix{tag}LamStr"] = "/".join(f"{x:.1f}" for x in sorted({r["lambda"] for r in rows}))
            m[f"res{s}Roll{tag}CostCert"] = f3(an[s]["rolling"]["14"][al]["cost_mean_certified"])
    m["resNConfigs"] = str(tot); m["resNConfigsBounded"] = str(bnd); m["resNConfigsNever"] = str(nev)
    m.update(extra_macros(an, pct, spct))
    m.update(chained_macros(pct))
    m.update(compare_macros(pct))
    wm = EXTRA.get("t_withmonth")
    if wm:   # setting T with the default observation (incl. month): diagnostic numbers quoted in the text
        for name, tag in (("Grid-only SAC", "SAC"), ("Shielded SAC", "Shield"), ("Comfort-weighted SAC", "CW")):
            rows = wm["baselines"][name]
            m[f"resTWm{tag}Riskdep"] = f"{mean(rows, 'risk_dep'):.3f}"; m[f"resTWm{tag}Cost"] = f"{mean(rows, 'cost_dep'):.3f}"
        m["resTWmAnchorCost"] = f"{mean(wm['baselines']['Demand-follow anchor'], 'cost_dep'):.3f}"
        m["resTWmNBounded"] = str(wm["facts"]["n_configs_bounded"])
        sp = wm["savings_split"]
        m["resTWmSplitDepPct"] = pct(sp["dep_mean"]); m["resTWmSplitFloorNinetyPct"] = spct(sp["levels"]["0.1"]["floor"])
        m["resTWmRollTwentyHitPct"] = pct(wm["rolling"]["14"]["0.2"]["hit_rate_certified"])
        m["resTWmFixTwentyLamStr"] = "/".join(f"{x:.1f}" for x in sorted({r["lambda"] for r in wm["fixed"]["0.2"]}))
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items()))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results_rolling"
    out = sys.argv[2] if len(sys.argv) > 2 else "paper_ere/tables"
    os.makedirs(out, exist_ok=True)
    an = json.load(open(os.path.join(d, "ANALYSIS.json")))
    base = os.path.dirname(os.path.abspath(d))
    # setting T: the uniform no-month runs (docs/PLAN_T_texas.md amendment 4) when present, else the original runs
    tx_nm = os.path.join(base, "results_tx_nm", "ANALYSIS.json")
    tx = tx_nm if os.path.exists(tx_nm) else os.path.join(base, "results_tx", "ANALYSIS.json")
    if os.path.exists(tx):
        an.update(json.load(open(tx)))
        EXTRA["t_uniform"] = tx == tx_nm
        old_tx = os.path.join(base, "results_tx", "ANALYSIS.json")
        if tx == tx_nm and os.path.exists(old_tx):
            EXTRA["t_withmonth"] = json.load(open(old_tx))["T"]   # diagnostic only (runs with `month`)
        print("setting T from", tx)
    cmpf = os.path.join(base, "results_compare", "COMPARE.json")
    if os.path.exists(cmpf):
        EXTRA["compare"] = json.load(open(cmpf))
        print("controller comparison from", cmpf)
    ch = os.path.join(base, "results_chained", "ANALYSIS_chained.json")
    if os.path.exists(ch):
        EXTRA["chained"] = json.load(open(ch))
        print("chained deployment from", ch)
    for key, path in (("nomonth", os.path.join(base, "results_tx_nomonth", "ANALYSIS_nomonth.json")),
                      ("weather", os.path.join(base, "results_tx", "WEATHER.json")),
                      ("tx_selection", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs",
                                                    "tx_buildings.json"))):
        if os.path.exists(path):
            EXTRA[key] = json.load(open(path))
            print(key, "from", path)
    hc_path = os.path.join(d, "anchor_hotcold.json")
    if os.path.exists(hc_path):
        hc = json.load(open(hc_path))
        for st, v in hc.items():
            for k, per in v.items():
                if k == "gain":
                    continue
                c = sum(x["too_cold"] for x in per.values()); h = sum(x["too_hot"] for x in per.values())
                tag = "Cal" if k.startswith("calibration") else "Dep"
                an[st].setdefault("_hotcold", {})[tag] = (c, h)
    for name, fn in (("tab_fixed", fixed_table), ("tab_rolling", rolling_table), ("tab_windows", window_table),
                     ("tab_margin", margin_table), ("tab_lagr", lagr_table), ("tab_plugin", plugin_table),
                     ("tab_ablation", ablation_table), ("tab_nomonth", nomonth_table),
                     ("tab_chained", chained_table), ("tab_compare", compare_table),
                     ("tab_compare_el", compare_table_letter),
                     ("tab_gains", gain_table), ("tab_savings", savings_table), ("macros", macros)):
        with open(os.path.join(out, name + ".tex"), "w") as f:
            f.write("% generated by experiments/make_tables_v2.py from ANALYSIS.json - do not edit by hand\n")
            f.write(fn(an) + "\n")
    print("tables written to", out)


if __name__ == "__main__":
    main()
