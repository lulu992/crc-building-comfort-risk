"""LaTeX tables for the ERE manuscript, generated from results_holdout/ANALYSIS.json so that no number is
typed by hand. Run after analyze_holdout.py:

    python experiments/make_tables_ere.py [results_holdout] [paper_ere/tables]
"""
import json
import os
import sys

import numpy as np

SETTING_NAME = {"S1": "S1 (3 buildings, cross-record)", "S2": "S2 (6 buildings, within-season)"}
BASE_ORDER = ["SAC (grid-only)", "Lagrangian SAC", "Shielded SAC", "Demand-follow anchor", "RBC"]


def ms(x, d=3):
    x = np.asarray(x, float)
    return f"${x.mean():.{d}f}\\pm{x.std(ddof=1):.{d}f}$" if len(x) > 1 else f"${x.mean():.{d}f}$"


def m(x, d=3):
    return f"${np.mean(x):.{d}f}$"


def comfort_table(an, alphas=("0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3")):
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Setting & Controller & Risk on A & Risk on B & Seeds $\le\alpha$ & Cost on B & Peak on B \\",
             r"\midrule"]
    for s in sorted(an):
        a = an[s]
        first = True
        for name in BASE_ORDER:
            vb = a["baselines_B"][name]; va = a["baselines_A"][name]
            lines.append(f"{s if first else ''} & {name} & {m([v['risk'] for v in va])} & "
                         f"{ms([v['risk'] for v in vb])} & -- & {m([v['cost'] for v in vb])} & "
                         f"{m([v['peak'] for v in vb])} \\\\")
            first = False
        lines.append(r"\cmidrule(l){2-7}")
        for al in alphas:
            rows = a["comfort"][al]
            nf = sum(r["feasible"] for r in rows)
            n = len(rows)
            ok = sum(r["risk_B"] <= float(al) + 1e-12 for r in rows)
            label = f"CRC pooled, $\\alpha={float(al):g}$"
            if nf == 0:
                lines.append(f" & {label} & \\multicolumn{{5}}{{l}}{{\\emph{{infeasible on A in {n}/{n} seeds: "
                             f"no certificate, anchor deployed}}}} \\\\")
                continue
            note = "" if nf == n else f"$^{{\\dagger}}$"
            lines.append(f" & {label}{note} & {m([r['risk_A_cal'] for r in rows])} & {ms([r['risk_B'] for r in rows])} & "
                         f"{ok}/{n} & {m([r['cost_B'] for r in rows])} & {m([r['peak_B'] for r in rows])} \\\\")
        lines.append(r"\midrule" if s != sorted(an)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def perbuilding_table(an, alphas=("0.2", "0.25", "0.3")):
    lines = [r"\begin{tabular}{llc" + "cc" * len(alphas) + "}", r"\toprule",
             r"& & Anchor risk & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\alpha={float(a):g}$}}" for a in alphas) + r" \\",
             " ".join(f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(alphas))),
             r"Setting & Building & on B & " + " & ".join(["pooled & per-bldg"] * len(alphas)) + r" \\", r"\midrule"]
    for s in sorted(an):
        a = an[s]
        blds = sorted(a["comfort"][alphas[0]][0]["cond"])
        anchor = a["perbuilding_anchor_B"]
        for j, b in enumerate(blds):
            cells = []
            for al in alphas:
                rows = a["comfort"][al]
                pooled = [r["pooled_bldg_risk_B"][b] for r in rows]
                perb = [r["cond"][b]["risk_B"] for r in rows]
                infe = sum(not r["cond"][b]["feasible"] for r in rows)
                star = "$^{\\ddagger}$" if infe else ""
                cells += [f"{np.mean(pooled):.3f}", f"{np.mean(perb):.3f}{star}"]
            lines.append(f"{s if j == 0 else ''} & {b.replace('Building_', 'B')} & {np.mean(anchor[b]):.3f} & "
                         + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if s != sorted(an)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def savings_table(an, alphas=("0.1", "0.2")):
    lines = [r"\begin{tabular}{llcccccccc}", r"\toprule",
             r"& & \multicolumn{3}{c}{Saving (mean / min)} & & \multicolumn{4}{c}{Coverage on B of a floor set on A} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){7-10}",
             r"Setting & Reference & A mean & B mean & B min & $1-\alpha$ & Conformal $\hat s$ & Gaussian & Mean & LOBO \\",
             r"\midrule"]
    for s in sorted(an):
        sv = an[s]["savings"]
        first = True
        for ref, rname in (("nocontrol", "no control"), ("rbc", "RBC")):
            r = sv[ref]
            for k, al in enumerate(alphas):
                lv = r["levels"][al]
                f = lv["conformal"]["floor"]
                fs = f"{f:.3f}" if np.isfinite(f) else r"$-\infty$"
                head = (f"{SETTING_NAME[s].split(' (')[0] if first else ''} & {rname if k == 0 else ''} & "
                        + (f"{r['A_mean']:.3f} & {r['B_mean']:.3f} & {r['B_min']:.3f}" if k == 0 else " & & "))
                lines.append(f"{head} & {1 - float(al):.2f} & {fs} ({lv['conformal']['coverage_B']:.2f}) & "
                             f"{lv['gaussian']['coverage_B']:.2f} & {lv['mean']['coverage_B']:.2f} & "
                             f"{lv['conformal_lobo_pooled']:.2f} \\\\")
                first = False
        lines.append(r"\midrule" if s != sorted(an)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def block_table(an, alphas=("0.15", "0.2", "0.3")):
    lines = [r"\begin{tabular}{ll" + "c" * len(alphas) + "}", r"\toprule",
             r"Setting & Block length & " + " & ".join(f"$\\alpha={float(a):g}$" for a in alphas) + r" \\", r"\midrule"]
    for s in sorted(an):
        bs = an[s]["block_sensitivity"]
        for j, bd in enumerate(sorted(bs, key=int)):
            cells = [ms(bs[bd][al]) for al in alphas]
            lines.append(f"{s if j == 0 else ''} & {bd} d & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if s != sorted(an)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def macros(an):
    """Numbers quoted in the running text, as LaTeX macros."""
    out = {}
    for s, tag in (("S1", "SOne"), ("S2", "STwo")):
        if s not in an:
            continue
        a = an[s]
        sac = a["baselines_B"]["SAC (grid-only)"]; lag = a["baselines_B"]["Lagrangian SAC"]
        lagA = a["baselines_A"]["Lagrangian SAC"]
        out[f"res{tag}SACcost"] = f"{np.mean([v['cost'] for v in sac]):.2f}"
        out[f"res{tag}SACrisk"] = f"{np.mean([v['risk'] for v in sac]):.2f}"
        out[f"res{tag}LagA"] = f"{np.mean([v['risk'] for v in lagA]):.3f}"
        out[f"res{tag}LagB"] = f"{np.mean([v['risk'] for v in lag]):.3f}"
        out[f"res{tag}LagBsd"] = f"{np.std([v['risk'] for v in lag], ddof=1):.3f}"
        out[f"res{tag}LagBcost"] = f"{np.mean([v['cost'] for v in lag]):.3f}"
        for al, nm in (("0.25", "twentyfive"), ("0.3", "thirty")):
            rows = a["comfort"][al]
            out[f"res{tag}CRC{nm}"] = f"{np.mean([r['risk_B'] for r in rows]):.3f}"
            out[f"res{tag}CRC{nm}cost"] = f"{np.mean([r['cost_B'] for r in rows]):.3f}"
        sv = a["savings"]
        out[f"res{tag}SavB"] = f"{sv['nocontrol']['B_mean']:.3f}"
        out[f"res{tag}SavA"] = f"{sv['nocontrol']['A_mean']:.3f}"
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(out.items()))


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results_holdout"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "paper_ere/tables"
    os.makedirs(outdir, exist_ok=True)
    an = json.load(open(os.path.join(results_dir, "ANALYSIS.json")))
    for name, fn in (("tab_comfort", comfort_table), ("tab_perbuilding", perbuilding_table),
                     ("tab_savings", savings_table), ("tab_blocks", block_table)):
        with open(os.path.join(outdir, name + ".tex"), "w") as f:
            f.write("% generated by experiments/make_tables_ere.py from ANALYSIS.json - do not edit by hand\n")
            f.write(fn(an) + "\n")
    with open(os.path.join(outdir, "macros.tex"), "w") as f:
        f.write("% generated by experiments/make_tables_ere.py from ANALYSIS.json - do not edit by hand\n")
        f.write(macros(an) + "\n")
    print("tables written to", outdir)


if __name__ == "__main__":
    main()
