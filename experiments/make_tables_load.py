"""Table of cooling-load estimators for July-August (rev1_tsfm_timesfm.py and, if present, the Chronos-2 run).

Inputs : <res_dir>/timesfm_{M,T}_metrics.json, optional <res_dir>/chronos_{M,T}_metrics.json (same layout:
         metrics_julaug[method][pooled|mean_building|worst_building])
Output : <tab_dir>/tab_r1_load.tex
Run: python experiments/make_tables_load.py results_rev1 paper_el/tables
"""
import json
import os
import sys

ROWS = [("timesfm", "ridge", "Ridge on weather, calendar, occupancy (used)", "no"),
        ("timesfm", "ridge_lag_da", "Ridge + load of previous days (day-ahead)", "yes"),
        ("timesfm", "timesfm_cov", "TimesFM 2.5 + covariates (day-ahead)", "yes"),
        ("timesfm", "timesfm", "TimesFM 2.5, load history only (day-ahead)", "yes"),
        ("chronos", "chronos_cov", "Chronos-2 + covariates (day-ahead)", "yes"),
        ("chronos", "chronos_cov_ft", "Chronos-2 + covariates, fine-tuned on June (day-ahead)", "yes"),
        ("chronos", "chronos", "Chronos-2, load history only (day-ahead)", "yes")]


def main():
    res, tab = sys.argv[1:3]
    data = {}
    for src in ("timesfm", "chronos"):
        for S in ("M", "T"):
            f = os.path.join(res, f"{src}_{S}_metrics.json")
            if os.path.exists(f):
                data[(src, S)] = json.load(open(f))["metrics_julaug"]
    L = [r"\begin{tabular}{@{}lcrrrrrr@{}}", r"\toprule",
         r" & Metered & \multicolumn{3}{c}{M} & \multicolumn{3}{c}{T}\\", r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"Estimator & load & Pooled $R^2$ & Mean $R^2$ & Worst $R^2$ & Pooled $R^2$ & Mean $R^2$ & Worst $R^2$\\",
         r"\midrule"]
    for src, key, label, metered in ROWS:
        cells = []
        for S in ("M", "T"):
            m = data.get((src, S), {}).get(key)
            if m is None:
                cells += ["--"] * 3
            else:
                cells += [f"{m['pooled']['r2']:.3f}", f"{m['mean_building']['r2']:.3f}",
                          f"{m['worst_building']['r2']:.3f}"]
        if all(c == "--" for c in cells):
            continue
        L.append(f"{label} & {metered} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tab, "tab_r1_load.tex"), "w").write("\n".join(L) + "\n")
    print("rows:", len(L) - 8)


if __name__ == "__main__":
    main()
