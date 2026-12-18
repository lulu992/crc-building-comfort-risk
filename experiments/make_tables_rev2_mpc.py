"""Table and LaTeX macros of the MPC reference family (second revision, reviewer 2 comment 5), from MPC_R2.json only.

Inputs: results_rev2/MPC_R2.json and MPC_R2_nobat.json (experiments/rev2_mpc_analyze.py, the second with
--suffix=_nobat: cooling-only MPC, battery idle).
Outputs (paper_el/tables/): macros_r2_mpc.tex, tab_r2_mpc.tex (alpha = 0.20, ideal and estimated load),
tab_r2_mpc_alpha.tex (alpha = 0.10 and 0.30, ideal load), tab_r2_mpc_nobat.tex (alpha = 0.20, MPC with and without
battery control) and, when MPC_R2.json has realised-state results, tab_r2_mpc_realised.tex.
Cooling-only macros carry Nb after Mpc (\\rvMpcNb...); realised-state macros are \\rvMpcRs<Setting><Source><Metric>
and \\rvMpcRsSac<Setting><Source><Metric>.

Macro names: \\rvMpc<Setting><Source><Rule><Alpha><Metric>, e.g. \\rvMpcTIdealPbTwentyWorst; Source Ideal / Est;
Rule Dist (district CRC) / Pb (per-building split-calibrated fallback) / SacDist / SacPb (SAC-blend reference from the
first revision); fixed members \\rvMpcFix<Setting><Theta><Metric> with Theta Zero, Quarter, Half, ThreeQuarter, One,
OneQuarter, OneHalf. Rates are percentages without the % sign; risks and costs three decimals.

Run: python experiments/make_tables_rev2_mpc.py results_rev2 paper_el/tables
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from make_tables_rev1 import Macros, AL  # noqa: E402

SRC = {"ideal": "Ideal", "est": "Est", "self": "Self"}
TH = {"0.00": "Zero", "0.25": "Quarter", "0.50": "Half", "0.75": "ThreeQuarter", "1.00": "One", "1.25": "OneQuarter",
      "1.50": "OneHalf"}


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def pc(x):
    return "--" if x is None else f"{100 * x:.0f}\\%"


def row_dist(p_ro, p_b):
    """district rule: rev1_offline.metrics point + building-level point."""
    return {"Cert": p_ro["cert_rate"], "Hit": p_ro.get("hit"), "Risk": p_ro["risk_all"], "Cost": p_ro["cost_all"],
            "Worst": p_b["worst_bldg_longrun"], "Bhit": p_b["bhit_all"], "Abst": p_ro.get("abstain_risk")}


def row_pb(p, abst):
    return {"Cert": p["bcert_rate"], "Hit": p.get("bhit_cert"), "Risk": p["risk_all"], "Cost": p["cost_all"],
            "Worst": p["worst_bldg_longrun"], "Bhit": p["bhit_all"], "Abst": abst}


VARIANTS = (("_fc_nobat", "FcNb", "cooling only, forecasts at decision time"),
            ("_nobat", "Nb", "cooling only, perfect forecasts"),
            ("_fc", "Fc", "cooling and battery, forecasts at decision time"),
            ("", "", "cooling and battery, perfect forecasts (upper bound)"))


def info_tables(src, out, M):
    """Information comparison (reviewer 2, comment 5): the four MPC variants side by side at alpha = 0.20 with the ideal-
    load anchor, district CRC and per-building fallback, counterfactual and realised state, and the share of the cost
    advantage over the SAC blend that survives with forecasts at the decision time. Written only when all four summary
    files exist (MPC_R2<suffix>.json)."""
    files = {suf: os.path.join(src, f"MPC_R2{suf}.json") for suf, _, _ in VARIANTS}
    if not all(os.path.isfile(f) for f in files.values()):
        print("info tables skipped: missing", [f for f in files.values() if not os.path.isfile(f)])
        return
    V = {suf: json.load(open(f)) for suf, f in files.items()}
    commits = {(suf, S): R["settings"][S]["mpc_commit"] for suf, R in V.items() for S in R["settings"]}
    if len(set(commits.values())) != 1:
        raise RuntimeError(f"MPC summaries from different code versions: {commits}")
    for suf, R in V.items():
        if R.get("suffix", "") != suf:
            raise RuntimeError(f"MPC_R2{suf}.json has suffix {R.get('suffix')!r}")
    cell = {}
    for S in ("M", "T"):
        for suf, tag, _ in VARIANTS:
            so = V[suf]["settings"][S]["sources"]["ideal"]
            e = so["alphas"]["0.2"]
            d = row_dist(e["district"]["point_ro_metrics"], e["district"]["point"])
            pb = row_pb(e["pb_split"]["point"], e["pb_split"]["abstain_building_week_risk"])
            rs = V[suf]["settings"][S].get("realised", {}).get("ideal", {}).get("mpc_district_crc")
            cell[(S, suf)] = {"Dist": d, "Pb": pb, "Rs": rs}
            if tag:                                   # the perfect-forecast battery macros already exist (rvMpc...)
                for k in ("Risk", "Cost", "Worst"):
                    M.add(f"rvMpcV{tag}{S}DistTwenty{k}", f"{d[k]:.3f}")
                    M.add(f"rvMpcV{tag}{S}PbTwenty{k}", f"{pb[k]:.3f}")
                for k in ("Cert", "Hit"):                 # main-text Table 1 row of the forecast MPC family
                    M.add(f"rvMpcV{tag}{S}DistTwenty{k}", f"{100 * d[k]:.0f}")
                if rs:
                    M.add(f"rvMpcV{tag}{S}RsTwentyRisk", f"{rs['risk_all']:.3f}")
                    M.add(f"rvMpcV{tag}{S}RsTwentyCost", f"{rs['cost_all']:.3f}")
        sac = V[""]["settings"][S]["sources"]["ideal"]["sac_reference"]["district_crc"]["0.2"]["cost_all"]
        for suf, tag in (("_fc", "Fc"), ("_fc_nobat", "FcNb")):
            perf = "" if suf == "_fc" else "_nobat"
            adv_p = sac - cell[(S, perf)]["Dist"]["Cost"]
            adv_f = sac - cell[(S, suf)]["Dist"]["Cost"]
            M.add(f"rvMpcSurv{tag}{S}", f"{100 * adv_f / adv_p:.0f}" if adv_p > 0 else "--")
    L = ["% generated by experiments/make_tables_rev2_mpc.py -- do not edit", "\\begin{tabular}{@{}llrrrrrrrr@{}}",
         "\\toprule",
         " & & \\multicolumn{4}{c}{Cooling only} & \\multicolumn{4}{c}{Cooling and battery}\\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}",
         " & & \\multicolumn{2}{c}{Forecasts} & \\multicolumn{2}{c}{Perfect} & \\multicolumn{2}{c}{Forecasts}"
         " & \\multicolumn{2}{c}{Perfect}\\\\",
         "Set. & Rule & Risk & Cost & Risk & Cost & Risk & Cost & Risk & Cost\\\\", "\\midrule"]
    for S in ("M", "T"):
        first = True
        for key, lab in (("Dist", "district CRC"), ("Pb", "per-building fallback"), ("Rs", "district CRC, realised")):
            cells = []
            for suf, _, _ in VARIANTS:
                v = cell[(S, suf)][key]
                if key == "Rs":
                    cells += [f3(v["risk_all"]) if v else "--", f3(v["cost_all"]) if v else "--"]
                else:
                    cells += [f3(v["Risk"]), f3(v["Cost"])]
            L.append(f"{S if first else ''} & {lab} & " + " & ".join(cells) + "\\\\")
            first = False
        L.append("\\midrule" if S == "M" else "\\bottomrule")
    L.append("\\end{tabular}")
    open(os.path.join(out, "tab_r2_mpc_info.tex"), "w").write("\n".join(L) + "\n")


def main():
    src, out = sys.argv[1:3]
    R = json.load(open(os.path.join(src, "MPC_R2.json")))
    Rn = json.load(open(os.path.join(src, "MPC_R2_nobat.json")))
    if R.get("suffix", "") != "" or Rn.get("suffix") != "_nobat":
        raise RuntimeError("MPC_R2.json must be the full MPC and MPC_R2_nobat.json the cooling-only MPC")
    for S in R["settings"]:
        if R["settings"][S]["mpc_commit"] != Rn["settings"][S]["mpc_commit"]:
            raise RuntimeError(f"{S}: MPC_R2.json and MPC_R2_nobat.json from different code versions")
    M = Macros()
    rows = {}
    nrows = {}
    for S, o in Rn["settings"].items():
        for s, so in o["sources"].items():
            e = so["alphas"]["0.2"]
            for rule, v in (("Dist", row_dist(e["district"]["point_ro_metrics"], e["district"]["point"])),
                            ("Pb", row_pb(e["pb_split"]["point"], e["pb_split"]["abstain_building_week_risk"]))):
                nrows[(S, s, rule)] = v
                for k in ("Risk", "Cost", "Worst"):
                    M.add(f"rvMpcNb{S}{SRC[s]}{rule}Twenty{k}", f"{v[k]:.3f}")
            if s == "ideal":
                fx = so["fixed"]["mpc_th0.50"]
                M.add(f"rvMpcNbFix{S}HalfRisk", f"{fx['risk']:.3f}"); M.add(f"rvMpcNbFix{S}HalfCost", f"{fx['cost']:.3f}")
    for S, o in R["settings"].items():
        for s, rs in o.get("realised", {}).items():
            m, ref = rs["mpc_district_crc"], rs["sac_district_crc"]
            for pre, v in ((f"rvMpcRs{S}{SRC[s]}", {"Cert": m["cert_rate"], "Hit": m.get("hit"), "Risk": m["risk_all"],
                                                   "Cost": m["cost_all"], "Worst": m["worst_bldg_longrun"],
                                                   "Bhit": m["bhit_all"]}),
                           (f"rvMpcRsSac{S}{SRC[s]}", {"Cert": ref["cert_rate"], "Hit": ref["dist_hit_all"],
                                                      "Risk": ref["risk_all"], "Cost": ref["cost_all"],
                                                      "Worst": ref["worst_bldg_longrun"], "Bhit": ref["bhit_all"]})):
                for k, x in v.items():
                    if x is not None:
                        M.add(pre + k, f"{100 * x:.0f}" if k in ("Cert", "Hit", "Bhit") else f"{x:.3f}")
    for S, o in R["settings"].items():
        for s, so in o["sources"].items():
            for a, e in so["alphas"].items():
                al = AL[a]                                   # keys "0.1", "0.2", "0.3" as written by rev2_mpc_analyze
                ref = so["sac_reference"]
                rr = {"Dist": row_dist(e["district"]["point_ro_metrics"], e["district"]["point"]),
                      "Pb": row_pb(e["pb_split"]["point"], e["pb_split"]["abstain_building_week_risk"])}
                if s != "self":
                    rr["SacDist"] = row_dist(ref["district_crc"][a], ref["district_composed"][a])
                    rr["SacPb"] = row_pb(ref["pb_split"][a], None)
                for rule, v in rr.items():
                    pre = f"rvMpc{S}{SRC[s]}{rule}{al}"
                    for k, x in v.items():
                        if x is None:
                            continue
                        M.add(pre + k, f"{100 * x:.0f}" if k in ("Cert", "Hit", "Bhit") else f"{x:.3f}")
                    rows[(S, s, a, rule)] = v
            if s == "ideal":
                for name, fx in so["fixed"].items():
                    if name.startswith("mpc_th"):
                        t = TH[name[len("mpc_th"):]]
                        M.add(f"rvMpcFix{S}{t}Risk", f"{fx['risk']:.3f}")
                        M.add(f"rvMpcFix{S}{t}Cost", f"{fx['cost']:.3f}")
                        M.add(f"rvMpcFix{S}{t}Worst", f"{fx['worst_bldg_longrun']:.3f}")
        c = o["controller"]
        ms = [v["lp_ms_per_building_hour"] for v in c.values()]
        M.add(f"rvMpc{S}LpMs", f"{sum(ms) / len(ms):.1f}")
        er = [v["one_step_T_err_rmse"] for v in c.values()]
        M.add(f"rvMpc{S}OneStepErrMin", f"{min(er):.2f}"); M.add(f"rvMpc{S}OneStepErrMax", f"{max(er):.2f}")
        b = o["sac_bench"]
        nb = len(next(iter(o["sources"].values()))["alphas"]["0.2"]["district"]["per_building"]["risk"])
        sac_ms = max(b["ms_per_district_step"] - b["env_ms_per_step"], 0.0) / nb
        M.add(f"rvMpc{S}SacMs", f"{sac_ms:.2f}")
    os.makedirs(out, exist_ok=True)
    info_tables(src, out, M)                  # adds its macros before the macro file is written
    with open(os.path.join(out, "macros_r2_mpc.tex"), "w") as f:
        f.write("% generated by experiments/make_tables_rev2_mpc.py -- do not edit\n" + "\n".join(M.lines) + "\n")

    label = {"SacDist": "SAC blend, district CRC", "Dist": "MPC family, district CRC",
             "SacPb": "SAC blend, per-building fallback", "Pb": "MPC family, per-building fallback",
             "SelfDist": "MPC only, district CRC", "SelfPb": "MPC only, per-building CRC"}
    L = ["% generated by experiments/make_tables_rev2_mpc.py -- do not edit", "\\begin{tabular}{@{}lllrrrrrrr@{}}",
         "\\toprule",
         "Set. & Load & Family and rule & Cert. & Hit & Risk & Cost & Worst & Bldg hit & Fallback risk\\\\",
         "\\midrule"]
    for S in ("M", "T"):
        first = True
        for s in ("ideal", "est"):
            for rule in ("SacDist", "Dist", "SacPb", "Pb"):
                v = rows[(S, s, "0.2", rule)]
                L.append(f"{S if first else ''} & {('ideal' if s == 'ideal' else 'estimate') if rule == 'SacDist' else ''}"
                         f" & {label[rule]} & {pc(v['Cert'])} & {pc(v['Hit'])} & {f3(v['Risk'])} & {f3(v['Cost'])} & "
                         f"{f3(v['Worst'])} & {pc(v['Bhit'])} & {f3(v['Abst'])}\\\\")
                first = False
        for rule in ("Dist", "Pb"):
            v = rows[(S, "self", "0.2", rule)]
            L.append(f" & -- & {label['Self' + rule]} & {pc(v['Cert'])} & {pc(v['Hit'])} & {f3(v['Risk'])} & "
                     f"{f3(v['Cost'])} & {f3(v['Worst'])} & {pc(v['Bhit'])} & {f3(v['Abst'])}\\\\")
        fx = R["settings"][S]["sources"]["ideal"]["fixed"]
        for th in ("0.00", "0.50", "1.00", "1.50"):
            v = fx[f"mpc_th{th}"]
            L.append(f" & & MPC, $\\theta={float(th):g}$\\,$^\\circ$C, unchanged & -- & -- & {f3(v['risk'])} & "
                     f"{f3(v['cost'])} & {f3(v['worst_bldg_longrun'])} & -- & --\\\\")
        L.append("\\midrule" if S == "M" else "\\bottomrule")
    L.append("\\end{tabular}")
    open(os.path.join(out, "tab_r2_mpc.tex"), "w").write("\n".join(L) + "\n")

    L = ["% generated by experiments/make_tables_rev2_mpc.py -- do not edit", "\\begin{tabular}{@{}llrrrrrrrr@{}}",
         "\\toprule",
         " & & \\multicolumn{4}{c}{$\\alpha=0.10$} & \\multicolumn{4}{c}{$\\alpha=0.30$}\\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}",
         "Set. & Family and rule & Cert. & Risk & Cost & Worst & Cert. & Risk & Cost & Worst\\\\", "\\midrule"]
    for S in ("M", "T"):
        first = True
        for rule in ("SacDist", "Dist", "SacPb", "Pb"):
            cells = []
            for a in ("0.1", "0.3"):
                v = rows[(S, "ideal", a, rule)]
                cells += [pc(v["Cert"]), f3(v["Risk"]), f3(v["Cost"]), f3(v["Worst"])]
            L.append(f"{S if first else ''} & {label[rule]} & " + " & ".join(cells) + "\\\\")
            first = False
        L.append("\\midrule" if S == "M" else "\\bottomrule")
    L.append("\\end{tabular}")
    open(os.path.join(out, "tab_r2_mpc_alpha.tex"), "w").write("\n".join(L) + "\n")

    L = ["% generated by experiments/make_tables_rev2_mpc.py -- do not edit", "\\begin{tabular}{@{}llrrrrrr@{}}",
         "\\toprule",
         " & & \\multicolumn{3}{c}{Cooling and battery} & \\multicolumn{3}{c}{Cooling only}\\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
         "Set. & Family and rule & Risk & Cost & Worst & Risk & Cost & Worst\\\\", "\\midrule"]
    for S in ("M", "T"):
        first = True
        for s, rule, lab in (("ideal", "Dist", "MPC family, district CRC"), ("ideal", "Pb", "MPC family, per-building fallback"),
                             ("self", "Dist", "MPC only, district CRC"), ("self", "Pb", "MPC only, per-building CRC")):
            a, b = rows[(S, s, "0.2", rule)], nrows[(S, s, rule)]
            L.append(f"{S if first else ''} & {lab} & {f3(a['Risk'])} & {f3(a['Cost'])} & {f3(a['Worst'])} & "
                     f"{f3(b['Risk'])} & {f3(b['Cost'])} & {f3(b['Worst'])}\\\\")
            first = False
        L.append("\\midrule" if S == "M" else "\\bottomrule")
    L.append("\\end{tabular}")
    open(os.path.join(out, "tab_r2_mpc_nobat.tex"), "w").write("\n".join(L) + "\n")

    if all("realised" in o for o in R["settings"].values()):
        L = ["% generated by experiments/make_tables_rev2_mpc.py -- do not edit", "\\begin{tabular}{@{}lllrrrrrr@{}}",
             "\\toprule", "Set. & Load & Family & Cert. & Hit & Risk & Cost & Worst & Bldg hit\\\\", "\\midrule"]
        for S in ("M", "T"):
            first = True
            for s in ("ideal", "est"):
                rs = R["settings"][S]["realised"][s]
                m, ref = rs["mpc_district_crc"], rs["sac_district_crc"]
                for lab, v in (("SAC blend (ten seeds)", (ref["cert_rate"], ref["dist_hit_all"], ref["risk_all"],
                                                          ref["cost_all"], ref["worst_bldg_longrun"], ref["bhit_all"])),
                               ("MPC family", (m["cert_rate"], m.get("hit"), m["risk_all"], m["cost_all"],
                                               m["worst_bldg_longrun"], m["bhit_all"]))):
                    L.append(f"{S if first else ''} & {('ideal' if s == 'ideal' else 'estimate') if lab.startswith('SAC') else ''}"
                             f" & {lab} & {pc(v[0])} & {pc(v[1])} & {f3(v[2])} & {f3(v[3])} & {f3(v[4])} & {pc(v[5])}\\\\")
                    first = False
            L.append("\\midrule" if S == "M" else "\\bottomrule")
        L.append("\\end{tabular}")
        open(os.path.join(out, "tab_r2_mpc_realised.tex"), "w").write("\n".join(L) + "\n")
    print("written", len(M.lines), "macros")


if __name__ == "__main__":
    main()
