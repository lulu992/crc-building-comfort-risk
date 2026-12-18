"""Tables and LaTeX macros of the first revision, from the result summaries only.

Inputs (results_rev1/): ANALYSIS_R1.json (rev1_analyze.py), OFFLINE_R1.json (rev1_offline.py), WEATHER_LOAD.json
(rev1_weather.py), prep_M.json and prep_T.json (rev1_prep.py).
Outputs (paper_el/tables/): macros_rev1.tex and tab_r1_*.tex.

Macro names: \\rv<Group><Setting><Alpha><Metric>, e.g. \\rvRSExactIdealMTwentyHit. Rates (Cert, Hit, WorstExc,
ExceedAll) are percentages without the % sign; risks and costs have three decimals.

Run: python experiments/make_tables_rev1.py results_rev1 paper_el/tables
"""
import json
import os
import sys

AL = {"0.1": "Ten", "0.15": "Fifteen", "0.2": "Twenty", "0.25": "TwentyFive", "0.3": "Thirty"}
RATE = {"cert_rate": "Cert", "hit": "Hit", "worst_exceed": "WorstExc", "exceed_all": "ExceedAll"}
VAL = {"R_bound_est": "Rb", "R_cert": "Rcert", "cost_cert": "CostCert", "cost_all": "CostAll", "risk_all": "RiskAll",
       "worst_cert": "Worst", "abstain_risk": "AbstRisk"}
RS = {"sac|exact|ideal": "RSExactIdeal", "sac|arx|ideal": "RSArxIdeal", "sac|arxnoise|ideal": "RSArxNoiseIdeal",
      "sac|exact|est": "RSExactEst", "sac|arx|est": "RSArxEst", "sac|arxnoise|est": "RSArxNoiseEst",
      "lagrdi|exact|ideal": "RSLagr", "cost|exact|ideal": "RSCost"}
CF = {"sac_ideal": "CFSacIdeal", "sac_est": "CFSacEst", "sac_est085": "CFSacEstLo", "sac_est115": "CFSacEstHi",
      "scaled_est_anchor": "CFScaledEst", "cost_ideal": "CFCost", "lagrdi_recalibrated": "CFLagrRecal"}
OF = {("sac", "crc"): "OFCrc", ("sac", "plugin"): "OFPlug", ("sac", "ltt"): "OFLtt",
      ("anchor", "crc"): "OFCrcAnc", ("anchor", "ltt"): "OFLttAnc"}


def akey(a):
    return str(float(a)).rstrip("0").rstrip(".") if float(a) != int(float(a)) else str(a)


def norm_alpha(a):
    x = float(a)
    return {0.1: "0.1", 0.15: "0.15", 0.2: "0.2", 0.25: "0.25", 0.3: "0.3"}[round(x, 2)]


class Macros:
    def __init__(self):
        self.lines, self.names = [], set()

    def add(self, name, value):
        if name in self.names:
            raise KeyError(f"duplicate macro {name}")
        if any(ch.isdigit() for ch in name):
            raise ValueError(f"digit in macro name {name}")
        self.names.add(name)
        self.lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def metrics(self, prefix, m):
        for k, v in RATE.items():
            if m.get(k) is not None:
                self.add(prefix + v, f"{100 * m[k]:.0f}")
        for k, v in VAL.items():
            if m.get(k) is not None:
                self.add(prefix + v, f"{m[k]:.3f}")

    def ci(self, prefix, ci_d):
        for k, v in {**RATE, **VAL}.items():
            c = (ci_d or {}).get(k)
            if c is None:
                continue
            if k in RATE:
                self.add(prefix + v + "Lo", f"{100 * c[0]:.0f}"); self.add(prefix + v + "Hi", f"{100 * c[1]:.0f}")
            else:
                self.add(prefix + v + "Lo", f"{c[0]:.3f}"); self.add(prefix + v + "Hi", f"{c[1]:.3f}")


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def pct(x):
    return "--" if x is None else f"{100 * x:.0f}\\%"


def main():
    src, out = sys.argv[1:3]
    A = json.load(open(os.path.join(src, "ANALYSIS_R1.json")))
    O = json.load(open(os.path.join(src, "OFFLINE_R1.json")))
    Wt = json.load(open(os.path.join(src, "WEATHER_LOAD.json")))
    P = {s: json.load(open(os.path.join(src, f"prep_{s}.json"))) for s in ("M", "T")}
    M = Macros()

    # realised-state chained ----------------------------------------------------------------------------------
    for key, per_a in A["chained_realised"].items():
        s, fam, tw, an = key.split("|")
        g = RS[f"{fam}|{tw}|{an}"]
        for a, e in per_a.items():
            if e["n_seeds"] != 10 and not os.environ.get("REV1_PARTIAL"):
                raise RuntimeError(f"{key} alpha {a}: {e['n_seeds']} seeds")
            pre = f"rv{g}{s}{AL[norm_alpha(a)]}"
            M.metrics(pre, e["point"]); M.ci(pre + "Ci", e["seed_t95"])
    # counterfactual rolling ----------------------------------------------------------------------------------
    for s, o in A["counterfactual"].items():
        if o["n_seeds"] != 10 and not os.environ.get("REV1_PARTIAL"):
            raise RuntimeError(f"counterfactual {s}: {o['n_seeds']} seeds")
        for fam, r in o["families"].items():
            for rule in ("crc", "plugin"):
                for a, e in r[rule].items():
                    pre = f"rv{CF[fam]}{'' if rule == 'crc' else 'Plug'}{s}{AL[norm_alpha(a)]}"
                    M.metrics(pre, e["point"]); M.ci(pre + "Ci", e["block_boot95"])
        for k, v in o["fixed"].items():
            name = {"lagrdi0.05": "FixLagrFive", "lagrdi0.10": "FixLagrTen", "lagrdi0.20": "FixLagrTwenty",
                    "lagrdi0.30": "FixLagrThirty", "anchor_ideal": "FixAnchor", "anchor_est": "FixAnchorEst",
                    "grid_sac": "FixGridSac", "cost_sac": "FixCostSac"}[k]
            M.add(f"rv{name}{s}Risk", f"{v['risk']:.3f}"); M.add(f"rv{name}{s}Worst", f"{v['worst']:.3f}")
            M.add(f"rv{name}{s}Cost", f"{v['cost']:.3f}")
    # offline: calibration rules, bootstrap, disjoint weeks, strata, paired ---------------------------------------
    for s, r in O["settings"].items():
        for (fam, rule), g in OF.items():
            for a, e in r["families"][fam][rule].items():
                pre = f"rv{g}{s}{AL[norm_alpha(a)]}"
                M.metrics(pre, e["point"]); M.ci(pre + "Boot", e["block_boot95"])
                if e.get("seed_t95"):
                    M.ci(pre + "Seed", e["seed_t95"])
                dj = e["disjoint_weeks"]
                M.add(pre + "DisjN", str(dj["n"])); M.add(pre + "DisjCert", str(dj["n_cert"]))
                M.add(pre + "DisjHit", str(dj["n_cert_hit"]))
                if fam == "sac" and rule == "crc":
                    for var in ("load", "temp"):
                        for t in ("low", "mid", "high"):
                            st = e["load_strata"][var][t]
                            p2 = f"{pre}{var.capitalize()}{t.capitalize()}"
                            M.add(p2 + "N", str(st["n"]))
                            if st.get("hit") is not None:
                                M.add(p2 + "Hit", f"{100 * st['hit']:.0f}")
                            M.add(p2 + "RiskAll", f"{st['risk_all']:.3f}")
                            M.add(p2 + "Lo", f"{st['range'][0]:.1f}"); M.add(p2 + "Hi", f"{st['range'][1]:.1f}")
        for a, pr in r["paired"].items():
            for comp, d in pr.items():
                cname = {"crc_sac_minus_crc_scaled_anchor": "SacVsScaled", "crc_sac_minus_always_anchor": "SacVsAnchor",
                         "crc_sac_minus_plugin_sac": "SacVsPlug"}[comp]
                for f, dd in d.items():
                    pre = f"rvPair{cname}{s}{AL[norm_alpha(a)]}{f.capitalize()}"
                    M.add(pre, f"{dd['mean']:+.3f}"); M.add(pre + "Lo", f"{dd['ci95'][0]:+.3f}")
                    M.add(pre + "Hi", f"{dd['ci95'][1]:+.3f}")
    # weather, estimator, twin ------------------------------------------------------------------------------------
    for s in ("M", "T"):
        for mon, v in Wt[s]["monthly"].items():
            M.add(f"rvTemp{s}{mon}", f"{v['mean_temp']:.1f}"); M.add(f"rvTmax{s}{mon}", f"{v['mean_daily_max']:.1f}")
            M.add(f"rvLoad{s}{mon}", f"{v['mean_daily_cooling_load_kwh_per_building']:.0f}")
        de = P[s]["demand_estimator"]["eval_summary"]
        M.add(f"rvEst{s}RsqMean", f"{de['r2']['mean']:.2f}"); M.add(f"rvEst{s}RsqMin", f"{de['r2']['min']:.2f}")
        M.add(f"rvEst{s}NmaeMean", f"{100 * de['nmae']['mean']:.0f}")
        M.add(f"rvEst{s}BiasMin", f"{100 * de['bias']['min']:.0f}"); M.add(f"rvEst{s}BiasMax", f"{100 * de['bias']['max']:.0f}")
        ax = P[s]["arx"]
        jv = ax["validation_june"]["anchor_g1.0"]["open_loop_24h"]["rmse"]
        ja = ax["eval_julaug"]["anchor_g1.0"]["open_loop_24h"]
        M.add(f"rvArx{s}JuneRmse", f"{jv['mean']:.2f}")
        M.add(f"rvArx{s}EvalRmse", f"{ja['rmse']['mean']:.2f}"); M.add(f"rvArx{s}EvalRmseMax", f"{ja['rmse']['max']:.2f}")
        M.add(f"rvArx{s}EvalBiasMin", f"{ja['mean_err']['min']:.2f}"); M.add(f"rvArx{s}EvalBiasMax", f"{ja['mean_err']['max']:.2f}")
        M.add(f"rvArx{s}EvalPNinetyFive", f"{ja['p95_abs']['mean']:.2f}")

    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "macros_rev1.tex"), "w").write(
        "% generated by experiments/make_tables_rev1.py -- do not edit\n" + "\n".join(M.lines) + "\n")

    # Table: realised-state calibration -------------------------------------------------------------------------
    rows = []
    lab = {"sac|exact|ideal": "SAC blend, exact twin", "sac|arx|ideal": "SAC blend, ARX twin",
           "sac|arxnoise|ideal": "SAC blend, ARX twin + state noise", "sac|exact|est": "SAC blend, est.\\ load, exact twin",
           "sac|arx|est": "SAC blend, est.\\ load, ARX twin", "sac|arxnoise|est": "SAC blend, est.\\ load, ARX + noise",
           "lagrdi|exact|ideal": "Lagrangian family (recal.), exact twin", "cost|exact|ideal": "Cost-reward SAC blend, exact twin"}
    for s in ("M", "T"):
        first = True
        for k in lab:
            key = f"{s}|{k}"
            if key not in A["chained_realised"]:
                raise KeyError(key)
            cells = []
            for a in ("0.1", "0.2", "0.3"):
                e = A["chained_realised"][key][a]["point"]
                cells += [pct(e["cert_rate"]), pct(e.get("hit")), pct(e.get("worst_exceed")), f3(e.get("cost_cert")),
                          f3(e["risk_all"])]
            rows.append(f"{s if first else ''} & {lab[k]} & " + " & ".join(cells) + " \\\\")
            first = False
        rows.append("\\midrule" if s == "M" else "")
    head = ("\\begin{tabular}{llrrrrrrrrrrrrrrr}\n\\toprule\n & & \\multicolumn{5}{c}{$\\alpha=0.10$} & "
            "\\multicolumn{5}{c}{$\\alpha=0.20$} & \\multicolumn{5}{c}{$\\alpha=0.30$}\\\\\n"
            "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\\cmidrule(lr){13-17}\n"
            "Set. & Family, calibration model & Cert. & Hit & Bldg$>\\alpha$ & Cost & Risk$_{\\mathrm{all}}$ & Cert. & Hit & "
            "Bldg$>\\alpha$ & Cost & Risk$_{\\mathrm{all}}$ & Cert. & Hit & Bldg$>\\alpha$ & Cost & Risk$_{\\mathrm{all}}$\\\\\n\\midrule\n")
    open(os.path.join(out, "tab_r1_realised.tex"), "w").write(head + "\n".join(r for r in rows if r) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table: calibration rules with dependence-preserving intervals ----------------------------------------------
    rows = []
    rl = {"crc": "CRC", "plugin": "Plug-in", "ltt": "LTT ($\\delta=0.1$)"}
    for s in ("M", "T"):
        first = True
        for fam, rule in (("sac", "crc"), ("sac", "plugin"), ("sac", "ltt"), ("anchor", "crc"), ("anchor", "ltt")):
            for a in ("0.1", "0.2", "0.3"):
                e = O["settings"][s]["families"][fam][rule][a]
                p, b = e["point"], e["block_boot95"]
                ci = lambda k: "--" if not b.get(k) else f"[{b[k][0]:.3f}, {b[k][1]:.3f}]"
                cih = lambda k: "--" if not b.get(k) else f"[{100 * b[k][0]:.0f}, {100 * b[k][1]:.0f}]"
                dj = e["disjoint_weeks"]
                rows.append(f"{s if first else ''} & {'SAC blend' if fam == 'sac' else 'Scaled anchor'}, {rl[rule]} & {a} & "
                            f"{pct(p['cert_rate'])} & {f3(p['R_bound_est'])} {ci('R_bound_est')} & {pct(p.get('hit'))} {cih('hit')} & "
                            f"{f3(p.get('cost_cert'))} & {dj['n_cert']}/{dj['n_cert_hit']}/{dj['n']} \\\\")
                first = False
        rows.append("\\midrule" if s == "M" else "")
    head = ("\\begin{tabular}{lllrlllr}\n\\toprule\nSet. & Family, rule & $\\alpha$ & Cert. & $\\hat R_{\\mathrm{bound}}$ [95\\% CI] & "
            "Hit [95\\% CI] & Cost & Disjoint weeks\\\\\n\\midrule\n")
    open(os.path.join(out, "tab_r1_rules.tex"), "w").write(head + "\n".join(r for r in rows if r) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table: counterfactual controls (estimated load, cost reward, recalibrated Lagrangian) -----------------------
    rows = []
    lab2 = {"sac_ideal": "SAC blend, ideal load (retrained)", "sac_est": "SAC blend, estimated load",
            "sac_est085": "SAC blend, estimate $\\times0.85$ in Jul--Aug", "sac_est115": "SAC blend, estimate $\\times1.15$ in Jul--Aug",
            "scaled_est_anchor": "Scaled anchor, estimated load", "cost_ideal": "Cost-reward SAC blend",
            "lagrdi_recalibrated": "Lagrangian family, recalibrated"}
    for s in ("M", "T"):
        o = A["counterfactual"][s]
        first = True
        for k, l in lab2.items():
            cells = []
            for a in ("0.1", "0.2", "0.3"):
                e = o["families"][k]["crc"][a]["point"]
                cells += [pct(e["cert_rate"]), pct(e.get("hit")), f3(e.get("cost_cert"))]
            rows.append(f"{s if first else ''} & {l} & " + " & ".join(cells) + " \\\\")
            first = False
        for k, l in (("lagrdi0.05", "Lagrangian SAC, $\\tau=0.05$, unchanged"), ("lagrdi0.10", "Lagrangian SAC, $\\tau=0.10$, unchanged"),
                     ("lagrdi0.30", "Lagrangian SAC, $\\tau=0.30$, unchanged"), ("anchor_ideal", "Anchor, ideal load"),
                     ("anchor_est", "Anchor, estimated load"), ("grid_sac", "Grid-only SAC"), ("cost_sac", "Cost-reward SAC")):
            v = o["fixed"][k]
            rows.append(f" & {l} & \\multicolumn{{9}}{{l}}{{mean weekly risk {v['risk']:.3f}, worst building {v['worst']:.3f}, "
                        f"cost {v['cost']:.3f}}} \\\\")
        rows.append("\\midrule" if s == "M" else "")
    head = ("\\begin{tabular}{llrrrrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{$\\alpha=0.10$} & \\multicolumn{3}{c}{$\\alpha=0.20$} & "
            "\\multicolumn{3}{c}{$\\alpha=0.30$}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\n"
            "Set. & Family or controller & Cert. & Hit & Cost & Cert. & Hit & Cost & Cert. & Hit & Cost\\\\\n\\midrule\n")
    open(os.path.join(out, "tab_r1_controls.tex"), "w").write(head + "\n".join(r for r in rows if r) + "\n\\bottomrule\n\\end{tabular}\n")

    # Table: load strata -----------------------------------------------------------------------------------------
    rows = []
    for s in ("M", "T"):
        for a in ("0.1", "0.2", "0.3"):
            st = O["settings"][s]["families"]["sac"]["crc"][a]["load_strata"]["load"]
            cells = []
            for t in ("low", "mid", "high"):
                x = st[t]
                cells += [f"{x['range'][0]:.0f}--{x['range'][1]:.0f}", pct(x.get("cert_rate")), pct(x.get("hit")), f3(x["risk_all"])]
            rows.append(f"{s} & {a} & " + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{llllrrllrrllrr}\n\\toprule\n & & \\multicolumn{4}{c}{Low-load weeks} & \\multicolumn{4}{c}{Middle} & "
            "\\multicolumn{4}{c}{High-load weeks}\\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}\n"
            "Set. & $\\alpha$ & kWh/day & Cert. & Hit & Risk & kWh/day & Cert. & Hit & Risk & kWh/day & Cert. & Hit & Risk\\\\\n\\midrule\n")
    open(os.path.join(out, "tab_r1_strata.tex"), "w").write(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print(f"{len(M.lines)} macros; tables written to {out}")


if __name__ == "__main__":
    main()
