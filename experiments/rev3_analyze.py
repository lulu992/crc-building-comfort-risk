"""Offline analysis of the third-round counterfactual rollouts (rev3_counterfactual.py), no simulation.

For every label (M, T1 .. T5) and family the per-seed rollouts are assembled into records of the Letter's format
(runs["E"]["lam<k>"], the anchor as the last member) and analysed with the functions of rev1_offline.py, i.e. exactly
the Letter's rolling protocol: 14-day calibration windows, 7-day deployment weeks sliding by one day, CRC on the
monotone envelope with abstention to the anchor (plus the plug-in rule), block bootstrap with seeds resampled.

families   scaled    lam * anchor (no learning; one deterministic record, used for every seed)
           grid      blend of the Letter's grid SAC with the anchor (retrained on this machine)
           eqgrid    blend of the equal-information SAC trained on SolarPenaltyReward
           eqcost    blend of the equal-information SAC trained on the evaluation cost
           eqlagr    equal-information Lagrangian SACs, tau = 0.30, 0.20, 0.10, 0.05, then the anchor
paired     family minus scaled anchor (CRC both, abstentions included), risk and cost, 95% block-bootstrap interval

Run: python experiments/rev3_analyze.py <cf_dir> <out_json> [--tag _ep75]
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402

LABELS = ("M", "T1", "T2", "T3", "T4", "T5")
FAMILIES = ("grid", "eqgrid", "eqcost", "eqlagr")
LAGR_ORDER = ("0.30", "0.20", "0.10", "0.05")
KEYS = ("cert_rate", "R_bound_est", "R_cert", "hit", "worst_cert", "worst_exceed", "cost_cert", "risk_all",
        "cost_all", "abstain_risk")


def assemble(fam_rec, anchor_rec, family):
    runs = {}
    if family == "scaled":
        for k in range(10):
            runs[f"lam{k}"] = anchor_rec["runs"]["E"][f"noop_lam{k}"]
        runs["lam10"] = anchor_rec["runs"]["E"]["lam10"]
        grid = anchor_rec["lambda_grid"]
    elif family == "eqlagr":
        for k, tau in enumerate(LAGR_ORDER):
            runs[f"lam{k}"] = fam_rec["runs"]["E"][f"lagr{tau}"]
        runs["lam4"] = anchor_rec["runs"]["E"]["lam10"]
        grid = list(LAGR_ORDER) + ["anchor"]
    else:
        for k in range(10):
            runs[f"lam{k}"] = fam_rec["runs"]["E"][f"lam{k}"]
        runs["lam10"] = anchor_rec["runs"]["E"]["lam10"]
        grid = fam_rec["lambda_grid"]
    names = {tuple(sorted(v["daily"])) for v in runs.values()}
    if len(names) != 1:
        raise ValueError("members cover different buildings")
    return {"runs": {"E": runs}, "reference": anchor_rec["reference"], "lambda_grid": grid}


def fixed_rows(r, starts):
    """Every member run unchanged in every week (no calibration): risk, worst building, cost."""
    out = {}
    for k in range(ar.n_lam(r)):
        rows = [ro.week_stats(r, f"lam{k}", s) for s in starts]
        out[str(r["lambda_grid"][k])] = {"risk": float(np.mean([x[0] for x in rows])),
                                         "worst": float(np.mean([x[1] for x in rows])),
                                         "cost": float(np.mean([x[2] for x in rows]))}
    return out


def analyse_label(cf_dir, label, tag, rng):
    anc_f = os.path.join(cf_dir, f"cf3_{label}_seed0_anchor.json")
    if not os.path.isfile(anc_f):
        return None
    anchor = json.load(open(anc_f))
    fams = {"scaled": [assemble(None, anchor, "scaled")]}
    seeds = {}
    for fam in FAMILIES:
        files = sorted(glob.glob(os.path.join(cf_dir, f"cf3_{label}_seed*_{fam}{tag}.json")),
                       key=lambda p: int(p.split("_seed")[1].split("_")[0]))
        if not files:
            continue
        recs = [json.load(open(p)) for p in files]
        for r in recs:
            if r["anchor_gain"] != anchor["anchor_gain"]:
                raise ValueError(f"{label} {fam} seed {r['seed']}: anchor gain differs")
        seeds[fam] = [r["seed"] for r in recs]
        fams[fam] = [assemble(r, anchor, fam) for r in recs]
    D = ar.n_days(fams["scaled"][0], "E")
    starts = list(range(0, D - ro.W - ro.H + 1))
    rules = ("crc", "plugin")
    res = {"anchor_gain": anchor["anchor_gain"], "n_days": D, "n_windows": len(starts), "seeds": seeds,
           "families": {}, "paired_vs_scaled": {}, "fixed": {}}
    rows = {}
    for fam, recs in fams.items():
        per_seed = [ro.records(r, starts, rules) for r in recs]
        rows[fam] = per_seed
        res["fixed"][fam] = [fixed_rows(r, starts) for r in recs]
        res["families"][fam] = {}
        for rule in rules:
            res["families"][fam][rule] = {}
            for a in ro.ALPHAS:
                rs = [ps[rule][a] for ps in per_seed]
                allrows = [x for rr in rs for x in rr]
                entry = {"point": ro.metrics(allrows, a), "n_seeds": len(rs)}
                if len(rs) > 1 or fam == "scaled":
                    entry["block_boot95"] = ro.block_boot(rs, a, rng, KEYS)
                disj = [x for rr in rs for x in rr if x["start"] % ro.H == 0]
                entry["disjoint_weeks"] = {"n": len(disj), "n_cert": int(sum(x["cert"] for x in disj)),
                                           "n_cert_hit": int(sum(x["cert"] and x["risk"] <= a + ro.EPS
                                                                 for x in disj))}
                res["families"][fam][rule][str(a)] = entry
    for fam in fams:
        if fam == "scaled":
            continue
        res["paired_vs_scaled"][fam] = {}
        for a in ro.ALPHAS:
            A = [ps["crc"][a] for ps in rows[fam]]
            B = [ps["crc"][a] for ps in rows["scaled"]]
            res["paired_vs_scaled"][fam][str(a)] = {f: ro.paired_boot(A, B, f, rng) for f in ("risk", "cost", "worst")}
    return res


def main():
    cf_dir, out = sys.argv[1], sys.argv[2]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    rng = np.random.default_rng(20261211)
    res = {"W": ro.W, "H": ro.H, "alphas": list(ro.ALPHAS), "n_boot": ro.N_BOOT, "tag": tag, "labels": {}}
    for label in LABELS:
        r = analyse_label(cf_dir, label, tag, rng)
        if r is None:
            continue
        res["labels"][label] = r
        p = r["families"]
        line = [f"{label} gain {r['anchor_gain']}"]
        for fam in p:
            e = p[fam]["crc"]["0.2"]["point"]
            line.append(f"{fam}: cert {e['cert_rate']:.2f} Rdep {e['risk_all']:.3f} cost {e['cost_all']:.3f}")
        for fam, d in r["paired_vs_scaled"].items():
            c = d["0.2"]["cost"]
            line.append(f"{fam}-scaled cost {c['mean']:+.3f} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]")
        print(" | ".join(line), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
