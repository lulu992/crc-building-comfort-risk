"""MPC reference family, counterfactual protocol: weekly CRC calibration (district) and per-building split-calibrated
fallback, offline from the stored rollouts (no simulation). Second revision, reviewer 2 comment 5.

Family (ordered from aggressive to conservative, as the SAC blend lam0 .. lam10): mpc_th<theta> for theta in THETAS,
followed by the anchor <src>_m1.0 (ideal load or the June-fitted ridge estimate; identical to the counterfactual runs
lam10 / est_lam10, check_m1 of rev1_ladder.py). The MPC and anchor rollouts are seed-independent (one rollout per
member; the stored anchor runs of seeds 0, 1, 5, 9 are identical), so there is one record per window; intervals are
from the block bootstrap of rev1_perbuilding_analyze.boot with a single seed (6 blocks of 7 sliding windows).

  district  CRC (envelope, ar.crc via rev1_offline.select) on all B x 14 building-days of [s, s + 14); abstention deploys
            the anchor in every building for [s + 14, s + 21).
  pb_split  per building b: m_hat_b on b's first 7 calibration days (rev1_perbuilding_analyze.choose_m, anchor-only gains
            MS of the ladder), CRC on b's last 7 days (n = 7) with [mpc members, anchor, anchor(m_hat_b)]; abstention
            deploys anchor(m_hat_b) in building b.
  fixed     each member run unchanged in every deployment week.

Reported per setting, source and alpha (0.10, 0.20, 0.30): the rev1_offline.metrics quantities (cert_rate, R_bound_est,
risk_all, cost_all, hit among certified weeks, abstain_risk = district risk of the fallback in abstained weeks, ...) and
the building-level quantities of rev1_perbuilding_analyze.metrics (bcert_rate, bhit_all, worst_bldg_longrun, ...), with
95% block-bootstrap intervals; the fallback risk in abstained building-weeks; the selected members. The SAC-blend
reference numbers are copied from ANALYSIS_R1.json and PERBUILDING_R1.json (ten seeds) for the table.

Realised-state (optional 7th and 8th arguments): rsmpc_<S>_<src>_a0.20.json of rev2_mpc_chained.py, summarised per
week (district risk, worst building, cost, certified) with the rev1_offline.metrics quantities and the building-level
ones, next to the SAC-blend realised-state reference of CHAINED_SPLIT_PB_R1.json (district_baseline, ten seeds).

Run: python experiments/rev2_mpc_analyze.py <mpc_rollout_dir> <ladder_dir> <ANALYSIS_R1.json> <PERBUILDING_R1.json> \
       <out_json> [<chained_dir> <CHAINED_SPLIT_PB_R1.json>] [--suffix=_nobat]
--suffix=_fc / _fc_nobat analyse the MPC with persistence forecasts (rev2_mpc_rollout.py --forecast persistence
--tag _fc[_nobat], src/mpc_forecast.py) with and without battery; realised-state files carry the same suffix.
--suffix=_nobat analyses the cooling-only MPC (rev2_mpc_rollout.py --no_battery --tag _nobat): battery left idle, as
in the anchor, to separate the value of battery scheduling under perfect forecasts from that of cooling control.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
import rev1_perbuilding_analyze as pba  # noqa: E402

THETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
SOURCES = ("ideal", "est", "self")      # self: MPC-only family, theta = 1.5 is the last element and the fallback
CHAINED_SOURCES = ("ideal", "est")
ALPHAS = (0.10, 0.20, 0.30)
HALF = pba.HALF
EPS = 1e-12


def mname(th):
    return f"mpc_th{th:.2f}"


def load_mpc(d, S, suffix=""):
    runs, ctrl, bench, commits = {}, {}, {}, set()
    for th in THETAS:
        f = os.path.join(d, f"mpc_{S}_eval_{mname(th)}{suffix}.json")
        r = json.load(open(f))
        if r["days"] or r["period"] != "eval" or not all(r["checks"].values()):
            raise RuntimeError(f"{f}: smoke run, wrong period or failed checks")
        runs[mname(th)] = r["runs"]["E"][mname(th)]
        ctrl[mname(th)] = r["controller"]
        commits.add(r["git_commit"])
        if ("_nobat" in suffix) == bool(r["battery"]):
            raise RuntimeError(f"{f}: battery={r['battery']} does not match suffix {suffix!r}")
        if "forecast" not in r:
            raise RuntimeError(f"{f}: no forecast field (run from code before the forecast variant)")
        if ("_fc" in suffix) != (r["forecast"] == "persistence"):
            raise RuntimeError(f"{f}: forecast={r['forecast']} does not match suffix {suffix!r}")
        if "sac_bench" in r:
            bench = r["sac_bench"]
    if len(commits) != 1:
        raise RuntimeError(f"{S}: MPC rollouts from different code versions {commits}")
    return runs, ctrl, bench, commits.pop()


def analyse(r, fam, by_m, starts, B):
    """Per alpha: district rows (ro.metrics format) and arrays (one seed) for district and pb_split."""
    L = {k: ar.losses(r, "E", k, 0, n_days(r)) for k in set(fam) | set((by_m or {}).values())}
    C = {k: ar.arr(r, "E", k, "cost") for k in L}
    C0 = {k: ar.arr(r, "E", k, "cost_ref") for k in L}
    nW = len(starts)
    out = {}
    for a in ALPHAS:
        rows = []
        A = {v: {"cert": np.zeros((1, nW), bool), "bcert": np.zeros((1, nW, B), bool), "brisk": np.zeros((1, nW, B)),
                 "bcost": np.zeros((1, nW, B)), "bcost0": np.zeros((1, nW, B))} for v in ("district", "pb_split")}
        sel = {"district": {}, "pb_split": {}}
        abst_pb = []
        mh = []
        for j, s in enumerate(starts):
            d0, d1 = s + ro.W, s + ro.W + ro.H
            raw = np.stack([L[k][:, s:s + ro.W] for k in fam], axis=-1).reshape(-1, len(fam))
            k = ro.select("crc", raw, a)
            key = fam[-1] if k is None else fam[k]
            rk, wo, c = ro.week_stats(r, key, s)
            ark = ro.week_stats(r, fam[-1], s)
            rows.append({"cert": k is not None, "risk": rk, "worst": wo, "cost": c, "anchor_risk": ark[0],
                         "anchor_cost": ark[2], "start": s})
            o = A["district"]
            o["cert"][0, j] = k is not None
            o["bcert"][0, j, :] = k is not None
            o["brisk"][0, j] = L[key][:, d0:d1].mean(1)
            o["bcost"][0, j] = C[key][:, d0:d1].sum(1)
            o["bcost0"][0, j] = C0[key][:, d0:d1].sum(1)
            nm = key + ("" if k is not None else " (abstain)")
            sel["district"][nm] = sel["district"].get(nm, 0) + 1
            o = A["pb_split"]
            row_m = []
            for b in range(B):
                if by_m is None:            # MPC-only family: per-building CRC on all 14 days (n = 14), no split
                    m_b = None
                    keys = list(fam)
                    rawb = np.stack([L[kk][b, s:s + ro.W] for kk in keys], axis=-1)
                else:
                    m_b = pba.choose_m(L, by_m, b, s, s + HALF)
                    keys = list(fam) + [by_m[m_b]]
                    rawb = np.stack([L[kk][b, s + HALF:s + ro.W] for kk in keys], axis=-1)
                row_m.append(m_b)
                kb = ro.select("crc", rawb, a)
                kk = keys[-1] if kb is None else keys[kb]
                o["bcert"][0, j, b] = kb is not None
                o["brisk"][0, j, b] = L[kk][b, d0:d1].mean()
                o["bcost"][0, j, b] = C[kk][b, d0:d1].sum()
                o["bcost0"][0, j, b] = C0[kk][b, d0:d1].sum()
                if kb is None:
                    abst_pb.append(float(L[kk][b, d0:d1].mean()))
                nm = kk + ("" if kb is not None else " (abstain)")
                sel["pb_split"][nm] = sel["pb_split"].get(nm, 0) + 1
            mh.append(row_m)
            o["cert"][0, j] = bool(o["bcert"][0, j].all())
        # composed district arrays must reproduce the row metrics
        p = ro.metrics(rows, a)
        m = pba.metrics(A["district"], a)
        for k1, k2 in (("risk_all", "risk_all"), ("cost_all", "cost_all"), ("cert_rate", "cert_rate")):
            if abs(m[k1] - p[k2]) > 1e-9:
                raise RuntimeError(f"composed {k1} {m[k1]} != {p[k2]}")
        out[a] = {"rows": rows, "A": A, "sel": sel, "abstain_pb": abst_pb, "m_hat": mh}
    return out


def n_days(r):
    k = next(iter(r["runs"]["E"]))
    return ar.arr(r, "E", k, "occ").shape[1]


def fixed(r, key, starts):
    wk = [ro.week_stats(r, key, s) for s in starts]
    Lk = ar.losses(r, "E", key, 0, n_days(r))
    dep = np.stack([Lk[:, s + ro.W:s + ro.W + ro.H].mean(1) for s in starts])        # (W, B)
    return {"risk": float(np.mean([x[0] for x in wk])), "worst_week": float(np.mean([x[1] for x in wk])),
            "cost": float(np.mean([x[2] for x in wk])), "worst_bldg_longrun": float(dep.mean(0).max()),
            "hit": {str(a): float(np.mean([x[0] <= a + EPS for x in wk])) for a in ALPHAS}}


def chained_summary(f, suffix, commit):
    c = json.load(open(f))
    if c["days"]:
        raise RuntimeError(f"{f}: smoke run")
    if "forecast" not in c or "battery" not in c:
        raise RuntimeError(f"{f}: no forecast/battery field (run from code before the forecast variant)")
    if ("_fc" in suffix) != (c["forecast"] == "persistence") or ("_nobat" in suffix) == bool(c["battery"]):
        raise RuntimeError(f"{f}: forecast={c['forecast']} battery={c['battery']} do not match suffix {suffix!r}")
    if c["git_commit"] != commit:
        raise RuntimeError(f"{f}: commit {c['git_commit']} differs from the rollouts' {commit}")
    if c.get("mechanics_check", {}).get("max_abs_diff") != 0.0 or not c.get("window_losses_match_daily"):
        raise RuntimeError(f"{f}: mechanics check missing or failed")
    a = c["alpha"]
    rec = c["runs"][str(a)]
    r = {"runs": {"E": {"x": rec}}}
    rows, brisk = [], []
    for w in rec["weeks"]:
        d = w["start"]
        rk, wo, cost = ro.week_stats(r, "x", d - ro.W)
        rows.append({"cert": w["certified"], "risk": rk, "worst": wo, "cost": cost, "start": d})
        brisk.append(ar.losses(r, "E", "x", d, d + ro.H).mean(1))
    brisk = np.asarray(brisk)
    m = ro.metrics(rows, a)
    m.update({"n_weeks": len(rows), "worst_bldg_longrun": float(brisk.mean(0).max()),
              "bhit_all": float((brisk <= a + EPS).mean()),
              "selected": [c["members"][w["selected"]] if w["selected"] is not None else "abstain"
                           for w in rec["weeks"]], "mechanics_check": c["mechanics_check"],
              "git_commit": c["git_commit"], "wall_seconds": c["wall_seconds"]})
    return m


def main():
    argv = [x for x in sys.argv[1:] if not x.startswith("--suffix=")]
    suffix = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--suffix=")), "")
    mpc_d, lad_d, ana_f, pb_f, out_f = argv[0:5]
    ch_d, ch_ref = (argv[5], argv[6]) if len(argv) > 6 else (None, None)
    ana = json.load(open(ana_f))["counterfactual"]
    pbr = json.load(open(pb_f))["settings"]
    rng = np.random.default_rng(20261201)
    res = {"variant": ("cooling only (battery idle)" if "_nobat" in suffix else "cooling and battery") +
                      (", persistence forecasts" if "_fc" in suffix else ", perfect forecasts"),
           "suffix": suffix, "thetas": list(THETAS), "alphas": list(ALPHAS), "W": ro.W, "H": ro.H, "half": HALF, "ms": list(pba.MS),
           "n_boot": ro.N_BOOT, "rng_seed": 20261201, "settings": {}}
    for S in ("M", "T"):
        mruns, ctrl, bench, commit = load_mpc(mpc_d, S, suffix)
        lad = json.load(open(os.path.join(lad_d, f"ladder_{S}_seed0.json")))
        if lad.get("days"):
            raise RuntimeError("smoke ladder file")
        o = {"mpc_commit": commit, "controller": ctrl, "sac_bench": bench, "sources": {}}
        for src in SOURCES:
            runs = dict(mruns)
            if src != "self":
                for k, v in lad["runs"]["E"].items():
                    if k.startswith(src + "_m"):
                        runs[k] = v
            r = {"runs": {"E": runs}}
            if src == "self":
                fam, by_m = [mname(t) for t in THETAS], None
            else:
                fam = [mname(t) for t in THETAS] + [f"{src}_m1.0"]
                by_m = {m: f"{src}_m{m:.1f}" for m in pba.MS}
            names = sorted(r["runs"]["E"][fam[0]]["daily"])
            for k in runs:
                if sorted(runs[k]["daily"]) != names or runs[k]["daily"][names[0]]["occ"] != \
                        runs[fam[0]]["daily"][names[0]]["occ"]:
                    raise RuntimeError(f"{S} {src} {k}: building set or occupancy differs from the MPC runs")
            B = len(names)
            D = n_days(r)
            starts = list(range(0, D - ro.W - ro.H + 1))
            an = analyse(r, fam, by_m, starts, B)
            so = {"n_windows": len(starts), "n_buildings": B, "family": fam, "alphas": {},
                  "pb_mode": "per-building CRC, n = 14, fallback theta = 1.5" if src == "self" else
                  "per-building split-calibrated fallback, n = 7",
                  "fixed": {k: fixed(r, k, starts) for k in fam}}
            for a in ALPHAS:
                e = an[a]
                ci, pci = pba.boot(e["A"], a, rng)
                ea = {}
                for v in ("district", "pb_split"):
                    tot = sum(e["sel"][v].values())
                    ea[v] = {"point": pba.metrics(e["A"][v], a), "block_boot95": ci[v],
                             "per_building": pba.per_building(e["A"][v], a),
                             "selected": {k: c / tot for k, c in sorted(e["sel"][v].items(), key=lambda kv: -kv[1])}}
                ea["district"]["point_ro_metrics"] = ro.metrics(e["rows"], a)
                ea["pb_split"]["paired_minus_district_boot95"] = pci["pb_split"]
                ea["pb_split"]["abstain_building_week_risk"] = (float(np.mean(e["abstain_pb"]))
                                                                if e["abstain_pb"] else None)
                ea["pb_split"]["n_abstain_building_weeks"] = len(e["abstain_pb"])
                so["alphas"][str(a)] = ea
            fam_ref = {"ideal": "sac_ideal", "est": "sac_est", "self": "sac_ideal"}[src]
            ref_src = "ideal" if src == "self" else src
            so["sac_reference"] = {
                "district_crc": {str(a): ana[S]["families"][fam_ref]["crc"][str(a)]["point"] for a in ALPHAS},
                "pb_split": {str(a): pbr[S]["sources"][ref_src]["variants"]["pb_split"][str(a)]["point"] for a in ALPHAS},
                "district_composed": {str(a): pbr[S]["sources"][ref_src]["variants"]["district"][str(a)]["point"]
                                      for a in ALPHAS}}
            o["sources"][src] = so
            for a in ALPHAS:
                d = so["alphas"][str(a)]["district"]; p = d["point_ro_metrics"]; q = d["point"]
                pb = so["alphas"][str(a)]["pb_split"]["point"]
                print(f"{S} {src} a={a}: district cert {p['cert_rate']:.2f} hit {p.get('hit', float('nan')):.2f} "
                      f"risk {p['risk_all']:.3f} cost {p['cost_all']:.3f} worst_lr {q['worst_bldg_longrun']:.3f} "
                      f"abst {p.get('abstain_risk', float('nan')):.3f} | pb_split risk {pb['risk_all']:.3f} "
                      f"cost {pb['cost_all']:.3f} bhit {pb['bhit_all']:.3f} worst_lr {pb['worst_bldg_longrun']:.3f} "
                      f"bcert {pb['bcert_rate']:.2f}", flush=True)
            for k, v in so["fixed"].items():
                print(f"{S} {src} fixed {k}: risk {v['risk']:.3f} cost {v['cost']:.3f} worst_lr {v['worst_bldg_longrun']:.3f}")
        if ch_d:
            ref = json.load(open(ch_ref))["results"]
            o["realised"] = {}
            for src in CHAINED_SOURCES:
                f = os.path.join(ch_d, f"rsmpc_{S}_{src}_a0.20{suffix}.json")
                if not os.path.isfile(f):
                    raise FileNotFoundError(f)
                o["realised"][src] = {"mpc_district_crc": chained_summary(f, suffix, commit),
                                      "sac_district_crc": ref[f"{S}|{src}|district_baseline"]["0.2"]["point"]}
                m = o["realised"][src]["mpc_district_crc"]
                print(f"{S} {src} realised a=0.2: cert {m['cert_rate']:.2f} hit {m.get('hit', float('nan')):.2f} "
                      f"risk {m['risk_all']:.3f} cost {m['cost_all']:.3f} worst_lr {m['worst_bldg_longrun']:.3f} "
                      f"sel {m['selected']}", flush=True)
        res["settings"][S] = o
    json.dump(res, open(out_f, "w"), indent=1)
    print("written", out_f)


if __name__ == "__main__":
    main()
