"""Offline analyses of the second revision (ELL-2026-10-0563.R1, reviewers 1 and 2). No simulation.

Every quantity is recomputed from the stored per-run records and checked against the first-revision summaries
(OFFLINE_R1, ANALYSIS_R1, PERBUILDING_R1, CHAINED_SPLIT_PB_R1, CHAINED_SPLIT_PB_CHRONOS_R1) before it is reported.

A1  deployment risk.  R_bound = E[L(lam_hat) 1{lam_hat != abstain}] (the CRC bound, abstentions count as zero) and
    R_dep = E[L(lam_hat) 1{cert} + L_fallback 1{abstain}] (what the occupants experience; the fallback's discomfort
    counts). Estimates: R_bound_est = mean over deployment weeks of district risk x certificate; R_dep_est = mean
    district risk over all weeks (= risk_all of the Letter). Per configuration: certification rate, both estimates,
    the fallback's mean district risk in abstained weeks and their number, district hit among certified weeks and
    over all weeks, building hit (share of building-weeks with building risk <= alpha, abstentions included), worst
    building (largest long-run mean risk of one building, pooled over seeds and weeks), cost over all weeks and over
    certified weeks. Denominators: every 'all weeks' quantity divides by all deployment weeks of all seeds.
A2  chronological separation.  (a) gap g days between the end of the 14-day calibration window and the start of the
    7-day deployment week; (b) one certificate from July 1-14, deployed unchanged in every August week; (c) the
    non-overlapping deployment weeks only (part of A3).
A3  dependence.  Two-stage bootstrap (seeds with replacement; windows in blocks shared across seeds) with block
    lengths 1, 3, 7, 14 windows, a moving-block variant (random block starts) of length 7, seeds only, and the
    non-overlapping weeks with seeds and weeks resampled; effective number of independent weeks n_eff =
    var(unit values) / var_boot(mean).
A4  per-building calibration window length: (W, first part) = (10, 5), (14, 7), (20, 10), (28, 14), (21, 7), (21, 14).
A5  per-house diagnosis of the per-building split-calibrated fallback in T (realised-state runs and anchor ladder).

Run (Slurm): python experiments/rev2_offline.py <hcsg_dir> <results_rev1_dir> <out_json>
  <hcsg_dir>: results_rolling/, results_tx_nm/, rev1/{counterfactual,ladder,chained,chained_split,
              chained_split_pb/raw,cspb_chronos,prep}
"""
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402
import rev1_offline as ro  # noqa: E402
from rev1_ladder_analyze import load_cf, load_ladder, mkey, PREFIX  # noqa: E402
from rev1_perbuilding_analyze import choose_m, MS  # noqa: E402
from rev1_analyze import tci  # noqa: E402

EPS = 1e-12
H = ar.HORIZON
ALPHAS = (0.10, 0.20, 0.30)
N_BOOT = 2000
SOURCES = ("ideal", "est", "est085", "est115")
N_BLEND = 11
TOL = 1e-9


# ------------------------------------------------------------------------------------------------------------------
# unit stores and the rolling engine
# ------------------------------------------------------------------------------------------------------------------
class Store:
    """Daily (B, D) loss, cost and reference-cost arrays of named runs of one (setting, seed)."""

    def __init__(self, runs):
        self.runs = runs
        self.L, self.C, self.C0 = {}, {}, {}

    def get(self, k):
        if k not in self.L:
            if k not in self.runs:
                raise KeyError(k)
            r = {"runs": {"E": {k: self.runs[k]}}}
            D = ar.arr(r, "E", k, "occ").shape[1]
            self.L[k] = ar.losses(r, "E", k, 0, D)
            self.C[k] = ar.arr(r, "E", k, "cost")
            self.C0[k] = ar.arr(r, "E", k, "cost_ref")
        return self.L[k]

    @property
    def B(self):
        return next(iter(self.L.values())).shape[0]


def roll(st, fam, mkeys, starts, alphas, variants, rule="crc", cal=None, split=None, dep=None):
    """Selection over windows of one seed.
    fam: ordered member keys (last = anchor). mkeys: {m: key} of anchor-only gains (split variants).
    cal(s) -> (c0, c1) calibration days of district / pb; split(s) -> (f0, f1, g0, g1): m_hat on [f0, f1), CRC on
    [g0, g1); dep(s) -> (d0, d1) deployment days. Returns variant -> alpha -> arrays."""
    for k in fam:
        st.get(k)
    for k in (mkeys or {}).values():
        st.get(k)
    B = st.B
    nW = len(starts)
    out = {v: {a: {"cert": np.zeros(nW, bool), "bcert": np.zeros((nW, B), bool), "brisk": np.zeros((nW, B)),
                   "bcost": np.zeros((nW, B)), "bcost0": np.zeros((nW, B)), "babst_fb": np.zeros((nW, B), bool)}
               for a in alphas} for v in variants}
    mhat = {"pb_split": np.zeros((nW, B)), "district_split": np.zeros(nW)}

    def put(o, j, b, key, d0, d1):
        o["brisk"][j, b] = st.L[key][b, d0:d1].mean()
        o["bcost"][j, b] = st.C[key][b, d0:d1].sum()
        o["bcost0"][j, b] = st.C0[key][b, d0:d1].sum()

    for j, s in enumerate(starts):
        d0, d1 = dep(s)
        for v in variants:
            if v in ("district", "district_split"):
                if v == "district":
                    keys = list(fam); c0, c1 = cal(s)
                else:
                    f0, f1, c0, c1 = split(s)
                    m = choose_m(st.L, mkeys, None, f0, f1); mhat[v][j] = m
                    keys = list(fam) + [mkeys[m]]
                raw = np.stack([st.L[k][:, c0:c1] for k in keys], axis=-1).reshape(-1, len(keys))
                for a in alphas:
                    k = ro.select(rule, raw, a)
                    kk = len(keys) - 1 if k is None else k
                    o = out[v][a]
                    o["cert"][j] = k is not None
                    o["bcert"][j, :] = k is not None
                    o["babst_fb"][j, :] = k is None
                    for b in range(B):
                        put(o, j, b, keys[kk], d0, d1)
            else:
                for b in range(B):
                    if v == "pb":
                        keys = list(fam); c0, c1 = cal(s)
                    else:
                        f0, f1, c0, c1 = split(s)
                        m = choose_m(st.L, mkeys, b, f0, f1); mhat[v][j, b] = m
                        keys = list(fam) + [mkeys[m]]
                    raw = np.stack([st.L[k][b, c0:c1] for k in keys], axis=-1)
                    for a in alphas:
                        k = ro.select(rule, raw, a)
                        kk = len(keys) - 1 if k is None else k
                        o = out[v][a]
                        o["bcert"][j, b] = k is not None
                        o["babst_fb"][j, b] = k is None
                        put(o, j, b, keys[kk], d0, d1)
                for a in alphas:
                    out[v][a]["cert"][j] = bool(out[v][a]["bcert"][j].all())
    return out, mhat


def stack(per_seed, v, a):
    return {k: np.stack([ps[v][a][k] for ps in per_seed]) for k in per_seed[0][v][a]}


# ------------------------------------------------------------------------------------------------------------------
# metrics (vectorised over seeds x windows) and bootstrap
# ------------------------------------------------------------------------------------------------------------------
def metrics(A, alpha, ss=None, ww=None):
    """A: cert (S, W), bcert / brisk / bcost / bcost0 / babst_fb (S, W, B). ss, ww: resampled seeds / windows."""
    def take(x):
        if ss is None:
            return x
        return x[ss][:, ww]
    cert, bcert, brisk = take(A["cert"]), take(A["bcert"]), take(A["brisk"])
    bc, bc0, bab = take(A["bcost"]), take(A["bcost0"]), take(A["babst_fb"])
    risk = brisk.mean(-1)
    cost = bc.sum(-1) / bc0.sum(-1)
    worst = brisk.max(-1)
    m = {"cert_rate": cert.mean(), "R_bound_est": (risk * cert).mean(), "R_dep_est": risk.mean(),
         "cost_all": cost.mean(), "dist_hit_all": (risk <= alpha + EPS).mean(),
         "worst_week_mean": worst.mean(), "worst_exceed_all": (worst > alpha + EPS).mean(),
         "bcert_rate": bcert.mean(), "bhit_all": (brisk <= alpha + EPS).mean(),
         "bR_bound_max": (brisk * bcert).mean((0, 1)).max(),
         "worst_bldg_longrun": brisk.mean((0, 1)).max(),
         "worst_bldg_seedmax": brisk.mean(1).max(-1).mean(),
         "n_weeks": float(cert.size), "n_abstain": float((~cert).sum()), "n_b_fallback": float(bab.sum())}
    if cert.any():
        m["hit"] = (risk[cert] <= alpha + EPS).mean()
        m["R_cert"] = risk[cert].mean()
        m["cost_cert"] = cost[cert].mean()
    if (~cert).any():
        m["abstain_risk"] = risk[~cert].mean()
    if bab.any():
        m["b_fallback_risk"] = brisk[bab].mean()
    if bcert.any():
        m["bhit_cert"] = (brisk[bcert] <= alpha + EPS).mean()
    return {k: float(v) for k, v in m.items()}


def draw_windows(rng, nW, scheme):
    kind, L = scheme
    if kind == "nbb":
        if nW % L:
            raise ValueError(f"{nW} windows not divisible by block {L}")
        nb = nW // L
        bb = rng.integers(0, nb, size=nb)
        return np.asarray([b * L + t for b in bb for t in range(L)])
    if kind == "mbb":
        nb = math.ceil(nW / L)
        st = rng.integers(0, nW - L + 1, size=nb)
        return np.concatenate([np.arange(s, s + L) for s in st])[:nW]
    if kind == "seeds":
        return np.arange(nW)
    raise ValueError(kind)


BOOT_KEYS = ("cert_rate", "R_bound_est", "R_dep_est", "hit", "cost_all", "cost_cert", "dist_hit_all", "bhit_all",
             "worst_bldg_longrun")


def boot(A, alpha, rng, scheme, n_boot=N_BOOT, keys=BOOT_KEYS):
    S, nW = A["cert"].shape
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        ss = rng.integers(0, S, size=S) if S > 1 else np.zeros(1, int)
        ww = draw_windows(rng, nW, scheme)
        m = metrics(A, alpha, ss, ww)
        for k in keys:
            if k in m:
                draws[k].append(m[k])
    ci = {k: ([float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) > n_boot * 0.5 else None)
          for k, v in draws.items()}
    sd = {k: (float(np.std(v, ddof=1)) if len(v) > n_boot * 0.5 else None) for k, v in draws.items()}
    return ci, sd


def unit_sd(A):
    """sd over (seed, window) units of the district risk and of risk x certificate (for n_eff)."""
    risk = A["brisk"].mean(-1)
    return {"R_dep_est": float(risk.std(ddof=1)), "R_bound_est": float((risk * A["cert"]).std(ddof=1))}


def seed_t(A, alpha, keys=("R_bound_est", "R_dep_est", "cost_all", "hit", "worst_bldg_longrun", "bhit_all")):
    S = A["cert"].shape[0]
    per = [metrics({k: v[i:i + 1] for k, v in A.items()}, alpha) for i in range(S)]
    return {k: tci([p.get(k) for p in per]) for k in keys}


def check(name, got, ref, pairs):
    bad = []
    for kg, kr in pairs:
        if kr not in ref:
            continue
        if kg not in got:
            raise RuntimeError(f"{name}: {kg} missing")
        if abs(got[kg] - ref[kr]) > TOL:
            bad.append((kg, got[kg], ref[kr]))
    if bad:
        raise RuntimeError(f"{name}: reproduction failed {bad}")
    return True


STD_PAIRS = (("cert_rate", "cert_rate"), ("R_bound_est", "R_bound_est"), ("R_dep_est", "risk_all"),
             ("cost_all", "cost_all"), ("hit", "hit"), ("cost_cert", "cost_cert"), ("abstain_risk", "abstain_risk"))
PB_PAIRS = (("cert_rate", "cert_rate"), ("R_dep_est", "risk_all"), ("cost_all", "cost_all"),
            ("bcert_rate", "bcert_rate"), ("bhit_all", "bhit_all"), ("bR_bound_max", "bR_bound_max"),
            ("worst_bldg_longrun", "worst_bldg_longrun"), ("dist_hit_all", "dist_hit_all"),
            ("worst_week_mean", "worst_week_mean"))


# ------------------------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------------------------
def submitted_records(hc):
    """Rolling records of the submitted analysis (OFFLINE_R1 inputs): SAC per seed and the scaled anchor."""
    out = {}
    for S, d in (("M", "results_rolling"), ("T", "results_tx_nm")):
        runs = ar.load(os.path.join(hc, d))[S]
        noop = json.load(open(os.path.join(hc, d, f"ablation_noop_{S}.json")))
        out[S] = {"sac": sorted(runs, key=lambda r: r["seed"]), "anchor": [noop]}
    return out


def realised_arrays(files_by_seed, parse):
    """files_by_seed: seed -> run dict (plant record with weeks); parse(run, week) -> (cert per building dict,
    fallback-deployed per building dict). Returns arrays over seeds x weeks x buildings."""
    seeds = sorted(files_by_seed)
    A = {k: [] for k in ("cert", "bcert", "brisk", "bcost", "bcost0", "babst_fb")}
    for sd in seeds:
        run = files_by_seed[sd]
        r = {"runs": {"E": {"x": run}}}
        names = sorted(run["daily"])
        D = ar.n_days({"runs": {"E": {"lam0": run}}}, "E")
        L = ar.losses(r, "E", "x", 0, D); C = ar.arr(r, "E", "x", "cost"); C0 = ar.arr(r, "E", "x", "cost_ref")
        rows = {k: [] for k in A}
        for w in run["weeks"]:
            s = w["start"]
            bc, fb = parse(run, w, names)
            rows["brisk"].append(L[:, s:s + H].mean(1)); rows["bcost"].append(C[:, s:s + H].sum(1))
            rows["bcost0"].append(C0[:, s:s + H].sum(1))
            rows["bcert"].append(np.asarray([bc[n] for n in names], bool))
            rows["babst_fb"].append(np.asarray([fb[n] for n in names], bool))
            rows["cert"].append(bool(all(bc.values())))
        for k in A:
            A[k].append(np.asarray(rows[k]))
    return {k: np.stack(v) for k, v in A.items()}, seeds


def parse_rs(run, w, names):
    c = bool(w["certified"])
    return {n: c for n in names}, {n: not c for n in names}


def parse_cs(run, w, names):
    c = bool(w["certified"])
    return {n: c for n in names}, {n: not c for n in names}


def parse_pb(run, w, names):
    return ({n: bool(w["certified"][n]) for n in names}, {n: not bool(w["certified"][n]) for n in names})


def load_realised(hc):
    """key -> alpha -> (arrays, seeds)."""
    groups = {}

    def add(key, a, seed, run, parse):
        groups.setdefault(key, {}).setdefault(a, {})[seed] = (run, parse)

    for f in sorted(glob.glob(os.path.join(hc, "rev1", "chained", "rs_*.json"))):
        m = re.fullmatch(r"rs_([MT])_seed(\d+)_(\w+?)_(exact|arxnoise|arx)_(ideal|est)_a([\d.]+)\.json",
                         os.path.basename(f))
        if not m:
            raise RuntimeError(f"unparsed {f}")
        a = float(m.group(6))
        if not any(abs(a - x) < 1e-9 for x in ALPHAS):
            continue
        rec = json.load(open(f))
        mc = rec.get("mechanics_check")
        if mc is not None and mc["max_abs_diff"] != 0.0:
            raise RuntimeError(f"{f}: mechanics {mc}")
        for ak, run in rec["runs"].items():
            add(f"{m.group(1)}|rs|{m.group(3)}|{m.group(4)}|{m.group(5)}", float(ak), int(m.group(2)), run, parse_rs)
    for f in sorted(glob.glob(os.path.join(hc, "rev1", "chained_split", "cs_*.json"))):
        if "smoke" in f:
            continue
        rec = json.load(open(f))
        if rec.get("days"):
            raise RuntimeError(f)
        for ak, run in rec["runs"].items():
            add(f"{rec['setting']}|cs|{rec['mode']}|exact|{rec['anchor']}", float(ak), rec["seed"], run, parse_cs)
    for d in ("chained_split_pb/raw", "cspb_chronos"):
        for f in sorted(glob.glob(os.path.join(hc, "rev1", d, "cspb_*.json"))):
            if "smoke" in f:
                continue
            rec = json.load(open(f))
            mc = rec.get("mechanics_check")
            if rec.get("days") or not mc or any(v["max_abs_diff"] != 0.0 for v in mc.values()):
                raise RuntimeError(f"{f}: {mc}")
            for ak, run in rec["runs"].items():
                add(f"{rec['setting']}|pb|pb_split|exact|{rec['anchor']}", float(ak), rec["seed"], run, parse_pb)
    out = {}
    for key, per_a in groups.items():
        for a, per_seed in per_a.items():
            if len(per_seed) != 10:
                raise RuntimeError(f"{key} a={a}: {len(per_seed)} seeds")
            parse = next(iter(per_seed.values()))[1]
            out.setdefault(key, {})[a] = realised_arrays({sd: v[0] for sd, v in per_seed.items()}, parse)
    return out, groups


# ------------------------------------------------------------------------------------------------------------------
def a1_counterfactual(sub, cfs, lads, ref_off, ref_ana, ref_pb, rng):
    res = {}
    for S in ("M", "T"):
        o = {}
        # submitted records: SAC blend (crc, plugin, ltt) and the scaled anchor (crc, ltt)
        for fam, recs in sub[S].items():
            nl = ar.n_lam(recs[0])
            D = ar.n_days(recs[0], "E")
            starts = list(range(0, D - ro.W - H + 1))
            for rule in ("crc", "plugin", "ltt"):
                per_seed = []
                for r in recs:
                    st = Store(r["runs"]["E"])
                    out, _ = roll(st, [f"lam{k}" for k in range(nl)], None, starts, ALPHAS, ("district",), rule=rule,
                                  cal=lambda s: (s, s + ro.W), dep=lambda s: (s + ro.W, s + ro.W + H))
                    per_seed.append(out)
                for a in ALPHAS:
                    A = stack(per_seed, "district", a)
                    p = metrics(A, a)
                    ref = ref_off[S]["families"][fam][rule][str(a)]["point"]
                    check(f"submitted {S} {fam} {rule} {a}", p, ref, STD_PAIRS)
                    dj = ref_off[S]["families"][fam][rule][str(a)]["disjoint_weeks"]
                    o.setdefault(f"sub|{fam}|{rule}", {})[str(a)] = {"point": p, "_A": A, "ref_disjoint": dj,
                                                                    "n_seeds": len(recs)}
        # retrained records: SAC blends with the four anchor sources, cost-reward SAC, Lagrangian family, and the
        # district / per-building split fallbacks
        seeds = sorted(sd for (s, sd) in cfs if s == S)
        if len(seeds) != 10:
            raise RuntimeError(f"{S}: {len(seeds)} counterfactual seeds")
        stores = []
        for sd in seeds:
            runs = dict(cfs[(S, sd)]["runs"]["E"])
            for k, v in lads[(S, sd)]["runs"]["E"].items():
                if k in runs:
                    raise RuntimeError(k)
                runs[k] = v
            stores.append(Store(runs))
        D = ar.n_days(cfs[(S, seeds[0])], "E")
        starts = list(range(0, D - ro.W - H + 1))
        cal = lambda s: (s, s + ro.W)
        split = lambda s: (s, s + 7, s + 7, s + ro.W)
        dep = lambda s: (s + ro.W, s + ro.W + H)
        fams = {f"cf|sac_{src}": ([f"{PREFIX[src]}lam{k}" for k in range(N_BLEND)], src) for src in SOURCES}
        fams["cf|cost_ideal"] = ([f"cost_lam{k}" for k in range(N_BLEND)], None)
        fams["cf|lagrdi_recalibrated"] = ([f"lagrdi{t}" for t in ("0.30", "0.20", "0.10", "0.05")] + ["lam10"], None)
        for name, (fam, src) in fams.items():
            variants = ("district",) if src is None else ("district", "district_split", "pb", "pb_split")
            mk = None if src is None else {m: mkey(src, m) for m in MS}
            per_seed = [roll(st, fam, mk, starts, ALPHAS, variants, cal=cal, split=split, dep=dep)[0] for st in stores]
            for v in variants:
                for a in ALPHAS:
                    A = stack(per_seed, v, a)
                    p = metrics(A, a)
                    fam_ref = name.split("|")[1]
                    if v == "district":
                        check(f"cf {S} {name} {a}", p, ref_ana[S]["families"][fam_ref]["crc"][str(a)]["point"],
                              STD_PAIRS)
                    if src is not None:
                        rp = ref_pb[S]["sources"][src]["variants"][v][str(a)]["point"]
                        check(f"cf {S} {name} {v} {a}", p, rp, PB_PAIRS)
                    o.setdefault(f"{name}|{v}", {})[str(a)] = {"point": p, "_A": A, "n_seeds": len(stores)}
        res[S] = o
        print(f"A1 counterfactual {S} done", flush=True)
    return res, stores_cache_note()


def stores_cache_note():
    return "counterfactual: 14-day calibration, 7-day deployment, 42 windows per seed sliding by one day"


def a1_realised(real, ref_ana, ref_pb, ref_ch):
    res = {}
    for key, per_a in sorted(real.items()):
        S, kind, fam, twin, anc = key.split("|")
        for a, (A, seeds) in sorted(per_a.items()):
            p = metrics(A, a)
            if kind == "rs":
                ref = ref_ana.get(f"{S}|{fam}|{twin}|{anc}", {}).get(str(a))
                if ref is None:
                    raise RuntimeError(f"no ANALYSIS_R1 entry for {key} {a}")
                check(f"rs {key} {a}", p, ref["point"], STD_PAIRS)
            else:
                method = {"cs": {"baseline": "district_baseline", "split_fb": "district_split_fb"}.get(fam),
                          "pb": "pb_split"}[kind]
                src = ref_ch if anc == "chronos" else ref_pb
                ref = src["results"].get(f"{S}|{anc}|{method}", {}).get(f"{a:.1f}")
                if kind == "cs" and fam == "baseline" and anc in ("ideal", "est"):
                    ref = None                 # the PB summary takes this baseline from rev1_chained.py (rs files)
                elif ref is None and a in (0.2, 0.3):
                    raise RuntimeError(f"no PB summary for {key} {a}")
                if ref is not None:
                    rp = dict(ref["point"])
                    rp["worst_bldg_seedmax"] = rp["worst_bldg_longrun"]        # summary: per-seed max, mean over seeds
                    rp["worst_bldg_longrun"] = rp["worst_bldg_longrun_pooled"]
                    check(f"{kind} {key} {a}", p, rp, PB_PAIRS + (("worst_bldg_seedmax", "worst_bldg_seedmax"),))
            res.setdefault(key, {})[str(a)] = {"point": p, "_A": A, "n_seeds": len(seeds), "seed_t95": seed_t(A, a)}
    print("A1 realised done", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def a2_gap(cfs, lads):
    """Gap between calibration and deployment; static July certificate deployed in August."""
    res = {}
    GAPS = (0, 7, 14, 21, 28)
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in cfs if s == S)
        stores = []
        for sd in seeds:
            runs = dict(cfs[(S, sd)]["runs"]["E"]); runs.update(lads[(S, sd)]["runs"]["E"])
            stores.append(Store(runs))
        D = ar.n_days(cfs[(S, seeds[0])], "E")
        o = {"gap": {}, "static": {}, "D": D}
        for src in SOURCES:
            fam = [f"{PREFIX[src]}lam{k}" for k in range(N_BLEND)]
            mk = {m: mkey(src, m) for m in MS}
            for g in GAPS:
                for wset in ("all", "common"):
                    if wset == "all":
                        starts = list(range(0, D - ro.W - H - g + 1))
                    else:                                   # deployment weeks starting on days 42..55, for every g
                        starts = [d - ro.W - g for d in range(ro.W + max(GAPS), D - H + 1)]
                    per_seed = [roll(st, fam, mk, starts, ALPHAS, ("district", "pb_split"),
                                     cal=lambda s: (s, s + ro.W), split=lambda s: (s, s + 7, s + 7, s + ro.W),
                                     dep=lambda s, g=g: (s + ro.W + g, s + ro.W + g + H))[0] for st in stores]
                    for v in ("district", "pb_split"):
                        for a in ALPHAS:
                            A = stack(per_seed, v, a)
                            o["gap"].setdefault(f"{src}|{v}|{wset}", {}).setdefault(str(a), {})[str(g)] = {
                                "point": metrics(A, a), "n_windows": len(starts), "seed_t95": seed_t(A, a),
                                "deploy_days": [starts[0] + ro.W + g, starts[-1] + ro.W + g + H]}
            # static certificate: calibration July 1-14 (days 0..13), deployed in August (days 31..)
            aug_sliding = list(range(31, D - H + 1))
            aug_disjoint = [31, 38, 45, 52]
            for name, deps in (("aug_sliding", aug_sliding), ("aug_disjoint", aug_disjoint)):
                for mode in ("static", "weekly"):
                    if mode == "static":
                        starts = [d - 31 for d in deps]       # placeholder index; calibration fixed at [0, 14)
                        cal = lambda s: (0, ro.W)
                        split = lambda s: (0, 7, 7, ro.W)
                        dep = lambda s: (s + 31, s + 31 + H)
                    else:
                        starts = [d - ro.W for d in deps]
                        cal = lambda s: (s, s + ro.W)
                        split = lambda s: (s, s + 7, s + 7, s + ro.W)
                        dep = lambda s: (s + ro.W, s + ro.W + H)
                    per_seed = [roll(st, fam, mk, starts, ALPHAS, ("district", "pb_split"), cal=cal, split=split,
                                     dep=dep)[0] for st in stores]
                    for v in ("district", "pb_split"):
                        for a in ALPHAS:
                            A = stack(per_seed, v, a)
                            o["static"].setdefault(f"{src}|{v}|{name}|{mode}", {})[str(a)] = {
                                "point": metrics(A, a), "n_weeks_per_seed": len(deps), "seed_t95": seed_t(A, a)}
        res[S] = o
        print(f"A2 {S} done", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def a3_boot(a1cf, a1rs, rng):
    SCHEMES = {"nbb1": ("nbb", 1), "nbb3": ("nbb", 3), "nbb7": ("nbb", 7), "nbb14": ("nbb", 14),
               "mbb7": ("mbb", 7), "seeds_only": ("seeds", 0)}
    res = {"schemes": {k: list(v) for k, v in SCHEMES.items()}, "counterfactual": {}, "realised": {}}
    targets = [("sub|sac|crc", "M"), ("sub|sac|plugin", "M"), ("sub|sac|ltt", "M"), ("sub|anchor|crc", "M"),
               ("sub|sac|crc", "T"), ("sub|sac|plugin", "T"), ("sub|sac|ltt", "T"), ("sub|anchor|crc", "T"),
               ("cf|sac_ideal|pb_split", "M"), ("cf|sac_ideal|pb_split", "T"),
               ("cf|sac_est085|pb_split", "T"), ("cf|sac_est085|district", "T")]
    for name, S in targets:
        for a in ALPHAS:
            e = a1cf[S][name][str(a)]
            A = e["_A"]
            out = {"point": e["point"], "unit_sd": unit_sd(A), "n_units": int(A["cert"].size)}
            for sk, sch in SCHEMES.items():
                if sch[0] == "seeds" and A["cert"].shape[0] == 1:
                    continue
                ci, sd = boot(A, a, rng, sch)
                out[sk] = {"ci95": ci, "sd": sd,
                           "n_eff": {q: (out["unit_sd"][q] ** 2 / sd[q] ** 2 if sd.get(q) else None)
                                     for q in ("R_dep_est", "R_bound_est")}}
            # non-overlapping weeks only (window starts 0, 7, ..., 35)
            idx = np.asarray([j for j in range(A["cert"].shape[1]) if j % H == 0])
            Ad = {k: v[:, idx] for k, v in A.items()}
            dp = metrics(Ad, a)
            dj = {"point": dp, "n_weeks": int(Ad["cert"].size), "n_cert": int(Ad["cert"].sum()),
                  "n_cert_hit": int((Ad["cert"] & (Ad["brisk"].mean(-1) <= a + EPS)).sum()),
                  "unit_sd": unit_sd(Ad)}
            for sk, sch in (("two_stage_weeks", ("nbb", 1)), ("seeds_only", ("seeds", 0))):
                if sch[0] == "seeds" and Ad["cert"].shape[0] == 1:
                    continue
                ci, sd = boot(Ad, a, rng, sch)
                dj[sk] = {"ci95": ci, "sd": sd}
            if "ref_disjoint" in e:                       # counts of Table S16 must match OFFLINE_R1
                r = e["ref_disjoint"]
                if (r["n"], r["n_cert"], r["n_cert_hit"]) != (dj["n_weeks"], dj["n_cert"], dj["n_cert_hit"]):
                    raise RuntimeError(f"disjoint counts differ {name} {S} {a}: {r} vs {dj}")
            out["disjoint"] = dj
            res["counterfactual"].setdefault(f"{S}|{name}", {})[str(a)] = out
        print(f"A3 {S} {name} done", flush=True)
    for key in ("M|rs|sac|exact|ideal", "T|rs|sac|exact|ideal", "T|rs|sac|arx|est", "M|pb|pb_split|exact|ideal",
                "T|pb|pb_split|exact|ideal", "T|pb|pb_split|exact|est085", "T|pb|pb_split|exact|chronos"):
        for a in ALPHAS:
            if str(a) not in a1rs.get(key, {}):
                continue
            e = a1rs[key][str(a)]; A = e["_A"]
            out = {"point": e["point"], "seed_t95": e["seed_t95"], "unit_sd": unit_sd(A), "n_units": int(A["cert"].size)}
            for sk, sch in (("two_stage_weeks", ("nbb", 1)), ("seeds_only", ("seeds", 0))):
                ci, sd = boot(A, a, rng, sch)
                out[sk] = {"ci95": ci, "sd": sd,
                           "n_eff": {q: (out["unit_sd"][q] ** 2 / sd[q] ** 2 if sd.get(q) else None)
                                     for q in ("R_dep_est", "R_bound_est")}}
            res["realised"].setdefault(key, {})[str(a)] = out
    print("A3 done", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def a4_window(cfs, lads, ref_pb):
    CFG = ((10, 5), (14, 7), (20, 10), (28, 14), (21, 7), (21, 14))
    res = {"configs": [list(c) for c in CFG]}
    for S in ("M", "T"):
        seeds = sorted(sd for (s, sd) in cfs if s == S)
        stores = []
        for sd in seeds:
            runs = dict(cfs[(S, sd)]["runs"]["E"]); runs.update(lads[(S, sd)]["runs"]["E"])
            stores.append(Store(runs))
        D = ar.n_days(cfs[(S, seeds[0])], "E")
        o = {}
        for src in SOURCES:
            fam = [f"{PREFIX[src]}lam{k}" for k in range(N_BLEND)]
            mk = {m: mkey(src, m) for m in MS}
            for (W, h1) in CFG:
                for wset in ("all", "common"):
                    if wset == "all":
                        starts = list(range(0, D - W - H + 1))
                    else:                                   # deployment weeks starting on days 28..55 for every W
                        starts = [d - W for d in range(28, D - H + 1)]
                    per_seed = [roll(st, fam, mk, starts, ALPHAS, ("district", "pb", "pb_split"),
                                     cal=lambda s, W=W: (s, s + W),
                                     split=lambda s, W=W, h1=h1: (s, s + h1, s + h1, s + W),
                                     dep=lambda s, W=W: (s + W, s + W + H))[0] for st in stores]
                    for v in ("district", "pb", "pb_split"):
                        for a in ALPHAS:
                            A = stack(per_seed, v, a)
                            p = metrics(A, a)
                            if (W, h1) == (14, 7) and wset == "all" and v in ("pb", "pb_split"):
                                check(f"A4 {S} {src} {v} {a}", p,
                                      ref_pb[S]["sources"][src]["variants"][v][str(a)]["point"], PB_PAIRS)
                            n = {"district": None, "pb": W, "pb_split": W - h1}[v]
                            feas = None if n is None else {"n": n, "floor": 1 / (n + 1),
                                                           "max_admissible_mean_loss": (a * (n + 1) - 1) / n}
                            o.setdefault(f"{src}|{v}|{W}_{h1}|{wset}", {})[str(a)] = {
                                "point": p, "n_windows": len(starts), "feasibility": feas,
                                "deploy_days": [starts[0] + W, starts[-1] + W + H]}
            print(f"A4 {S} {src} done", flush=True)
        res[S] = o
    return res


# ------------------------------------------------------------------------------------------------------------------
def a5_diagnosis(hc, groups, cfs, lads):
    """Per house of T: realised-state per-building split fallback (est, est085, est115, ideal, chronos at alpha 0.2)
    and the counterfactual anchor ladder of the same source."""
    prep = json.load(open(os.path.join(hc, "rev1", "prep", "prep_T.json")))
    est_eval = prep["demand_estimator"]["eval"]
    seeds = sorted(sd for (s, sd) in cfs if s == "T")
    stores = []
    for sd in seeds:
        runs = dict(cfs[("T", sd)]["runs"]["E"]); runs.update(lads[("T", sd)]["runs"]["E"])
        stores.append(Store(runs))
    D = ar.n_days(cfs[("T", seeds[0])], "E")
    res = {"ridge_eval": est_eval}
    for anc in ("ideal", "est", "est085", "est115", "chronos"):
        key = f"T|pb|pb_split|exact|{anc}"
        per_seed = groups[key][0.2]
        names = sorted(next(iter(per_seed.values()))[0]["daily"])
        house = {n: {"weeks": []} for n in names}
        for sd, (run, _) in sorted(per_seed.items()):
            r = {"runs": {"E": {"x": run}}}
            L = ar.losses(r, "E", "x", 0, D)
            ladder_src = anc if anc != "chronos" else None
            st = stores[seeds.index(sd)]
            for w in run["weeks"]:
                s = w["start"]
                for i, n in enumerate(names):
                    mh = w["m_hat"][n]
                    rec = {"seed": sd, "start": s, "m_hat": mh, "cert": bool(w["certified"][n]),
                           "deployed": w["deployed"][n], "risk": float(L[i, s:s + H].mean()),
                           "first_half_risk_mhat": float(w["first_half_risk"][n][MS.index(mh)]),
                           "cal_env_selected": (float(w["cal_mean_env"][n][w["selected"][n]])
                                                if w["selected"][n] is not None else None),
                           "cal_env_fallback": float(w["cal_mean_env"][n][-1])}
                    if ladder_src is not None:
                        # counterfactual anchor-only risk of every m in this deployment week (same building)
                        lr = {f"{m:.1f}": float(st.get(mkey(ladder_src, m))[i, s:s + H].mean()) for m in MS}
                        rec["ladder_week_risk"] = lr
                        rec["best_m_week"] = min(lr.values())
                    house[n]["weeks"].append(rec)
        summ = {}
        for n in names:
            ws = house[n]["weeks"]
            cert = [x for x in ws if x["cert"]]; ab = [x for x in ws if not x["cert"]]
            s_ = {"longrun_risk": float(np.mean([x["risk"] for x in ws])), "cert_rate": len(cert) / len(ws),
                  "risk_cert": float(np.mean([x["risk"] for x in cert])) if cert else None,
                  "risk_abstain": float(np.mean([x["risk"] for x in ab])) if ab else None,
                  "m_hat_dist": {f"{m:.1f}": float(np.mean([x["m_hat"] == m for x in ws])) for m in MS},
                  "first_half_risk_mhat_mean": float(np.mean([x["first_half_risk_mhat"] for x in ws])),
                  "cal_env_selected_mean_cert": (float(np.mean([x["cal_env_selected"] for x in cert]))
                                                 if cert else None),
                  "n_weeks": len(ws)}
            if ab:
                s_["first_half_risk_mhat_abstain"] = float(np.mean([x["first_half_risk_mhat"] for x in ab]))
            if "best_m_week" in ws[0]:
                s_["best_m_in_hindsight_mean"] = float(np.mean([x["best_m_week"] for x in ws]))
                s_["share_weeks_no_m_meets_alpha"] = float(np.mean([x["best_m_week"] > 0.2 + EPS for x in ws]))
                if ab:
                    s_["ladder_risk_of_mhat_abstain"] = float(np.mean([x["ladder_week_risk"][f"{x['m_hat']:.1f}"]
                                                                       for x in ab]))
            summ[n] = s_
        res[anc] = {"per_house": summ, "weeks": {n: house[n]["weeks"] for n in names}}
    # counterfactual anchor ladder over July-August per house (all seeds), with warm/cold split
    lad = {}
    for src in SOURCES:
        per = {}
        for sd in seeds:
            lr = lads[("T", sd)]["runs"]["E"]
            for m in MS:
                k = mkey(src, m)
                run = lr[k]
                r = {"runs": {"E": {"x": run}}}
                occ = ar.arr(r, "E", "x", "occ")
                Ls = ar.losses(r, "E", "x", 0, D)
                if "warm_cold" in run:
                    wc = run["warm_cold"]
                    Wm = np.asarray([wc[b]["warm_occ"] for b in sorted(wc)], float)
                    Cm = np.asarray([wc[b]["cold_occ"] for b in sorted(wc)], float)
                else:
                    Wm = Cm = None
                for i, n in enumerate(sorted(run["daily"])):
                    e = per.setdefault(n, {}).setdefault(f"{m:.1f}", {"risk": [], "warm": [], "cold": []})
                    e["risk"].append(float(Ls[i, ro.W:].mean()))
                    if Wm is not None:
                        o_ = occ[i, ro.W:].sum()
                        e["warm"].append(float(Wm[i, ro.W:].sum() / max(o_, 1)))
                        e["cold"].append(float(Cm[i, ro.W:].sum() / max(o_, 1)))
        lad[src] = {n: {m: {q: (float(np.mean(v)) if v else None) for q, v in e.items()} for m, e in d.items()}
                    for n, d in per.items()}
    res["ladder_curve_days14_end"] = lad
    print("A5 done", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not k.startswith("_")}
    return x


def main():
    hc, r1, out_f = sys.argv[1:4]
    t0 = time.time()
    rng = np.random.default_rng(20261201)
    ref_off = json.load(open(os.path.join(r1, "OFFLINE_R1.json")))["settings"]
    ana = json.load(open(os.path.join(r1, "ANALYSIS_R1.json")))
    ref_ana, ref_rs = ana["counterfactual"], ana["chained_realised"]
    ref_pb = json.load(open(os.path.join(r1, "PERBUILDING_R1.json")))["settings"]
    ref_cpb = json.load(open(os.path.join(r1, "CHAINED_SPLIT_PB_R1.json")))
    ref_ch = json.load(open(os.path.join(r1, "CHAINED_SPLIT_PB_CHRONOS_R1.json")))
    sub = submitted_records(hc)
    cfs, lads = load_cf(os.path.join(hc, "rev1")), load_ladder(os.path.join(hc, "rev1", "ladder"))
    print(f"loaded ({time.time() - t0:.0f}s)", flush=True)
    a1cf, note = a1_counterfactual(sub, cfs, lads, ref_off, ref_ana, ref_pb, rng)
    real, groups = load_realised(hc)
    a1rs = a1_realised(real, ref_rs, ref_cpb, ref_ch)
    a3 = a3_boot(a1cf, a1rs, rng)
    a2 = a2_gap(cfs, lads)
    a4 = a4_window(cfs, lads, ref_pb)
    a5 = a5_diagnosis(hc, groups, cfs, lads)
    res = {"definitions": __doc__, "A1": {"counterfactual": strip(a1cf), "realised": strip(a1rs), "note": note},
           "A2": a2, "A3": a3, "A4": a4, "A5": a5, "rng_seed": 20261201, "n_boot": N_BOOT,
           "wall_seconds": time.time() - t0}
    os.makedirs(os.path.dirname(os.path.abspath(out_f)), exist_ok=True)
    json.dump(res, open(out_f, "w"), indent=1)
    print("written", out_f, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
