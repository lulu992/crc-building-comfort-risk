"""Offline first-revision analyses of the stored rolling-protocol records (no simulation).

For settings M (results_rolling) and T (results_tx_nm), the SAC blend and the scaled anchor, 14-day calibration and
7-day deployment windows, targets alpha in ALPHAS:

  rules     crc     CRC on the monotone envelope with abstention (the Letter's rule)
            plugin  plug-in rule on the envelope
            ltt     Learn-then-Test with the Hoeffding-Bentkus p-value, fixed-sequence testing from the anchor towards
                    lambda = 0 on the raw losses, delta = 0.1: a high-probability alternative (reviewer 2, comment 2)
  per (seed, window): certified?, district risk, worst-building risk, cost of the deployment week (anchor when the rule
            abstains), and the anchor's own risk in abstained weeks (reviewer 2, comment 1)

  uncertainty (reviewer 2, comments 1 and 4; reviewer 1, comment 5)
            seeds       mean over windows per training seed, then mean and 95% t-interval over the ten seeds
            block       two-stage bootstrap: seeds resampled with replacement and the 42 overlapping windows resampled
                        as 6 blocks of 7 consecutive windows, the same blocks for every seed (keeps the common weather
                        and the window overlap together); buildings are kept together inside the district quantity
            disjoint    the 6 non-overlapping weeks (window starts 0, 7, ..., 35) only: exact counts
  paired    CRC-SAC minus CRC-anchor and CRC-SAC minus the always-on anchor over the common timeline (abstentions
            included), with the same block bootstrap
  load strata (reviewer 3, comment 3): deployment weeks split into tertiles of their mean ideal cooling load
            (from WEATHER_LOAD.json, rev1_weather.py) and their mean outdoor temperature

Run: python experiments/rev1_offline.py <results_rolling> <results_tx_nm> <weather_load_json> <out_dir>
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import analyze_rolling as ar  # noqa: E402

W, H = 14, ar.HORIZON
ALPHAS = (0.10, 0.15, 0.20, 0.25, 0.30)
DELTA = 0.10
N_BOOT = 2000
EPS = 1e-12


# ------------------------------------------------------------------------------------------------------------------
def hb_pvalue(rhat, n, alpha):
    """Hoeffding-Bentkus p-value for H0: R > alpha, losses in [0, 1] (Bates et al. 2021; Angelopoulos et al. 2021)."""
    a = min(rhat, alpha)
    if a <= 0:
        h1 = math.log(1 / (1 - alpha))
    else:
        h1 = a * math.log(a / alpha) + (1 - a) * math.log((1 - a) / (1 - alpha))
    p_h = math.exp(-n * h1)
    k = math.ceil(n * rhat)
    # P(Binomial(n, alpha) <= k)
    logs = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(alpha)
            + (n - j) * math.log(1 - alpha) for j in range(0, min(k, n) + 1)]
    m = max(logs)
    p_b = math.e * math.exp(m) * sum(math.exp(x - m) for x in logs)
    return min(p_h, p_b, 1.0)


def ltt(L, alpha, delta=DELTA):
    """L: (n, K) raw losses, K-1 = anchor. Fixed-sequence test from K-1 down; returns smallest rejected index or None."""
    n, K = L.shape
    sel = None
    for k in range(K - 1, -1, -1):
        if hb_pvalue(float(L[:, k].mean()), n, alpha) <= delta:
            sel = k
        else:
            break
    return sel


def select(rule, raw, alpha):
    E = ar.envelope(raw)
    if rule == "crc":
        return ar.crc(E, alpha)
    if rule == "plugin":
        ok = np.nonzero(E.mean(0) <= alpha + EPS)[0]
        return int(ok[0]) if len(ok) else None
    if rule == "ltt":
        return ltt(raw, alpha)
    raise ValueError(rule)


# ------------------------------------------------------------------------------------------------------------------
def week_stats(r, key, s):
    LB = ar.losses(r, "E", key, s + W, s + W + H)
    return float(LB.mean()), float(LB.mean(1).max()), ar.cost_ratio(r, "E", key, s + W, s + W + H)


def records(r, starts, rules):
    """rows[rule][alpha] = list over windows of dicts."""
    nl = ar.n_lam(r)
    wk = {k: [week_stats(r, f"lam{k}", s) for s in starts] for k in range(nl)}
    out = {rule: {a: [] for a in ALPHAS} for rule in rules}
    for j, s in enumerate(starts):
        raw = ar.loss_cube(r, "E", s, s + W).reshape(-1, nl)
        for rule in rules:
            for a in ALPHAS:
                k = select(rule, raw, a)
                kk = nl - 1 if k is None else k
                rk, wo, c = wk[kk][j]
                out[rule][a].append({"cert": k is not None, "risk": rk, "worst": wo, "cost": c,
                                     "anchor_risk": wk[nl - 1][j][0], "anchor_cost": wk[nl - 1][j][2],
                                     "start": s})
    return out


def metrics(rows, alpha):
    """rows: list over (seed, window). Quantities of the Letter, plus the common-timeline ones."""
    cert = np.array([x["cert"] for x in rows]); risk = np.array([x["risk"] for x in rows])
    worst = np.array([x["worst"] for x in rows]); cost = np.array([x["cost"] for x in rows])
    m = {"cert_rate": cert.mean(), "R_bound_est": (risk * cert).mean(), "risk_all": risk.mean(),
         "cost_all": cost.mean(), "exceed_all": (risk > alpha + EPS).mean()}
    if cert.any():
        m.update({"R_cert": risk[cert].mean(), "hit": (risk[cert] <= alpha + EPS).mean(),
                  "worst_cert": worst[cert].mean(), "worst_exceed": (worst[cert] > alpha + EPS).mean(),
                  "cost_cert": cost[cert].mean()})
    if (~cert).any():
        m["abstain_risk"] = risk[~cert].mean()
    return {k: float(v) for k, v in m.items()}


def t_interval(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    tq = {9: 2.262, 4: 2.776, 19: 2.093}.get(len(x) - 1)
    if tq is None:
        raise ValueError(f"no t quantile for {len(x)} values")
    h = tq * x.std(ddof=1) / math.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


def block_boot(per_seed_rows, alpha, rng, keys, n_blocks=6, block=7):
    """per_seed_rows: list over seeds of lists over windows (42). Returns percentile 95% CIs of metrics."""
    S = len(per_seed_rows); nw = len(per_seed_rows[0])
    if nw != n_blocks * block:
        raise ValueError(f"{nw} windows, expected {n_blocks * block}")
    draws = {k: [] for k in keys}
    for _ in range(N_BOOT):
        ss = rng.integers(0, S, size=S) if S > 1 else np.zeros(1, int)
        bb = rng.integers(0, n_blocks, size=n_blocks)
        rows = [per_seed_rows[i][b * block + t] for i in ss for b in bb for t in range(block)]
        m = metrics(rows, alpha)
        for k in keys:
            if k in m:
                draws[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) > N_BOOT * 0.5 else None
            for k, v in draws.items()}


def paired_boot(a_rows, b_rows, field, rng, n_blocks=6, block=7):
    """a_rows, b_rows: lists over seeds of window rows (b may have one 'seed', reused). Mean difference a - b of field."""
    S = len(a_rows)
    def diff(ss, bb):
        d = []
        for i in ss:
            bi = b_rows[i if len(b_rows) > 1 else 0]
            for b in bb:
                for t in range(block):
                    j = b * block + t
                    d.append(a_rows[i][j][field] - bi[j][field])
        return float(np.mean(d))
    point = diff(range(S), range(n_blocks))
    draws = [diff(rng.integers(0, S, size=S), rng.integers(0, n_blocks, size=n_blocks)) for _ in range(N_BOOT)]
    return {"mean": point, "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}


# ------------------------------------------------------------------------------------------------------------------
def analyse_setting(rs, noop, load, rng):
    D = ar.n_days(rs[0], "E")
    starts = list(range(0, D - W - H + 1))
    rules = ("crc", "plugin", "ltt")
    fams = {"sac": [records(r, starts, rules) for r in rs]}
    if noop is not None:
        fams["anchor"] = [records(noop, starts, rules)]
    keys = ("cert_rate", "R_bound_est", "R_cert", "hit", "worst_cert", "worst_exceed", "cost_cert", "risk_all",
            "cost_all", "abstain_risk")
    res = {"n_seeds": len(rs), "n_windows": len(starts), "families": {}}
    for fam, per_seed in fams.items():
        res["families"][fam] = {}
        for rule in rules:
            res["families"][fam][rule] = {}
            for a in ALPHAS:
                rows_s = [ps[rule][a] for ps in per_seed]
                allrows = [x for rr in rows_s for x in rr]
                m = metrics(allrows, a)
                seedm = [metrics(rr, a) for rr in rows_s]
                seed_ci = {k: t_interval([sm[k] for sm in seedm]) for k in keys
                           if len(seedm) > 1 and all(k in sm for sm in seedm)}
                disj = [x for rr in rows_s for x in rr if x["start"] % H == 0]
                dm = metrics(disj, a)
                entry = {"point": m, "seed_t95": seed_ci, "block_boot95": block_boot(rows_s, a, rng, keys),
                         "disjoint_weeks": {"n": len(disj), "n_cert": int(sum(x["cert"] for x in disj)),
                                            "n_cert_hit": int(sum(x["cert"] and x["risk"] <= a + EPS for x in disj)),
                                            "metrics": dm}}
                if load is not None:
                    entry["load_strata"] = strata(allrows, a, load)
                res["families"][fam][rule][str(a)] = entry
    # paired comparisons on the common timeline (abstentions included)
    res["paired"] = {}
    for a in ALPHAS:
        sac = [ps["crc"][a] for ps in fams["sac"]]
        pr = {}
        if "anchor" in fams:
            anc = [ps["crc"][a] for ps in fams["anchor"]]
            pr["crc_sac_minus_crc_scaled_anchor"] = {f: paired_boot(sac, anc, f, rng) for f in ("risk", "cost")}
        always = [[{**x, "risk": x["anchor_risk"], "cost": x["anchor_cost"]} for x in rr] for rr in sac]
        pr["crc_sac_minus_always_anchor"] = {f: paired_boot(sac, always, f, rng) for f in ("risk", "cost")}
        plug = [ps["plugin"][a] for ps in fams["sac"]]
        pr["crc_sac_minus_plugin_sac"] = {f: paired_boot(sac, plug, f, rng) for f in ("risk", "cost")}
        res["paired"][str(a)] = pr
    return res


def strata(rows, alpha, load):
    """Tertiles of the deployment week's mean ideal cooling load (district) and mean outdoor temperature."""
    out = {}
    for var in ("load", "temp"):
        v = np.array([np.mean(load[var][x["start"] + W:x["start"] + W + H]) for x in rows])
        q = np.quantile(v, [1 / 3, 2 / 3])
        lab = np.digitize(v, q)
        out[var] = {"cuts": q.tolist()}
        for t, name in enumerate(("low", "mid", "high")):
            sub = [x for x, l in zip(rows, lab) if l == t]
            out[var][name] = {"n": len(sub), "range": [float(v[lab == t].min()), float(v[lab == t].max())],
                              **metrics(sub, alpha)}
    return out


def main():
    d_m, d_t, wl, out_d = sys.argv[1:5]
    rng = np.random.default_rng(20261118)
    weather = json.load(open(wl))
    res = {"W": W, "H": H, "alphas": list(ALPHAS), "delta_ltt": DELTA, "n_boot": N_BOOT, "settings": {}}
    for d in (d_m, d_t):
        runs = ar.load(d)
        for s, rs in sorted(runs.items()):
            if s not in ("M", "T"):
                continue
            f = os.path.join(d, f"ablation_noop_{s}.json")
            noop = json.load(open(f)) if os.path.exists(f) else None
            if noop is None:
                raise FileNotFoundError(f)
            res["settings"][s] = analyse_setting(rs, noop, weather[s]["daily_eval"], rng)
            print(f"{s}: {len(rs)} seeds done", flush=True)
    os.makedirs(out_d, exist_ok=True)
    json.dump(res, open(os.path.join(out_d, "OFFLINE_R1.json"), "w"), indent=1)
    for s, r in res["settings"].items():
        for a in ("0.1", "0.2", "0.3"):
            for rule in ("crc", "plugin", "ltt"):
                e = r["families"]["sac"][rule][a]
                p = e["point"]
                print(f"{s} a={a} {rule:6s} cert {p['cert_rate']:.2f} hit {p.get('hit', float('nan')):.2f} "
                      f"R_bound {p['R_bound_est']:.3f} CI {e['block_boot95']['R_bound_est']} "
                      f"cost_all {p['cost_all']:.3f} abst_risk {p.get('abstain_risk', float('nan')):.3f}")
    print("written", os.path.join(out_d, "OFFLINE_R1.json"))


if __name__ == "__main__":
    main()
