"""Independence check for per-building calibration (one setting, one seed).

Per-building CRC composes, offline, building b's daily records from the district rollout at lambda_b. This is valid
only if building b's comfort and cost do not depend on the other buildings' actions. Checked here by simulation with a
per-building blend a_b = (1 - lambda_b) * a_SAC,b + lambda_b * a_anchor,b (lambda_b = 1 never uses the SAC action, as
rev1_common.Setting.blend), using the grid SAC and the anchor gains of the counterfactual records of this seed:

  A  all buildings 0.5                       (must equal the counterfactual run lam5 for every building)
  B  b0 = 0.5, others 0                      (b0 must equal A's b0 / lam5's b0; others must equal lam0's)
  C  b0 = 1.0, others 0                      (others must equal B's others: another building under two settings of b0)
  D  b0 = 0,   others 1.0                    (b0 must equal lam0's b0; others must equal lam10's)
  E  estimated anchor: b0 = 0.5, others 0    (b0 must equal est_lam5's b0; others must equal est_lam0's)

b0 = the first building in sorted name order (the order of analyze_rolling.arr). Compared: the daily records occ,
viol_occ, cost, cost_ref (exact equality) and the hourly indoor temperature and net electricity consumption of the
compared buildings (max abs difference between simulated runs).

Run: python experiments/rev1_perbuilding_check.py --setting M --seed 0 --model_dir ~/hcsg/rev1/models \
       --prep_dir ~/hcsg/rev1/prep --cf_dir ~/hcsg/rev1/counterfactual --output_dir ~/hcsg/rev1/perbuilding
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import rev1_common as rc
import rev1_tools as rt
from citylearn_env import rollout

FIELDS = ("occ", "viol_occ", "cost", "cost_ref")


def blend_per_building(S, agent, env, lam_of, gain, demand=None):
    """lam_of: building name -> lambda. Same arithmetic as Setting.blend, building by building."""
    fb = S.anchor(env, gain, demand)
    lams = [float(lam_of[b.name]) for b in env.buildings]

    def f(obs):
        a_r = fb(obs)
        if all(l >= 1.0 for l in lams):
            return a_r
        if isinstance(agent, rt.DemandInformedSAC):
            agent.feature_env = env
        a_s = agent.predict(obs, deterministic=True)
        return [np.asarray(r).tolist() if l >= 1.0 else ((1.0 - l) * np.asarray(s) + l * np.asarray(r)).tolist()
                for s, r, l in zip(a_s, a_r, lams)]
    return f


def hourly(S, env):
    h0 = S.lead_in(env)
    return {b.name: {"T": np.asarray(b.indoor_dry_bulb_temperature, float)[h0:env.time_steps],
                     "net": np.asarray(b.net_electricity_consumption, float)[h0:env.time_steps]}
            for b in env.buildings}


def same_daily(d1, d2, names):
    """Exact equality of the daily records of the given buildings; returns (equal, first difference)."""
    for n in names:
        for k in FIELDS:
            if d1[n][k] != d2[n][k]:
                diff = [i for i, (x, y) in enumerate(zip(d1[n][k], d2[n][k])) if x != y]
                return False, {"building": n, "field": k, "n_days_differ": len(diff), "first_day": diff[0] if diff else None}
    return True, None


def max_hourly_diff(h1, h2, names):
    return {k: float(max(np.max(np.abs(h1[n][k] - h2[n][k])) for n in names)) for k in ("T", "net")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--cf_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting)
    est = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))["estimator"]
    cf_lam = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_lam.json")))
    cf_est = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_est.json")))
    g_ideal, g_est = float(cf_lam["anchor_gain"]), float(cf_lam["anchor_gain_est"])
    if float(cf_est["anchor_gain_est"]) != g_est:
        raise RuntimeError("anchor_gain_est differs between cf group files")
    ref = {k: cf_lam["runs"]["E"][k]["daily"] for k in ("lam0", "lam5", "lam10")}
    ref.update({k: cf_est["runs"]["E"][k]["daily"] for k in ("est_lam0", "est_lam5")})
    if cf_lam["lambda_grid"][5] != 0.5:
        raise RuntimeError(cf_lam["lambda_grid"])

    env0 = S.eval_env(args.seed)
    agent, meta = rc.load_model(args.model_dir, S, args.seed, "grid", env0)
    names = sorted(b.name for b in env0.buildings)
    b0, others = names[0], names[1:]

    def lam_map(x0, xo):
        return {n: (x0 if n == b0 else xo) for n in names}

    configs = {"A": (lam_map(0.5, 0.5), "ideal"), "B": (lam_map(0.5, 0.0), "ideal"), "C": (lam_map(1.0, 0.0), "ideal"),
               "D": (lam_map(0.0, 1.0), "ideal"), "E": (lam_map(0.5, 0.0), "est")}
    daily, hr, secs = {}, {}, {}
    t_all = time.time()
    for c, (lm, src) in configs.items():
        t0 = time.time()
        env = S.eval_env(args.seed)
        if src == "ideal":
            pol = blend_per_building(S, agent, env, lm, g_ideal)
        else:
            pol = blend_per_building(S, agent, env, lm, g_est, rt.estimated_demand_source(est, env))
        rollout(env, pol)
        daily[c] = json.loads(json.dumps(S.daily(env)))
        hr[c] = hourly(S, env)
        secs[c] = time.time() - t0
        print(f"[{args.setting} seed{args.seed}] config {c} done ({time.time() - t_all:.0f}s)", flush=True)

    checks = {}

    def chk(name, da, db, who, ha=None, hb=None):
        eq, first = same_daily(da, db, who)
        e = {"equal": eq, "first_difference": first, "n_buildings": len(who)}
        if ha is not None:
            e["max_abs_hourly_diff"] = max_hourly_diff(ha, hb, who)
        checks[name] = e
        print(f"  {name:55s} equal={eq} {first or ''} {e.get('max_abs_hourly_diff', '')}", flush=True)

    chk("A_all_vs_cf_lam5", daily["A"], ref["lam5"], names)
    chk("B_b0_vs_A_b0", daily["B"], daily["A"], [b0], hr["B"], hr["A"])
    chk("B_b0_vs_cf_lam5_b0", daily["B"], ref["lam5"], [b0])
    chk("B_others_vs_cf_lam0_others", daily["B"], ref["lam0"], others)
    chk("C_others_vs_B_others (b0 at 1.0 vs 0.5)", daily["C"], daily["B"], others, hr["C"], hr["B"])
    chk("C_b0_vs_cf_lam10_b0", daily["C"], ref["lam10"], [b0])
    chk("D_b0_vs_cf_lam0_b0", daily["D"], ref["lam0"], [b0])
    chk("D_others_vs_cf_lam10_others", daily["D"], ref["lam10"], others)
    chk("E_b0_vs_cf_est_lam5_b0", daily["E"], ref["est_lam5"], [b0])
    chk("E_others_vs_cf_est_lam0_others", daily["E"], ref["est_lam0"], others)
    # contrast: the composed configurations really differ from the uniform ones at the district level
    chk("contrast_B_all_vs_A_all (expected to differ)", daily["B"], daily["A"], names)

    rec = {"setting": args.setting, "seed": args.seed, "b0": b0, "n_buildings": len(names),
           "anchor_gain": g_ideal, "anchor_gain_est": g_est, "model": meta, "git_commit": rc.git_commit(),
           "configs": {c: {"lambda": lm, "anchor": src, "seconds": secs[c]} for c, (lm, src) in configs.items()},
           "checks": checks,
           "independent": all(v["equal"] for k, v in checks.items() if not k.startswith("contrast")),
           "wall_seconds": time.time() - t_all}
    os.makedirs(args.output_dir, exist_ok=True)
    p = os.path.join(args.output_dir, f"check_{args.setting}_seed{args.seed}.json")
    json.dump(rec, open(p, "w"), indent=1)
    print("SAVED", p, "independent:", rec["independent"], flush=True)


if __name__ == "__main__":
    main()
