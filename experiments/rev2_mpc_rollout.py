"""Counterfactual rollouts of the MPC reference family (second revision, reviewer 2 comment 5), one setting, one theta.

Each member mpc_th<theta> (src/mpc_controller.DistrictMPC on the June-identified ARX twin of prep_<S>.pkl) is rolled out
once over the evaluation period (July-August, setting T with its one-day lead-in) or over the training month June
(--period train, used only to check and tune the controller). The anchor rollouts are seed-independent (checked on the
stored counterfactual records: lam10 identical for seeds 0, 1, 5, 9 in both settings) and so is the MPC, so one rollout
per member serves every window; the environment is built with seed 0. Records are those of rev1_counterfactual.py
(S.record: daily occ / viol_occ / cost / cost_ref, kpis, seconds) plus the controller summary (open-loop check of
planned vs delivered cooling, one-step temperature error of the ARX prediction, LP solve time).

Checks (the run raises after saving if one fails): planned and delivered cooling agree within 1e-3 kWh in every
controlled building-hour; the record has the same days and buildings as the stored anchor run lam10.

Optional --bench_sac: wall time per decision of the deterministic SAC policy of seed 0 over 168 steps (for the
compute comparison), using the saved model in --model_dir.

Run: python experiments/rev2_mpc_rollout.py --setting T --theta 0.5 --prep_dir ~/hcsg/rev1/prep \
       --cf_dir ~/hcsg/rev1/counterfactual --output_dir ~/hcsg/rev2/mpc/rollouts [--period train] [--days 3]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

import rev1_common as rc
from citylearn_env import rollout

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mpc_forecast import make_mpc, FORECAST_KINDS  # noqa: E402

Q_TOL = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--period", default="eval", choices=["eval", "train"])
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--rho", type=float, default=100.0)
    ap.add_argument("--no_battery", action="store_true")
    ap.add_argument("--forecast", default="perfect", choices=FORECAST_KINDS,
                    help="perfect: measured future inputs; persistence: src/mpc_forecast.py information rule")
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--cf_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--bench_sac", action="store_true")
    ap.add_argument("--model_dir", default=None)
    args = ap.parse_args()
    seed = 0
    rc.seed_all(seed)
    S = rc.Setting(args.setting, days=args.days)
    prep = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))
    twin = prep["twin"]
    use_price = args.setting == "M"
    env = S.eval_env(seed) if args.period == "eval" else S.train_env(seed)
    t0 = time.time()
    pol = make_mpc(args.forecast)(env, twin, args.theta, args.horizon, args.rho, use_price, not args.no_battery)
    rollout(env, pol)
    rec = S.record(env, t0)
    summ = pol.summary()
    name = f"mpc_th{args.theta:.2f}"
    out = {"setting": args.setting, "seed_env": seed, "period": args.period,
           "period_hours": list(S.eval_period if args.period == "eval" else S.train_period), "days": args.days,
           "member": name, "theta": args.theta, "horizon": args.horizon, "rho": args.rho,
           "use_price": use_price, "battery": not args.no_battery, "git_commit": rc.git_commit(),
           "twin": {"source": os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"),
                    "mtime": time.ctime(os.path.getmtime(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"))),
                    "n_buildings": len(twin.theta)},
           "forecast": args.forecast,
           "information": ("perfect forecasts of weather, occupancy, set-point, non-shiftable load, DHW demand, PV, price"
                           if args.forecast == "perfect" else
                           "src/mpc_forecast.py: hour t observed if an active observation of the building, else (and "
                           "always for DHW demand) x[t-24]; hours t+1..t+23 by day-ahead persistence, for outdoor "
                           "temperature, irradiance, occupant count, cooling set-point, comfort band, PV, non-shiftable "
                           "load and DHW demand; hour of day and tariff (M) known"),
           "controller": summ, "runs": {"E": {name: rec}}}
    checks = {"open_loop_q": summ["open_loop_q_max_abs_diff"] <= Q_TOL and summ["n_checked"] > 0}
    if args.period == "eval" and not args.days:
        cf = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed0_lam.json")))
        ref = cf["runs"]["E"]["lam10"]["daily"]
        checks["same_layout_as_lam10"] = (sorted(ref) == sorted(rec["daily"]) and all(
            len(ref[b]["occ"]) == len(rec["daily"][b]["occ"]) and ref[b]["occ"] == rec["daily"][b]["occ"] for b in ref))
    out["checks"] = checks
    if args.bench_sac:
        if not args.model_dir:
            raise ValueError("--bench_sac needs --model_dir")
        e2 = S.eval_env(seed)
        agent, meta = rc.load_model(args.model_dir, S, seed, "grid", e2)
        obs, _ = e2.reset()
        f = S.policy(agent, e2)
        nb = min(168, e2.time_steps - 2)
        tb = time.perf_counter()
        for _ in range(nb):
            obs, _, term, trunc, _ = e2.step(f(obs))
        out["sac_bench"] = {"model": meta["path"], "steps": nb,
                            "ms_per_district_step": 1000 * (time.perf_counter() - tb) / nb,
                            "note": "includes the CityLearn step; subtract env_ms_per_step for the policy alone"}
        e3 = S.eval_env(seed); obs, _ = e3.reset()
        zero = [[0.0] * len(b.active_actions) for b in e3.buildings]
        tb = time.perf_counter()
        for _ in range(nb):
            obs, _, term, trunc, _ = e3.step(zero)
        out["sac_bench"]["env_ms_per_step"] = 1000 * (time.perf_counter() - tb) / nb
    out["wall_seconds"] = time.time() - t0
    os.makedirs(args.output_dir, exist_ok=True)
    tag = f"{args.setting}_{args.period}_{name}{args.tag}" + (f"_smoke{args.days}d" if args.days else "")
    path = os.path.join(args.output_dir, f"mpc_{tag}.json")
    json.dump(out, open(path, "w"))
    v = sum(sum(d["viol_occ"]) for d in rec["daily"].values()) / max(sum(sum(d["occ"]) for d in rec["daily"].values()), 1)
    c = sum(sum(d["cost"]) for d in rec["daily"].values()) / sum(sum(d["cost_ref"]) for d in rec["daily"].values())
    print(f"SAVED {path} viol {v:.3f} cost {c:.3f} {json.dumps(summ)} checks {checks} wall {out['wall_seconds']:.0f}s",
          flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"check failed: {checks}")


if __name__ == "__main__":
    main()
