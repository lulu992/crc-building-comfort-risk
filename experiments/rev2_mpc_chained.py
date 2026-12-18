"""Realised-state chained deployment of the MPC reference family with district CRC (second revision, reviewer 2
comment 5), exact twin, one setting, one anchor source, one alpha.

Mechanics are those of rev1_chained.run_alpha (imported unchanged): the plant is stepped hour by hour through July and
August; at every weekly boundary d the plant state of day d - 14 is deep-copied, every member is re-simulated on the
copy over [d - 14, d), CRC on the monotone envelope of all B x 14 building-day losses selects a member (abstention: the
anchor), and the selected member runs on the plant for [d, d + 7). Days before the first boundary and the lead-in
hours of setting T run the anchor. Members: mpc_th<theta> (src/mpc_controller.DistrictMPC built on the environment it
controls, so that a twin copy is controlled by its own MPC instance) for theta in THETAS, then the anchor with the ideal
load or the June-fitted estimate at the June-chosen gain stored in the counterfactual records.

Mechanics check (as rev1_chained): the twin losses of the second boundary for the middle member must equal a fresh
rollout from reset (anchor up to the snapshot day, then the member); max_abs_diff must be 0.

Run: python experiments/rev2_mpc_chained.py --setting T --anchor ideal --alpha 0.2 --prep_dir ~/hcsg/rev1/prep \
       --cf_dir ~/hcsg/rev1/counterfactual --output_dir ~/hcsg/rev2/mpc/chained [--days 30]
"""
import argparse
import json
import os
import pickle
import sys
import time
import types

import numpy as np

import rev1_common as rc
import rev1_tools as rt
import analyze_rolling as ar
from rev1_chained import run_alpha, step_hours

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mpc_forecast import make_mpc, FORECAST_KINDS  # noqa: E402

THETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--anchor", required=True, choices=["ideal", "est"])
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--forecast", default="perfect", choices=FORECAST_KINDS)
    ap.add_argument("--no_battery", action="store_true")
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--cf_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    seed = 0
    rc.seed_all(seed)
    S = rc.Setting(args.setting, days=args.days)
    prep = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))
    est, twin = prep["estimator"], prep["twin"]
    cf = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{seed}_lam.json")))
    gain = float(cf["anchor_gain"] if args.anchor == "ideal" else cf["anchor_gain_est"])
    use_price = args.setting == "M"

    def dem(e):
        return None if args.anchor == "ideal" else rt.estimated_demand_source(est, e)
    mpc_cls = make_mpc(args.forecast)
    members = [(lambda e, th=th: mpc_cls(e, twin, th, 24, 100.0, use_price, not args.no_battery)) for th in THETAS]
    members.append(lambda e: S.anchor(e, gain, dem(e)))
    names = [f"mpc_th{th:.2f}" for th in THETAS] + ["anchor"]
    ns = types.SimpleNamespace(seed=seed, W=14, twin="exact", temp_sd=0.0, soc_sd=0.0)
    t0 = time.time()
    plant, info, check_cube = run_alpha(S, ns, args.alpha, members, None, np.random.default_rng(1000))
    rec = S.record(plant, t0)
    rec.update(info)
    suffix = ("_fc" if args.forecast == "persistence" else "") + ("_nobat" if args.no_battery else "")
    tag = f"{args.setting}_{args.anchor}_a{args.alpha:.2f}{suffix}" + (f"_smoke{args.days}d" if args.days else "")
    out = {"setting": args.setting, "family": "mpc", "twin": "exact", "anchor": args.anchor, "anchor_gain": gain,
           "forecast": args.forecast, "battery": not args.no_battery,
           "members": names, "thetas": list(THETAS), "W": 14, "H": ar.HORIZON, "alpha": args.alpha,
           "days": args.days, "git_commit": rc.git_commit(), "runs": {str(args.alpha): rec}}
    print(f"[{tag}] {sum(w['certified'] for w in info['weeks'])}/{len(info['weeks'])} weeks certified, "
          f"{time.time() - t0:.0f}s", flush=True)
    if check_cube is not None:
        k = len(members) // 2
        d0, cube = check_cube
        env = S.eval_env(seed); o, _ = env.reset()
        o = step_hours(env, o, members[-1](env), S.lead_in(env) + 24 * d0)
        step_hours(env, o, members[k](env), 24 * ns.W)
        ref = S.window_losses(env, d0, d0 + ns.W)
        diff = float(np.max(np.abs(ref - cube[:, :, k])))
        out["mechanics_check"] = {"member": names[k], "snapshot_day": d0, "max_abs_diff": diff}
        dl = ar.losses({"runs": {"E": {"x": {"daily": S.daily(plant)}}}}, "E", "x", 0, len(info["day_member"]))
        wl = S.window_losses(plant, 0, len(info["day_member"]))
        out["window_losses_match_daily"] = float(np.max(np.abs(dl - wl))) == 0.0
    out["wall_seconds"] = time.time() - t0
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"rsmpc_{tag}.json")
    json.dump(out, open(path, "w"))
    print("SAVED", path, f"wall {out['wall_seconds']:.0f}s", out.get("mechanics_check"), flush=True)
    if out.get("mechanics_check", {}).get("max_abs_diff", 0.0) != 0.0 or out.get("window_losses_match_daily") is False:
        raise RuntimeError(f"mechanics check failed: {out.get('mechanics_check')}")


if __name__ == "__main__":
    main()
