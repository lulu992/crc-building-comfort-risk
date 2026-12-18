"""Chained deployment with calibration from REALISED states (reviewer 2, comment 3; reviewer 1, comment 6).

In the Letter's chained deployment the calibration window of week k was cut from counterfactual rollouts that start at
the beginning of the evaluation period, not from the state the deployed controller had actually reached. Here the
deployment is simulated hour by hour on the plant and, at every week boundary s, the calibration rollouts of the W days
[s - W, s) are re-simulated for every member of the controller family starting from a copy of the plant state that the
deployed chain actually had at day s - W. The calibration simulator (the "twin") is one of

  exact      an exact copy of the plant (CityLearn's LSTM building): isolates the realised-state change
  arx        the same copy with its indoor-temperature model replaced by the ARX twin identified on June
             (rev1_prep.py): a calibration model specified independently of the plant that audits the deployment
  arxnoise   arx, and the twin's initial indoor temperature and storage states of charge are perturbed with Gaussian
             noise (sd temp_sd deg C, soc_sd of capacity) at every boundary: state-estimation error

and the anchor reads either the ideal cooling load (ideal) or the June-fitted estimate (est). The selected member
(pooled CRC on the monotone envelope, with abstention, as in the Letter) then runs the deployment week on the plant;
days [0, W) and abstained weeks run the anchor. Deployment losses are always measured on the plant.

Families: sac (blend of the grid-only SAC with the anchor, lambda = 0, 0.1, ..., 1), cost (same with the cost-reward
SAC), lagrdi (demand-informed Lagrangian SACs with thresholds 0.30, 0.20, 0.10, 0.05, then the anchor).

Mechanics check: with the exact twin, the calibration losses of the first boundary must equal a fresh rollout of the
same member from reset (no state has been carried over yet).

Run: python experiments/rev1_chained.py --setting M --seed 0 --family sac --twin exact --anchor ideal \
       --model_dir ~/hcsg/rev1/models --prep_dir ~/hcsg/rev1/prep --output_dir ~/hcsg/rev1/chained
"""
import argparse
import copy
import json
import os
import pickle
import time

import numpy as np

import rev1_common as rc
import rev1_tools as rt
import analyze_rolling as ar

ALPHAS = (0.10, 0.15, 0.20, 0.25, 0.30)


def build_family(S, args, models, est, g_ideal, g_est):
    """List of member constructors member(env) -> policy, cheapest first, the anchor last."""
    if args.anchor == "ideal":
        gain, dem = g_ideal, (lambda e: None)
    else:
        gain, dem = g_est, (lambda e: rt.estimated_demand_source(est, e))
    if args.family in ("sac", "cost"):
        agent = models["grid" if args.family == "sac" else "cost"][0]
        lambdas = np.linspace(0.0, 1.0, 11).tolist()
        members = [(lambda e, lam=lam: S.blend(agent, e, lam, gain, dem(e))) for lam in lambdas]
        names = [f"lam{lam:.1f}" for lam in lambdas]
    else:
        members, names = [], []
        for t in sorted(rc.LAGR_TAUS, reverse=True):
            a = models[f"lagrdi{t:.2f}"][0]
            members.append(lambda e, a=a: S.policy(a, e)); names.append(f"lagrdi{t:.2f}")
        members.append(lambda e: S.anchor(e, gain, dem(e))); names.append("anchor")
    return members, names


def step_hours(env, obs, policy, n):
    for _ in range(n):
        obs, _, term, trunc, _ = env.step(policy(obs))
        if term or trunc:
            raise RuntimeError("episode ended inside a calibration or deployment block")
    return obs


def calibrate(S, args, snap, members, d0, d1, twin_model, rng):
    """(B, d1 - d0, K) losses of every member re-simulated on the twin from the snapshot taken at day d0."""
    env0, obs0 = snap
    cube, noise = [], None
    noise_seed = int(rng.integers(1 << 32))     # one state estimate per boundary, shared by all members
    for k, mk in enumerate(members):
        tw = copy.deepcopy(env0)
        obs = [list(o) for o in obs0]
        if args.twin in ("arx", "arxnoise"):
            twin_model.install(tw)
        if args.twin == "arxnoise":
            noise = rt.perturb_state(tw, np.random.default_rng(noise_seed), args.temp_sd, args.soc_sd)
            obs = tw.observations
        step_hours(tw, obs, mk(tw), 24 * (d1 - d0))
        cube.append(S.window_losses(tw, d0, d1))
    return np.stack(cube, axis=-1), noise


def run_alpha(S, args, alpha, members, twin_model, seed_rng):
    plant = S.eval_env(args.seed)
    obs, _ = plant.reset()
    h0 = S.lead_in(plant)
    nd = (plant.time_steps - h0) // 24
    K, W, H = len(members), args.W, ar.HORIZON
    starts = list(range(W, nd - H + 1, H))
    sched = [K - 1] * nd
    fns = {}
    def fn(k):
        if k not in fns:
            fns[k] = members[k](plant)
        return fns[k]
    obs = step_hours(plant, obs, fn(K - 1), h0)               # lead-in hours (setting T) run the anchor
    snaps, weeks, check_cube = {}, [], None
    snap_days = {s - W for s in starts}
    t_cal = 0.0
    for d in range(nd):
        if d in snap_days:
            snaps[d] = (copy.deepcopy(rt.detach_dynamics(plant)), [list(o) for o in obs])
        if d in starts:
            t0 = time.time()
            cube, noise = calibrate(S, args, snaps.pop(d - W), members, d - W, d, twin_model, seed_rng)
            t_cal += time.time() - t0
            # mechanics check uses the second boundary when it exists: its snapshot (day H) is mid-episode and all
            # days before it ran the anchor, so a fresh rollout can reproduce it
            if len(weeks) == min(1, len(starts) - 1):
                check_cube = (d - W, cube)
            env_l = ar.envelope(cube).reshape(-1, K)
            k = ar.crc(env_l, alpha)
            for dd in range(d, min(d + H, nd)):
                sched[dd] = K - 1 if k is None else k
            weeks.append({"start": d, "selected": k, "certified": k is not None,
                          "cal_mean_raw": cube.reshape(-1, K).mean(0).tolist(),
                          "cal_mean_env": env_l.mean(0).tolist(), "noise": noise})
        if d == nd - 1:
            break
        obs = step_hours(plant, obs, fn(sched[d]), 24)
    # last recorded day: an episode of N hours allows N - 1 steps, and the final step terminates it. The days after
    # the last deployment week run the anchor and are not scored.
    for _ in range(24):
        obs, _, term, trunc, _ = plant.step(fn(sched[nd - 1])(obs))
        if term or trunc:
            break
    if not (term or trunc):
        raise RuntimeError("plant episode did not end on the last recorded day")
    if starts and starts[-1] + H > nd - 1:
        raise RuntimeError("a scored deployment day falls on the truncated last day")
    return plant, {"alpha": alpha, "week_starts": starts, "weeks": weeks, "day_member": sched,
                   "scored_days": [starts[0], starts[-1] + H] if starts else None,
                   "calibration_seconds": t_cal}, check_cube


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--family", required=True, choices=["sac", "cost", "lagrdi"])
    ap.add_argument("--twin", required=True, choices=["exact", "arx", "arxnoise"])
    ap.add_argument("--anchor", required=True, choices=["ideal", "est"])
    ap.add_argument("--alphas", default=",".join(str(a) for a in ALPHAS))
    ap.add_argument("--W", type=int, default=14)
    ap.add_argument("--temp_sd", type=float, default=0.5)
    ap.add_argument("--soc_sd", type=float, default=0.1)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    prep = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))
    est, twin_model = prep["estimator"], prep["twin"]
    env0 = S.eval_env(args.seed)
    kinds = {"sac": ["grid"], "cost": ["cost"], "lagrdi": [f"lagrdi{t:.2f}" for t in rc.LAGR_TAUS]}[args.family]
    models = {k: rc.load_model(args.model_dir, S, args.seed, k, env0) for k in kinds}
    g_ideal, _ = rc.choose_gain(S, args.seed)
    g_est, _ = rc.choose_gain(S, args.seed, demand_factory=lambda e: rt.estimated_demand_source(est, e))
    members, names = build_family(S, args, models, est, g_ideal, g_est)
    tag = f"{args.setting}_seed{args.seed}_{args.family}_{args.twin}_{args.anchor}"
    if len(args.alphas.split(",")) == 1:          # one process per target: one file per target
        tag += f"_a{float(args.alphas):.2f}"
    out = {"setting": args.setting, "seed": args.seed, "family": args.family, "twin": args.twin,
           "anchor": args.anchor, "members": names, "W": args.W, "H": ar.HORIZON, "anchor_gain": g_ideal,
           "anchor_gain_est": g_est, "temp_sd": args.temp_sd, "soc_sd": args.soc_sd, "git_commit": rc.git_commit(),
           "models": {k: v[1] for k, v in models.items()}, "runs": {}}
    t_all = time.time()
    seed_rng = np.random.default_rng(1000 + args.seed)
    for alpha in [float(a) for a in args.alphas.split(",")]:
        t0 = time.time()
        plant, info, check_cube = run_alpha(S, args, alpha, members, twin_model, seed_rng)
        rec = S.record(plant, t0)
        rec.update(info)
        out["runs"][str(alpha)] = rec
        print(f"[{tag}] alpha {alpha}: {sum(w['certified'] for w in info['weeks'])}/{len(info['weeks'])} weeks "
              f"certified, {time.time() - t0:.0f}s", flush=True)
        if args.twin == "exact" and "mechanics_check" not in out:
            # fresh rollout of the middle member from reset (anchor during the lead-in), compared on [0, W)
            k = len(members) // 2
            d0, cube = check_cube
            env = S.eval_env(args.seed); o, _ = env.reset()
            o = step_hours(env, o, members[-1](env), S.lead_in(env) + 24 * d0)
            step_hours(env, o, members[k](env), 24 * args.W)
            ref = S.window_losses(env, d0, d0 + args.W)
            diff = float(np.max(np.abs(ref - cube[:, :, k])))
            out["mechanics_check"] = {"member": names[k], "snapshot_day": d0, "max_abs_diff": diff}
            if diff != 0.0:
                raise RuntimeError(f"realised-state calibration at the first boundary differs from a fresh rollout: {diff}")
            # the window losses agree with the daily records used everywhere else
            dl = ar.losses({"runs": {"E": {"x": {"daily": S.daily(plant)}}}}, "E", "x", 0, len(info["day_member"]))
            wl = S.window_losses(plant, 0, len(info["day_member"]))
            if float(np.max(np.abs(dl - wl))) != 0.0:
                raise RuntimeError("window_losses disagrees with daily()")
    out["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"rs_{tag}.json")
    json.dump(out, open(path, "w"))
    print("SAVED", path, f"wall {out['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
