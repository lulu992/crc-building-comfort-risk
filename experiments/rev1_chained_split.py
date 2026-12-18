"""Realised-state chained deployment with the split-calibrated fallback (split_fb), and the matched 14-day baseline.

Same mechanics as rev1_chained.py (exact twin, family = blend of the grid-only SAC with the anchor): the plant is
stepped hour by hour; at every weekly boundary d (d = W, W + H, ...) the calibration rollouts are re-simulated on deep
copies of the plant state that the deployed chain actually reached, and the selected member runs the deployment week
[d, d + H) on the plant. Days before the first boundary run the anchor (m = 1). Anchor sources: ideal load, or the
June-fitted estimate scaled by 1 / 0.85 / 1.15 (est / est085 / est115, as rev1_counterfactual.EST_SCALES); the anchor
gain is the June-chosen gain stored in the counterfactual records (identical to rc.choose_gain).

  baseline  members lam0 .. lam10 re-simulated over [d - 14, d) from the plant snapshot at day d - 14; CRC on the
            monotone envelope (ar.crc); abstention deploys lam10 (the anchor). This is rev1_chained.run_alpha.
  split_fb  (1) every anchor-only gain multiplier m in MS is re-simulated over the FIRST half [d - 14, d - 7) from the
                plant snapshot at day d - 14; m_hat = argmin of the empirical risk (mean building-day loss, all
                buildings); ties -> m closest to 1.0, then the smaller m;
            (2) the family [lam0 .. lam10, anchor-only m_hat] is re-simulated over the SECOND half [d - 7, d) from the
                plant snapshot at day d - 7 (not continued from the first-half twin rollouts), CRC on the envelope;
                abstention deploys m_hat.
            Starting the second half from the plant's own day-(d - 7) state means that no second-half loss depends on
            the twin trajectories used to choose m_hat, nor on which m_hat was chosen (except through which member is
            appended): the second-half losses of every candidate member are fixed before m_hat is chosen.

Mechanics check (second boundary, d = 21: every day before its snapshots ran the anchor): the twin losses must equal a
fresh rollout from reset (anchor up to the snapshot day, then the member): baseline lam5 over [7, 21); split_fb the
first-half member m = 1.3 over [7, 14) and the second-half member lam5 over [14, 21). max_abs_diff must be 0.

Run: python experiments/rev1_chained_split.py --setting T --seed 0 --mode split_fb --anchor est085 --alphas 0.2 \
       --model_dir ~/hcsg/rev1/models --prep_dir ~/hcsg/rev1/prep --cf_dir ~/hcsg/rev1/counterfactual \
       --output_dir ~/hcsg/rev1/chained_split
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

SCALES = {"ideal": None, "est": 1.0, "est085": 0.85, "est115": 1.15}
MS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
N_BLEND = 11
HALF = 7
EPS = 1e-12


def mname(m):
    return f"m{m:.1f}"


def build_members(S, agent, est, src, gain):
    """name -> constructor(env) -> policy: blends lam0..lam10 and anchor-only gains m * gain."""
    def dem(e):
        return None if src == "ideal" else rt.estimated_demand_source(est, e, SCALES[src])
    lambdas = np.linspace(0.0, 1.0, N_BLEND).tolist()
    ctors = {f"lam{k}": (lambda e, lam=lam: S.blend(agent, e, lam, gain, dem(e))) for k, lam in enumerate(lambdas)}
    for m in MS:
        ctors[mname(m)] = (lambda e, m=m: S.anchor(e, gain * m, dem(e)))
    return ctors


def step_hours(env, obs, policy, n):
    for _ in range(n):
        obs, _, term, trunc, _ = env.step(policy(obs))
        if term or trunc:
            raise RuntimeError("episode ended inside a calibration or deployment block")
    return obs


def calibrate(S, snap, ctors, names, d0, d1):
    """(B, d1 - d0, K) losses of the named members re-simulated on the exact twin from the snapshot at day d0."""
    env0, obs0 = snap
    cube = []
    for name in names:
        tw = copy.deepcopy(env0)
        obs = [list(o) for o in obs0]
        step_hours(tw, obs, ctors[name](tw), 24 * (d1 - d0))
        cube.append(S.window_losses(tw, d0, d1))
    return np.stack(cube, axis=-1)


def choose_m(c1):
    r = c1.reshape(-1, c1.shape[-1]).mean(0)
    best = float(r.min())
    cands = [m for m, x in zip(MS, r) if x <= best + EPS]
    return min(cands, key=lambda m: (abs(m - 1.0), m)), r.tolist()


def run_alpha(S, mode, alpha, ctors, W):
    plant = S.eval_env(S_seed[0])
    obs, _ = plant.reset()
    h0 = S.lead_in(plant)
    nd = (plant.time_steps - h0) // 24
    H = ar.HORIZON
    starts = list(range(W, nd - H + 1, H))
    blend = [f"lam{k}" for k in range(N_BLEND)]
    sched = ["lam10"] * nd
    fns = {}

    def fn(name):
        if name not in fns:
            fns[name] = ctors[name](plant)
        return fns[name]
    obs = step_hours(plant, obs, fn("lam10"), h0)              # lead-in hours (setting T) run the anchor
    snap_days = {s - W for s in starts} | ({s - HALF for s in starts} if mode == "split_fb" else set())
    snaps, weeks, checks = {}, [], {}
    t_cal = 0.0
    for d in range(nd):
        if d in snap_days:
            snaps[d] = (copy.deepcopy(rt.detach_dynamics(plant)), [list(o) for o in obs])
        if d in starts:
            t0 = time.time()
            wk = {"start": d}
            if mode == "baseline":
                names = blend
                cube = calibrate(S, snaps[d - W], ctors, names, d - W, d)
                if len(weeks) == min(1, len(starts) - 1):
                    checks["full"] = (d - W, "lam5", cube[:, :, 5])
            else:
                c1 = calibrate(S, snaps[d - W], ctors, [mname(m) for m in MS], d - W, d - HALF)
                m_hat, r1 = choose_m(c1)
                names = blend + [mname(m_hat)]
                cube = calibrate(S, snaps[d - HALF], ctors, names, d - HALF, d)
                wk.update({"m_hat": m_hat, "first_half_risk": r1})
                if len(weeks) == min(1, len(starts) - 1):
                    checks["first"] = (d - W, mname(1.3), c1[:, :, MS.index(1.3)])
                    checks["second"] = (d - HALF, "lam5", cube[:, :, 5])
            for old in [x for x in snaps if x <= d - W]:           # snapshots no later boundary needs
                del snaps[old]
            t_cal += time.time() - t0
            K = len(names)
            env_l = ar.envelope(cube).reshape(-1, K)
            k = ar.crc(env_l, alpha)
            sel = names[-1] if k is None else names[k]
            for dd in range(d, min(d + H, nd)):
                sched[dd] = sel
            wk.update({"members": names, "selected": k, "deployed": sel, "certified": k is not None,
                       "n_cal": int(env_l.shape[0]), "cal_mean_raw": cube.reshape(-1, K).mean(0).tolist(),
                       "cal_mean_env": env_l.mean(0).tolist()})
            weeks.append(wk)
        if d == nd - 1:
            break
        obs = step_hours(plant, obs, fn(sched[d]), 24)
    for _ in range(24):                                          # last recorded day (see rev1_chained.run_alpha)
        obs, _, term, trunc, _ = plant.step(fn(sched[nd - 1])(obs))
        if term or trunc:
            break
    if not (term or trunc):
        raise RuntimeError("plant episode did not end on the last recorded day")
    if starts and starts[-1] + H > nd - 1:
        raise RuntimeError("a scored deployment day falls on the truncated last day")
    return plant, {"alpha": alpha, "mode": mode, "week_starts": starts, "weeks": weeks, "day_member": sched,
                   "scored_days": [starts[0], starts[-1] + H] if starts else None,
                   "calibration_seconds": t_cal}, checks


S_seed = [None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", required=True, choices=["baseline", "split_fb"])
    ap.add_argument("--anchor", required=True, choices=sorted(SCALES))
    ap.add_argument("--alphas", required=True)
    ap.add_argument("--W", type=int, default=14)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--cf_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    if args.W != 2 * HALF:
        raise ValueError("split_fb assumes W = 14 = 2 x 7")
    rc.seed_all(args.seed)
    S_seed[0] = args.seed
    S = rc.Setting(args.setting, days=args.days)
    est = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))["estimator"]
    env0 = S.eval_env(args.seed)
    model = rc.load_model(args.model_dir, S, args.seed, "grid", env0)
    cf = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_lam.json")))
    gain = float(cf["anchor_gain"] if args.anchor == "ideal" else cf["anchor_gain_est"])
    ctors = build_members(S, model[0], est, args.anchor, gain)
    tag = f"{args.setting}_seed{args.seed}_{args.mode}_{args.anchor}"
    if len(args.alphas.split(",")) == 1:
        tag += f"_a{float(args.alphas):.2f}"
    if args.days:
        tag += f"_smoke{args.days}d"
    out = {"setting": args.setting, "seed": args.seed, "family": "sac", "twin": "exact", "mode": args.mode,
           "anchor": args.anchor, "anchor_scale": SCALES[args.anchor], "anchor_gain_used": gain, "ms": list(MS),
           "W": args.W, "half": HALF, "H": ar.HORIZON, "days": args.days, "git_commit": rc.git_commit(),
           "model": model[1], "runs": {}}
    t_all = time.time()
    for alpha in [float(a) for a in args.alphas.split(",")]:
        t0 = time.time()
        plant, info, checks = run_alpha(S, args.mode, alpha, ctors, args.W)
        rec = S.record(plant, t0)
        rec.update(info)
        out["runs"][str(alpha)] = rec
        print(f"[{tag}] alpha {alpha}: {sum(w['certified'] for w in info['weeks'])}/{len(info['weeks'])} weeks "
              f"certified, deployed {[w['deployed'] for w in info['weeks']]}, {time.time() - t0:.0f}s", flush=True)
        if "mechanics_check" not in out and checks:
            mc = {}
            for part, (d0, name, got) in checks.items():
                env = S.eval_env(args.seed); o, _ = env.reset()
                o = step_hours(env, o, ctors["lam10"](env), S.lead_in(env) + 24 * d0)
                step_hours(env, o, ctors[name](env), 24 * got.shape[1])
                ref = S.window_losses(env, d0, d0 + got.shape[1])
                mc[part] = {"member": name, "snapshot_day": d0, "days": int(got.shape[1]),
                            "max_abs_diff": float(np.max(np.abs(ref - got)))}
            out["mechanics_check"] = mc
            print(f"[{tag}] mechanics check {mc}", flush=True)
            if any(v["max_abs_diff"] != 0.0 for v in mc.values()):
                raise RuntimeError(f"realised-state calibration differs from a fresh rollout: {mc}")
            dl = ar.losses({"runs": {"E": {"x": {"daily": S.daily(plant)}}}}, "E", "x", 0, len(info["day_member"]))
            wl = S.window_losses(plant, 0, len(info["day_member"]))
            if float(np.max(np.abs(dl - wl))) != 0.0:
                raise RuntimeError("window_losses disagrees with daily()")
    out["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"cs_{tag}.json")
    json.dump(out, open(path, "w"))
    print("SAVED", path, f"wall {out['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
