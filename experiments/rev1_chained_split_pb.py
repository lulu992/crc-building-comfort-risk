"""Realised-state chained deployment with the PER-BUILDING split-calibrated fallback (pb_split).

Mechanics as rev1_chained_split.py (exact twin, grid-only SAC blend, anchor sources ideal / est / est085 / est115, plant
stepped hour by hour, calibration re-simulated on deep copies of the plant state the deployed chain reached; days
before the first boundary run the anchor m = 1 in every building). At every weekly boundary d, per building b:

  (1) every anchor-only multiplier m in MS is re-simulated over the FIRST half [d - 14, d - 7) from the plant snapshot
      at day d - 14 (all buildings at m; buildings are independent, so building b's losses are those of b alone at m);
      m_hat_b = argmin of b's empirical risk over its 7 days; ties -> m closest to 1.0, then the smaller m
      (rev1_chained_split.choose_m on b's own losses);
  (2) the members lam0 .. lam10 (all buildings at the same lambda) and the per-building anchor member (building b at
      anchor(m_hat_b)) are re-simulated over the SECOND half [d - 7, d) from the plant snapshot at day d - 7;
  (3) CRC on the monotone envelope of b's own 7 second-half losses (n = 7) over [lam0 .. lam10, anchor(m_hat_b)]
      selects k_b; abstention deploys anchor(m_hat_b) in building b.

The plant then runs the per-building controller for [d, d + 7): building b applies the blend at lambda_k_b (with the
m = 1 anchor) or anchor(m_hat_b), with the arithmetic of Setting.blend building by building. Valid per building because
a building's comfort and cost do not depend on the other buildings' actions (rev1_perbuilding_check.py).

Mechanics check (second boundary, d = 21; every day before its snapshots ran the m = 1 anchor): the twin losses must
equal a fresh rollout from reset: first half, all buildings at m = 1.3 over [7, 14); second half, lam5 over [14, 21);
and the per-building anchor member (the m_hat_b of that boundary) over [14, 21). max_abs_diff must be 0.

Run: python experiments/rev1_chained_split_pb.py --setting T --seed 0 --anchor ideal --alphas 0.2 \
       --model_dir ~/hcsg/rev1/models --prep_dir ~/hcsg/rev1/prep --cf_dir ~/hcsg/rev1/counterfactual \
       --output_dir /scratch/$USER/rev1_chained_split_pb/out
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
from rev1_chained_split import SCALES, MS, N_BLEND, HALF, build_members, step_hours, calibrate, choose_m, mname

LAMBDAS = np.linspace(0.0, 1.0, N_BLEND).tolist()


def pb_policy(S, agent, env, spec, gain, src, est):
    """spec: building name -> ('lam', lambda) or ('m', m). Building b applies (1 - lambda) a_SAC + lambda a_anchor(m=1)
    (the anchor action itself when lambda >= 1, as Setting.blend) or the anchor at gain m * gain."""
    def dem():
        return None if src == "ideal" else rt.estimated_demand_source(est, env, SCALES[src])
    kinds = [spec[b.name] for b in env.buildings]
    mults = sorted({1.0} | {v for k, v in kinds if k == "m"})
    anchors = {m: S.anchor(env, gain * m, dem()) for m in mults}
    need_sac = any(k == "lam" and v < 1.0 for k, v in kinds)

    def f(obs):
        a = {m: anchors[m](obs) for m in mults}
        if need_sac:
            if isinstance(agent, rt.DemandInformedSAC):
                agent.feature_env = env
            a_s = agent.predict(obs, deterministic=True)
        out = []
        for i, (k, v) in enumerate(kinds):
            if k == "m":
                out.append(a[v][i])
            elif v >= 1.0:
                out.append(a[1.0][i])
            else:
                out.append(((1.0 - v) * np.asarray(a_s[i]) + v * np.asarray(a[1.0][i])).tolist())
        return out
    return f


def spec_key(spec):
    return tuple(sorted(spec.items()))


def run_alpha(S, alpha, ctors, agent, gain, src, est, W, seed):
    plant = S.eval_env(seed)
    obs, _ = plant.reset()
    h0 = S.lead_in(plant)
    nd = (plant.time_steps - h0) // 24
    H = ar.HORIZON
    bnames = sorted(b.name for b in plant.buildings)            # order of window_losses / analyze_rolling.arr
    starts = list(range(W, nd - H + 1, H))
    blend = [f"lam{k}" for k in range(N_BLEND)]
    anchor_spec = {n: ("lam", 1.0) for n in bnames}
    sched = [anchor_spec] * nd
    fns = {}

    def fn(spec):
        key = spec_key(spec)
        if key not in fns:
            fns[key] = pb_policy(S, agent, plant, spec, gain, src, est)
        return fns[key]
    obs = step_hours(plant, obs, fn(anchor_spec), h0)
    snap_days = {s - W for s in starts} | {s - HALF for s in starts}
    snaps, weeks, checks = {}, [], {}
    t_cal = 0.0
    for d in range(nd):
        if d in snap_days:
            snaps[d] = (copy.deepcopy(rt.detach_dynamics(plant)), [list(o) for o in obs])
        if d in starts:
            t0 = time.time()
            c1 = calibrate(S, snaps[d - W], ctors, [mname(m) for m in MS], d - W, d - HALF)    # (B, 7, |MS|)
            m_hat, r1 = {}, {}
            for i, n in enumerate(bnames):
                m_hat[n], r1[n] = choose_m(c1[i])
            pb_anchor = {n: ("m", m_hat[n]) for n in bnames}
            cal_ctors = dict(ctors)
            cal_ctors["pb_anchor"] = lambda e, sp=pb_anchor: pb_policy(S, agent, e, sp, gain, src, est)
            names = blend + ["pb_anchor"]
            cube = calibrate(S, snaps[d - HALF], cal_ctors, names, d - HALF, d)                # (B, 7, 12)
            if len(weeks) == min(1, len(starts) - 1):
                checks["first"] = (d - W, {n: ("m", 1.3) for n in bnames}, c1[:, :, MS.index(1.3)])
                checks["second"] = (d - HALF, {n: ("lam", LAMBDAS[5]) for n in bnames}, cube[:, :, 5])
                checks["pb_anchor"] = (d - HALF, pb_anchor, cube[:, :, -1])
            for old in [x for x in snaps if x <= d - W]:
                del snaps[old]
            t_cal += time.time() - t0
            K = len(names)
            spec, sel, cert, envm = {}, {}, {}, {}
            for i, n in enumerate(bnames):
                env_l = ar.envelope(cube[i])                     # (7, K)
                k = ar.crc(env_l, alpha)
                sel[n], cert[n] = k, k is not None
                envm[n] = env_l.mean(0).tolist()
                if k is None or k == K - 1:
                    spec[n] = ("m", m_hat[n])
                else:
                    spec[n] = ("lam", LAMBDAS[k])
            for dd in range(d, min(d + H, nd)):
                sched[dd] = spec
            weeks.append({"start": d, "m_hat": m_hat, "first_half_risk": r1, "selected": sel, "certified": cert,
                          "deployed": {n: (f"lam{LAMBDAS.index(v)}" if k == "lam" else mname(v))
                                       for n, (k, v) in spec.items()},
                          "n_cal_per_building": int(cube.shape[1]), "cal_mean_env": envm,
                          "cal_mean_raw": {n: cube[i].mean(0).tolist() for i, n in enumerate(bnames)}})
        if d == nd - 1:
            break
        obs = step_hours(plant, obs, fn(sched[d]), 24)
    for _ in range(24):
        obs, _, term, trunc, _ = plant.step(fn(sched[nd - 1])(obs))
        if term or trunc:
            break
    if not (term or trunc):
        raise RuntimeError("plant episode did not end on the last recorded day")
    if starts and starts[-1] + H > nd - 1:
        raise RuntimeError("a scored deployment day falls on the truncated last day")
    day_member = [{n: (f"lam{LAMBDAS.index(v)}" if k == "lam" else mname(v)) for n, (k, v) in sp.items()}
                  for sp in sched]
    return plant, {"alpha": alpha, "mode": "pb_split", "buildings": bnames, "week_starts": starts, "weeks": weeks,
                   "day_member": day_member, "scored_days": [starts[0], starts[-1] + H] if starts else None,
                   "calibration_seconds": t_cal}, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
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
        raise ValueError("pb_split assumes W = 14 = 2 x 7")
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    est = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))["estimator"]
    env0 = S.eval_env(args.seed)
    model = rc.load_model(args.model_dir, S, args.seed, "grid", env0)
    cf = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_lam.json")))
    gain = float(cf["anchor_gain"] if args.anchor == "ideal" else cf["anchor_gain_est"])
    ctors = build_members(S, model[0], est, args.anchor, gain)
    tag = f"{args.setting}_seed{args.seed}_pb_split_{args.anchor}"
    if len(args.alphas.split(",")) == 1:
        tag += f"_a{float(args.alphas):.2f}"
    if args.days:
        tag += f"_smoke{args.days}d"
    out = {"setting": args.setting, "seed": args.seed, "family": "sac", "twin": "exact", "mode": "pb_split",
           "anchor": args.anchor, "anchor_scale": SCALES[args.anchor], "anchor_gain_used": gain, "ms": list(MS),
           "W": args.W, "half": HALF, "H": ar.HORIZON, "days": args.days, "git_commit": rc.git_commit(),
           "model": model[1], "runs": {}}
    t_all = time.time()
    for alpha in [float(a) for a in args.alphas.split(",")]:
        t0 = time.time()
        plant, info, checks = run_alpha(S, alpha, ctors, model[0], gain, args.anchor, est, args.W, args.seed)
        rec = S.record(plant, t0)
        rec.update(info)
        out["runs"][str(alpha)] = rec
        nb = len(info["buildings"]) * len(info["weeks"])
        nc = sum(sum(w["certified"].values()) for w in info["weeks"])
        print(f"[{tag}] alpha {alpha}: {nc}/{nb} building-weeks certified, {time.time() - t0:.0f}s", flush=True)
        if "mechanics_check" not in out and checks:
            mc = {}
            for part, (d0, spec, got) in checks.items():
                env = S.eval_env(args.seed); o, _ = env.reset()
                anchor_spec = {b.name: ("lam", 1.0) for b in env.buildings}
                o = step_hours(env, o, pb_policy(S, model[0], env, anchor_spec, gain, args.anchor, est),
                               S.lead_in(env) + 24 * d0)
                step_hours(env, o, pb_policy(S, model[0], env, spec, gain, args.anchor, est), 24 * got.shape[1])
                ref = S.window_losses(env, d0, d0 + got.shape[1])
                mc[part] = {"snapshot_day": d0, "days": int(got.shape[1]),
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
    path = os.path.join(args.output_dir, f"cspb_{tag}.json")
    json.dump(out, open(path, "w"))
    print("SAVED", path, f"wall {out['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
