"""Second revision (ELL-2026-10-0563.R1): realised-state chained deployment under controlled errors.

Generalises rev1_chained_split_pb.py (per-building split-calibrated fallback, pb_split) and rev1_chained.py (district
CRC, district) so that the sources of error that reviewer 2 lists can be varied one at a time:

  --scale s          anchor fed by the June-fitted ridge estimate times s in July-August (s = 1 is the estimate of the
                     Letter; 0.85 / 1.15 reproduce est085 / est115); --anchor ideal uses the reference load (no scale)
  --fc_sd, --fc_rho  forecast error on top of the scaled estimate: the hourly load of building b is multiplied by
                     exp(e_bt - sd^2 / 2), e_bt a stationary AR(1) with marginal sd fc_sd and coefficient fc_rho, drawn
                     once per (seed, building) for the whole episode (exogenous, so the plant and every twin copy see
                     the same forecast, as a real controller and its twin would)
  --half1, --half2   pb_split: m_hat on the first half1 days, CRC (n = half2) on the last half2 days of a W = half1 +
                     half2 day window (rev1: 7 + 7)
  --ms               anchor gain multipliers searched by m_hat (rev1 MS by default)
  --twin exact|arx   calibration twin: exact copy of the plant, or the copy with the June-identified ARX temperature
                     model (rev1_tools.ArxTwin)
  --arx_qscale q     ARX twin with the coefficients of delivered cooling (Q, Q_prev) multiplied by q: a twin that
                     mis-states the building's response to cooling (q = 1: the identified twin)
  --temp_sd, --soc_sd state-estimation error of the twin's initial state at every calibration snapshot (ARX twin only,
                     as rev1_chained.py arxnoise); one draw per snapshot shared by every member

district mode: CRC (envelope, n = B x W) on lam0..lam10, abstention deploys lam10 (= anchor at m = 1), as
rev1_chained.run_alpha. pb_split mode: as rev1_chained_split_pb.run_alpha with general halves, twin and load source.

The plant is always the CityLearn simulation. With the exact twin and the default settings, the outputs must reproduce
the rev1 files (checked with --check_against). Mechanics check (exact twin only): the twin losses of the second boundary
must equal a fresh rollout from reset, as in rev1. With the ARX twin the script records, per boundary, the twin's
losses of the member that was then deployed next to the plant's realised losses of that member in the deployment week
re-simulated on the twin from a copy of the plant state at the start of the deployment week (with the same kind of
state error), next to the plant's realised losses of that member over the same week (twin error in loss units, same
days, same controller), and the twin's 24-h open-loop temperature RMSE on the plant's realised trajectory.

Run: python experiments/rev2_chained_pb.py --setting T --seed 0 --mode pb_split --anchor est --scale 0.85 --alpha 0.2 \
       --model_dir ~/hcsg/rev1/models --prep_dir ~/hcsg/rev1/prep --cf_dir ~/hcsg/rev1/counterfactual \
       --output_dir ~/hcsg/rev2/chained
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
from rev1_chained_split import MS as MS_R1, N_BLEND, step_hours
from rev1_prep import open_loop_rmse

LAMBDAS = np.linspace(0.0, 1.0, N_BLEND).tolist()
EPS = 1e-12


def mname(m):
    return f"m{m:g}"


# --------------------------------------------------------------------------------------------------------------------
# load source
# --------------------------------------------------------------------------------------------------------------------
def forecast_noise(names, n, sd, rho, seed):
    """name -> (n,) multiplicative factors exp(e - sd^2/2), e stationary AR(1) with marginal sd `sd`."""
    if sd == 0.0:
        return None
    if not 0.0 <= rho < 1.0:
        raise ValueError(rho)
    rng = np.random.default_rng(seed)
    out = {}
    for nm in names:
        e = np.empty(n)
        e[0] = rng.normal(0.0, sd)
        innov = sd * np.sqrt(1.0 - rho ** 2)
        for t in range(1, n):
            e[t] = rho * e[t - 1] + rng.normal(0.0, innov)
        out[nm] = np.exp(e - sd ** 2 / 2)
    return out


class LoadSource:
    """demand(env) -> demand(e, bi) for the anchor, or None for the ideal load."""

    def __init__(self, kind, est, scale, noise):
        self.kind, self.est, self.scale, self.noise = kind, est, scale, noise

    def __call__(self, env):
        if self.kind == "ideal":
            return None
        pred = self.est.predict_env(env)
        names = [b.name for b in env.buildings]
        table = np.stack([pred[n] for n in names]) * float(self.scale)
        if self.noise is not None:
            f = np.stack([self.noise[n][:table.shape[1]] for n in names])
            if f.shape != table.shape:
                raise ValueError(f"noise {f.shape} vs prediction {table.shape}")
            table = table * f

        def demand(e, bi):
            t = int(e.time_step)
            return float(table[bi, min(t, table.shape[1] - 1)])
        return demand


# --------------------------------------------------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------------------------------------------------
def pb_policy(S, agent, env, spec, gain, load):
    """spec: building name -> ('lam', lambda) or ('m', m); arithmetic of rev1_chained_split_pb.pb_policy."""
    kinds = [spec[b.name] for b in env.buildings]
    mults = sorted({1.0} | {v for k, v in kinds if k == "m"})
    anchors = {m: S.anchor(env, gain * m, load(env)) for m in mults}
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


def uniform(bnames, kind, v):
    return {n: (kind, v) for n in bnames}


def spec_key(spec):
    return tuple(sorted(spec.items()))


# --------------------------------------------------------------------------------------------------------------------
# twin
# --------------------------------------------------------------------------------------------------------------------
class Twin:
    def __init__(self, kind, arx, qscale, temp_sd, soc_sd):
        self.kind, self.temp_sd, self.soc_sd = kind, temp_sd, soc_sd
        if kind == "exact":
            if qscale != 1.0 or temp_sd or soc_sd:
                raise ValueError("ARX twin options given with the exact twin")
            self.arx = None
        else:
            self.arx = copy.deepcopy(arx)
            for nm, w in self.arx.theta.items():
                w = np.array(w, dtype=float)
                w[[rt.ARX_NAMES.index("Q"), rt.ARX_NAMES.index("Q_prev")]] *= qscale
                self.arx.theta[nm] = w
        self.qscale = qscale

    def copy(self, snap, noise_seed):
        env0, obs0 = snap
        tw = copy.deepcopy(env0)
        obs = [list(o) for o in obs0]
        noise = None
        if self.arx is not None:
            self.arx.install(tw)
            if self.temp_sd or self.soc_sd:
                noise = rt.perturb_state(tw, np.random.default_rng(noise_seed), self.temp_sd, self.soc_sd)
                obs = tw.observations
        return tw, obs, noise


def calibrate(S, twin, snap, policies, d0, d1, noise_seed):
    """(B, d1 - d0, K) losses of each policy constructor re-simulated on the twin from the snapshot at day d0."""
    cube, noise = [], None
    for mk in policies:
        tw, obs, noise = twin.copy(snap, noise_seed)
        step_hours(tw, obs, mk(tw), 24 * (d1 - d0))
        cube.append(S.window_losses(tw, d0, d1))
    return np.stack(cube, axis=-1), noise


def choose_m(c, ms):
    """c: (n, |ms|) losses of one building (or all building-days); rev1 tie rule."""
    r = c.reshape(-1, c.shape[-1]).mean(0)
    best = float(r.min())
    cands = [m for m, x in zip(ms, r) if x <= best + EPS]
    return min(cands, key=lambda m: (abs(m - 1.0), m)), r.tolist()


# --------------------------------------------------------------------------------------------------------------------
def run_alpha(S, args, alpha, agent, gain, load, twin, seed_rng):
    plant = S.eval_env(args.seed)
    obs, _ = plant.reset()
    h0 = S.lead_in(plant)
    nd = (plant.time_steps - h0) // 24
    H = ar.HORIZON
    bnames = sorted(b.name for b in plant.buildings)          # order of window_losses; specs are keyed by name
    W = args.half1 + args.half2 if args.mode == "pb_split" else args.W
    starts = list(range(W, nd - H + 1, H))
    anchor_spec = uniform(bnames, "lam", 1.0)
    sched = [anchor_spec] * nd
    fns = {}

    def fn(spec):
        key = spec_key(spec)
        if key not in fns:
            fns[key] = pb_policy(S, agent, plant, spec, gain, load)
        return fns[key]

    def ctor(spec):
        return lambda e, sp=spec: pb_policy(S, agent, e, sp, gain, load)
    blend_specs = [uniform(bnames, "lam", lam) for lam in LAMBDAS]
    obs = step_hours(plant, obs, fn(anchor_spec), h0)
    if args.mode == "pb_split":
        snap_days = {s - W for s in starts} | {s - args.half2 for s in starts}
    else:
        snap_days = {s - W for s in starts}
    if twin.kind == "arx":
        snap_days |= set(starts)                             # twin replay of each deployment week
    snaps, weeks, checks = {}, [], {}
    t_cal = 0.0
    for d in range(nd):
        if d in snap_days:
            snaps[d] = (copy.deepcopy(rt.detach_dynamics(plant)), [list(o) for o in obs])
        if d in starts:
            t0 = time.time()
            nseed = int(seed_rng.integers(1 << 32))
            wk = {"start": d}
            if args.mode == "district":
                cube, noise = calibrate(S, twin, snaps[d - W], [ctor(s) for s in blend_specs], d - W, d, nseed)
                env_l = ar.envelope(cube).reshape(-1, N_BLEND)
                k = ar.crc(env_l, alpha)
                kk = N_BLEND - 1 if k is None else k
                spec = blend_specs[kk]
                wk.update({"selected": k, "certified": k is not None, "noise": noise,
                           "cal_mean_raw": cube.reshape(-1, N_BLEND).mean(0).tolist(),
                           "cal_mean_env": env_l.mean(0).tolist(),
                           "twin_loss_deployed": {n: float(cube[i, :, kk].mean()) for i, n in enumerate(bnames)}})
                if len(weeks) == min(1, len(starts) - 1):
                    checks["district"] = (d - W, blend_specs[5], cube[:, :, 5])
            else:
                c1, noise1 = calibrate(S, twin, snaps[d - W], [ctor(uniform(bnames, "m", m)) for m in args.ms],
                                       d - W, d - args.half2, nseed)
                m_hat, r1 = {}, {}
                for i, n in enumerate(bnames):
                    m_hat[n], r1[n] = choose_m(c1[i], args.ms)
                pb_anchor = {n: ("m", m_hat[n]) for n in bnames}
                cube, noise2 = calibrate(S, twin, snaps[d - args.half2], [ctor(s) for s in blend_specs] +
                                         [ctor(pb_anchor)], d - args.half2, d, nseed + 1)
                if len(weeks) == min(1, len(starts) - 1):
                    if 1.3 not in args.ms:
                        raise ValueError("the mechanics check needs m = 1.3 in the gain grid")
                    checks["first"] = (d - W, uniform(bnames, "m", 1.3), c1[:, :, list(args.ms).index(1.3)])
                    checks["second"] = (d - args.half2, blend_specs[5], cube[:, :, 5])
                    checks["pb_anchor"] = (d - args.half2, pb_anchor, cube[:, :, -1])
                K = N_BLEND + 1
                spec, sel, cert, envm, twin_dep = {}, {}, {}, {}, {}
                for i, n in enumerate(bnames):
                    env_l = ar.envelope(cube[i])
                    k = ar.crc(env_l, alpha)
                    sel[n], cert[n] = k, k is not None
                    envm[n] = env_l.mean(0).tolist()
                    kk = K - 1 if k is None or k == K - 1 else k
                    spec[n] = ("m", m_hat[n]) if kk == K - 1 else ("lam", LAMBDAS[kk])
                    twin_dep[n] = float(cube[i, :, kk].mean())          # calibration days, not deployment days
                wk.update({"m_hat": m_hat, "first_half_risk": r1, "selected": sel, "certified": cert,
                           "noise": [noise1, noise2], "cal_mean_env": envm,
                           "cal_mean_raw": {n: cube[i].mean(0).tolist() for i, n in enumerate(bnames)},
                           "twin_loss_deployed": twin_dep})
            if twin.kind == "arx":
                rep_cube, _ = calibrate(S, twin, snaps[d], [ctor(spec)], d, min(d + H, nd), nseed + 2)
                wk["twin_replay_deployed"] = {n: float(rep_cube[i, :, 0].mean()) for i, n in enumerate(bnames)}
            for old in [x for x in snaps if x <= d - W]:
                del snaps[old]
            t_cal += time.time() - t0
            wk["deployed"] = {n: (f"lam{LAMBDAS.index(v)}" if k_ == "lam" else mname(v)) for n, (k_, v) in spec.items()}
            for dd in range(d, min(d + H, nd)):
                sched[dd] = spec
            weeks.append(wk)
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
    # plant losses of the deployed member next to the twin's calibration losses of that member
    wl = S.window_losses(plant, 0, nd)
    for wk in weeks:
        s = wk["start"]
        wk["plant_loss_deployed"] = {n: float(wl[i, s:s + H].mean()) for i, n in enumerate(bnames)}
    day_member = [{n: (f"lam{LAMBDAS.index(v)}" if k == "lam" else mname(v)) for n, (k, v) in sp.items()}
                  for sp in sched]
    return plant, {"alpha": alpha, "mode": args.mode, "buildings": bnames, "week_starts": starts, "weeks": weeks,
                   "day_member": day_member, "scored_days": [starts[0], starts[-1] + H] if starts else None,
                   "calibration_seconds": t_cal}, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", required=True, choices=["district", "pb_split"])
    ap.add_argument("--anchor", required=True, choices=["ideal", "est"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fc_sd", type=float, default=0.0)
    ap.add_argument("--fc_rho", type=float, default=0.9)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--W", type=int, default=14, help="district mode")
    ap.add_argument("--half1", type=int, default=7)
    ap.add_argument("--half2", type=int, default=7)
    ap.add_argument("--ms", default=",".join(str(m) for m in MS_R1))
    ap.add_argument("--twin", default="exact", choices=["exact", "arx"])
    ap.add_argument("--arx_qscale", type=float, default=1.0)
    ap.add_argument("--temp_sd", type=float, default=0.0)
    ap.add_argument("--soc_sd", type=float, default=0.0)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--tag", required=True, help="configuration name, part of the output file name")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--cf_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--obs_fix", action="store_true",
                    help="enable the CityLearn observation correction (src/obs_fix.py); needs models trained with it")
    args = ap.parse_args()
    if args.obs_fix:
        import obs_fix
        obs_fix.enable()
    args.ms = tuple(float(m) for m in args.ms.split(","))
    if args.mode == "pb_split" and args.half2 < ar.HORIZON:
        raise ValueError("half2 < 7: the second-half snapshot would follow a deployed week (mechanics check invalid)")
    if 1.0 not in args.ms:
        raise ValueError("the gain grid must contain m = 1")
    if args.anchor == "ideal" and (args.scale != 1.0 or args.fc_sd):
        raise ValueError("scale / forecast noise need --anchor est")
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    prep = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))
    est, arx = prep["estimator"], prep["twin"]
    env0 = S.eval_env(args.seed)
    model = rc.load_model(args.model_dir, S, args.seed, "grid", env0)
    # rc.load_model refuses a model whose obs_fix record differs from the correction active in this process
    cf = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_lam.json")))
    gain = float(cf["anchor_gain"] if args.anchor == "ideal" else cf["anchor_gain_est"])
    noise = forecast_noise([b.name for b in env0.buildings], env0.time_steps, args.fc_sd, args.fc_rho,
                           seed=7000 + args.seed) if args.anchor == "est" else None
    load = LoadSource(args.anchor, est, args.scale, noise)
    twin = Twin(args.twin, arx, args.arx_qscale, args.temp_sd, args.soc_sd)
    tag = f"{args.setting}_seed{args.seed}_{args.tag}_a{args.alpha:.2f}" + ("_obsfix" if args.obs_fix else "") + \
        (f"_smoke{args.days}d" if args.days else "")
    out = {"setting": args.setting, "seed": args.seed, "config": {k: v for k, v in vars(args).items()
                                                                  if k not in ("model_dir", "prep_dir", "cf_dir",
                                                                               "output_dir")},
           "anchor_gain_used": gain, "obs_fix": bool(args.obs_fix), "H": ar.HORIZON, "git_commit": rc.git_commit(), "model": model[1]}
    if noise is not None:
        out["forecast_noise_realised_sd"] = {n: float(np.std(np.log(v))) for n, v in noise.items()}
    t0 = time.time()
    plant, info, checks = run_alpha(S, args, args.alpha, model[0], gain, load, twin,
                                    np.random.default_rng(1000 + args.seed))
    rec = S.record(plant, t0)
    rec.update(info)
    out["run"] = rec
    if args.twin == "arx":
        out["arx_open_loop_rmse"] = open_loop_rmse(twin.arx, plant, S.lead_in(plant))
    if args.twin == "exact" and checks:
        mc = {}
        for part, (d0, spec, got) in checks.items():
            env = S.eval_env(args.seed); o, _ = env.reset()
            names = sorted(b.name for b in env.buildings)
            o = step_hours(env, o, pb_policy(S, model[0], env, uniform(names, "lam", 1.0), gain, load),
                           S.lead_in(env) + 24 * d0)
            step_hours(env, o, pb_policy(S, model[0], env, spec, gain, load), 24 * got.shape[1])
            ref = S.window_losses(env, d0, d0 + got.shape[1])
            mc[part] = {"snapshot_day": d0, "days": int(got.shape[1]), "max_abs_diff": float(np.max(np.abs(ref - got)))}
        out["mechanics_check"] = mc
        print(f"[{tag}] mechanics check {mc}", flush=True)
        if any(v["max_abs_diff"] != 0.0 for v in mc.values()):
            raise RuntimeError(f"realised-state calibration differs from a fresh rollout: {mc}")
    dl = ar.losses({"runs": {"E": {"x": {"daily": S.daily(plant)}}}}, "E", "x", 0, len(info["day_member"]))
    wl = S.window_losses(plant, 0, len(info["day_member"]))
    if float(np.max(np.abs(dl - wl))) != 0.0:
        raise RuntimeError("window_losses disagrees with daily()")
    out["wall_seconds"] = time.time() - t0
    nb = len(info["buildings"]) * len(info["weeks"])
    if args.mode == "pb_split":
        nc = sum(sum(w["certified"].values()) for w in info["weeks"])
        print(f"[{tag}] {nc}/{nb} building-weeks certified, {out['wall_seconds']:.0f}s", flush=True)
    else:
        print(f"[{tag}] {sum(w['certified'] for w in info['weeks'])}/{len(info['weeks'])} weeks certified, "
              f"{out['wall_seconds']:.0f}s", flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"r2_{tag}.json")
    json.dump(out, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
