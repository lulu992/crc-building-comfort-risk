"""Main experiment driver: train/deploy one (algo, seed, schema) config and save raw
metrics to results/. This is the single source of truth for all paper claims.

Algorithms:
  rbc            - CityLearn rule-based controller (sanity floor)
  demand_follow  - physics comfort anchor (cooling = g*demand/(nominal*COP)); low discomfort
  sac            - CityLearn SAC, deployed deterministically (savings-oriented, comfort-unsafe)
  ours           - SAC performance policy + conformal risk control: deploy the interpolation
                   a(lam) = (1-lam)*a_sac + lam*a_demand_follow with lam chosen by CRC so the
                   per-household comfort-violation rate is guaranteed <= alpha.

Conformal calibration (ours): for each lam on a grid, roll out a full year and record the
per-(building, month) violation rate. Each (building, month) is one exchangeable calibration
unit. Split units into calibration/test; CRC picks the smallest lam whose calibration risk
bound is <= alpha; we then report the realized test-unit risk (validity) and the deployment KPIs.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from citylearn_env import build_env, rollout, extract_kpis, block_violation_rates  # noqa: E402
from comfort_fallback import demand_follow_policy  # noqa: E402
from conformal import crc_threshold, crc_threshold_per_building  # noqa: E402
from citylearn.agents.rbc import RBC  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402


# Grid-operator reward: optimize grid/energy cost, IGNORE occupant comfort. This creates the
# real comfort-vs-savings tension the conformal layer resolves. (phase_1 schema defaults to
# ComfortReward, under which SAC is already comfort-safe and CRC has nothing to do.)
GRID_REWARD = "citylearn.reward_function.SolarPenaltyReward"
# Lagrangian-style soft-constrained safe RL: grid + comfort mixed reward (empirical balance).
LAGRANGIAN_REWARD = "citylearn.reward_function.SolarPenaltyAndComfortReward"


def train_sac(schema, seed, episodes, reward=GRID_REWARD, stress=False):
    env = build_env(schema, seed=seed, reward_function=reward, stress=stress)
    agent = SAC(env)
    t0 = time.time()
    agent.learn(episodes=episodes)
    return agent, time.time() - t0


def sac_predict_fn(agent):
    return lambda obs: agent.predict(obs, deterministic=True)


def interp_fn(agent, env_for_fallback, lam):
    """lam is a scalar (marginal) or per-building array (conditional)."""
    fb = demand_follow_policy(env_for_fallback, gain=0.9)
    lam_arr = np.atleast_1d(np.asarray(lam, dtype=float))

    def f(obs):
        a_s = agent.predict(obs, deterministic=True)
        a_r = fb(obs)
        out = []
        for bi, (s, r) in enumerate(zip(a_s, a_r)):
            l = float(lam_arr[bi]) if lam_arr.size > 1 else float(lam_arr[0])
            out.append(((1.0 - l) * np.asarray(s) + l * np.asarray(r)).tolist())
        return out
    return f


def shield_fn(agent, env):
    """Empirical shielding baseline: deploy the grid-selfish SAC action, but override each
    building's cooling action with the demand-follow value whenever it is on the hot side of
    its comfort band (T > setpoint). Enforces comfort reactively but with NO distribution-free
    guarantee (STEMS-style)."""
    fb = demand_follow_policy(env, gain=0.9)

    def f(obs):
        a_sac = agent.predict(obs, deterministic=True)
        a_safe = fb(obs)
        out = []
        for bi, b in enumerate(env.buildings):
            arr = np.asarray(b.indoor_dry_bulb_temperature, dtype=float)
            sp_arr = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, dtype=float)
            t = min(int(getattr(env, "time_step", len(arr) - 1)), len(arr) - 1)
            a = list(np.asarray(a_sac[bi], dtype=float))
            if float(arr[t]) > float(sp_arr[t]):
                a[2] = float(a_safe[bi][2])
            out.append(a)
        return out
    return f


def calibrate_crc(agent, schema, alpha, n_lambda, rng, conditional=False, stress=False):
    """Roll out each lambda; aggregate to (building, time-block) violation rates; split units
    into calibration/test; run CRC.
      conditional=False: MARGINAL CRC over pooled (building,block) units -> one lambda.
      conditional=True:  PER-BUILDING CRC over each building's blocks -> lambda per building,
                         guaranteeing every household's rate <= alpha (not just the average)."""
    lambdas = np.linspace(0.0, 1.0, n_lambda)
    mats = []  # per lambda: (n_buildings, n_blocks)
    for lam in lambdas:
        env = build_env(schema, stress=stress)
        rollout(env, interp_fn(agent, env, lam))
        mats.append(block_violation_rates(env, n_blocks=12))
    arr = np.stack(mats, axis=0)            # (n_lambda, B, n_blocks)
    n_lam, B, n_blocks = arr.shape

    if conditional:
        by_block = arr.transpose(2, 1, 0)   # (n_blocks, B, n_lambda); each block is one unit
        idx = rng.permutation(n_blocks); n_cal = max(2, n_blocks // 2)
        cal, test = idx[:n_cal], idx[n_cal:]
        lam_hat = crc_threshold_per_building(lambdas, by_block[cal], alpha, B=1.0)  # (B,)
        k_hat = [int(np.argmin(np.abs(lambdas - lh))) for lh in lam_hat]
        per_b = [float(by_block[test, b, k_hat[b]].mean()) for b in range(B)]
        return {
            "conditional": True, "lambda_hat": lam_hat.tolist(),
            "alpha": alpha, "n_lambda": int(n_lambda),
            "per_building_test_risk": per_b,
            "realized_test_risk": float(np.mean(per_b)),
            "max_building_test_risk": float(max(per_b)),
            "validity_ok": bool(max(per_b) <= alpha + 1e-9),
            "lambda_grid": lambdas.tolist(),
        }

    # marginal: pooled (building, block) units
    losses = arr.reshape(n_lam, B * n_blocks).T   # (B*n_blocks, n_lambda)
    n_units = losses.shape[0]
    idx = rng.permutation(n_units); n_cal = n_units // 2
    cal, test = idx[:n_cal], idx[n_cal:]
    lam_hat, k_hat = crc_threshold(lambdas, losses[cal], alpha, B=1.0)
    realized_test_risk = float(losses[test, k_hat].mean())
    return {
        "conditional": False, "lambda_hat": float(lam_hat), "k_hat": int(k_hat),
        "alpha": alpha, "n_lambda": int(n_lambda),
        "cal_risk_at_lamhat": float(losses[cal, k_hat].mean()),
        "realized_test_risk": realized_test_risk,
        "validity_ok": bool(realized_test_risk <= alpha + 1e-9),
        "lambda_grid": lambdas.tolist(),
        "pooled_risk_by_lambda": losses.mean(axis=0).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True,
                    choices=["rbc", "demand_follow", "sac", "ours", "lagrangian", "shielding"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--schema", default="citylearn_challenge_2023_phase_1")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--train_episodes", type=int, default=30)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--conditional", action="store_true",
                    help="per-building conditional CRC (guarantee each household <= alpha)")
    ap.add_argument("--stress", action="store_true",
                    help="resource-constrained scenario (no PV, tiny battery) -> real comfort/savings conflict")
    ap.add_argument("--output_dir", default="results")
    args = ap.parse_args()

    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rec = {"algo": args.algo, "seed": args.seed, "schema": args.schema,
           "alpha": args.alpha, "train_episodes": args.train_episodes}
    t_start = time.time()

    if args.algo == "rbc":
        env = build_env(args.schema, seed=args.seed, stress=args.stress)
        rollout(env, RBC(env).predict)

    elif args.algo == "demand_follow":
        env = build_env(args.schema, seed=args.seed, stress=args.stress)
        rollout(env, demand_follow_policy(env, gain=0.9))

    elif args.algo == "sac":
        agent, train_s = train_sac(args.schema, args.seed, args.train_episodes, stress=args.stress)
        rec["train_seconds"] = train_s
        env = build_env(args.schema, seed=args.seed, stress=args.stress)
        rollout(env, sac_predict_fn(agent))

    elif args.algo == "ours":
        agent, train_s = train_sac(args.schema, args.seed, args.train_episodes, stress=args.stress)
        rec["train_seconds"] = train_s
        rec["crc"] = calibrate_crc(agent, args.schema, args.alpha, args.n_lambda, rng,
                                   conditional=args.conditional, stress=args.stress)
        env = build_env(args.schema, seed=args.seed, stress=args.stress)
        rollout(env, interp_fn(agent, env, rec["crc"]["lambda_hat"]))

    elif args.algo == "lagrangian":
        agent, train_s = train_sac(args.schema, args.seed, args.train_episodes,
                                   reward=LAGRANGIAN_REWARD, stress=args.stress)
        rec["train_seconds"] = train_s
        env = build_env(args.schema, seed=args.seed, stress=args.stress)
        rollout(env, sac_predict_fn(agent))

    elif args.algo == "shielding":
        agent, train_s = train_sac(args.schema, args.seed, args.train_episodes, reward=GRID_REWARD,
                                   stress=args.stress)
        rec["train_seconds"] = train_s
        env = build_env(args.schema, seed=args.seed, stress=args.stress)
        rollout(env, shield_fn(agent, env))

    rec["kpis"] = extract_kpis(env)
    rec["block_violation_mean"] = float(block_violation_rates(env).mean())
    rec["wall_seconds"] = time.time() - t_start

    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_cond" if (args.conditional and args.algo == "ours") else ""
    fname = f"{args.algo}{suffix}_{args.schema}_seed{args.seed}_a{args.alpha}.json"
    path = os.path.join(args.output_dir, fname)
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)
    print("SAVED", path, flush=True)
    print(json.dumps({k: rec[k] for k in ("algo", "seed", "kpis", "block_violation_mean")},
                     default=str), flush=True)
    print("TRAINEVAL_OK", flush=True)


if __name__ == "__main__":
    main()
