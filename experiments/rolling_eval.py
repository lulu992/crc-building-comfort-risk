"""Train / calibrate / deploy evaluation with disjoint periods (v2 protocol for the ERE manuscript).

Why a v2: in holdout_eval.py the SAC policy was trained on the same period whose units then calibrated
CRC (calibration data must be independent of training), the "RBC" baseline was CityLearn's base RBC
class (which samples random actions), and every seed produced the same calibration draw. Here:

  * the learned controllers are trained on a TRAINING period that is never used for calibration;
  * every controller is then rolled out once over the remaining EVALUATION period(s), and per-building
    daily records are stored, so calibration and deployment windows (fixed split or rolling) are
    chosen offline in analyze_rolling.py without re-simulation;
  * the rule-based baseline is CityLearn's BasicRBC (hour-of-use rules);
  * the anchor is also rolled out at several gains, and the no-control reference's own comfort is stored.

Settings (CityLearn 2.5.0, 2023 datasets):
  M  6 buildings, phase_3_1. Train on hours [0, 720) (June); evaluate on [720, 2208) (July-August).
  X  3 buildings, phase_2_online_evaluation_1. Train on [0, 720) (June); evaluate on [720, 2208)
     (July-August, the calibration record) and on phase_1 (June, a different weather record, no outages).

Run: python experiments/rolling_eval.py --setting M --seed 0 --output_dir results_rolling
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from citylearn_env import build_env_window, rollout  # noqa: E402
from comfort_fallback import demand_follow_policy  # noqa: E402
from citylearn.agents.rbc import BasicRBC  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402

GRID_REWARD = "citylearn.reward_function.SolarPenaltyReward"
COMFORT_WEIGHTED_REWARD = "citylearn.reward_function.SolarPenaltyAndComfortReward"  # fixed weights (1, 1)

P1 = "citylearn_challenge_2023_phase_1"
P2 = "citylearn_challenge_2023_phase_2_online_evaluation_1"
P3 = "citylearn_challenge_2023_phase_3_1"
SETTINGS = {
    "M": {"train": (P3, 0, 720), "eval": {"E": (P3, 720, 2208)}},
    "X": {"train": (P2, 0, 720), "eval": {"E": (P2, 720, 2208), "R1": (P1, None, None)}},
}
ANCHOR_GAINS = (0.8, 0.9, 1.0, 1.1, 1.2)
CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")


def make_env(period, seed, reward=None, obs_template=None):
    schema, start, end = period
    return build_env_window(schema, seed=seed, reward_function=reward, start=start, end=end,
                            obs_template=obs_template)


def blend_fn(agent, env, lam, gain):
    """a(lam) = (1 - lam) * a_SAC + lam * a_anchor(gain); lam = 1 never queries the agent."""
    fb = demand_follow_policy(env, gain=gain)

    def f(obs):
        a_r = fb(obs)
        if lam >= 1.0:
            return a_r
        a_s = agent.predict(obs, deterministic=True)
        return [((1.0 - lam) * np.asarray(s) + lam * np.asarray(r)).tolist() for s, r in zip(a_s, a_r)]
    return f


def shield_fn(agent, env, gain=0.9):
    """Grid-only SAC whose cooling action is replaced by the anchor's whenever the room is warmer than
    its set-point (reactive shield, no guarantee)."""
    fb = demand_follow_policy(env, gain=gain)

    def f(obs):
        a_sac = agent.predict(obs, deterministic=True)
        a_safe = fb(obs)
        out = []
        for bi, b in enumerate(env.buildings):
            T = np.asarray(b.indoor_dry_bulb_temperature, dtype=float)
            sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, dtype=float)
            t = min(int(env.time_step), len(T) - 1, len(sp) - 1)
            a = list(np.asarray(a_sac[bi], dtype=float))
            if T[t] > sp[t]:
                a[2] = float(a_safe[bi][2])
            out.append(a)
        return out
    return f


def daily(env, reference=False):
    """Per building, per day: occupied hours, occupied hours outside the band, and (for controlled
    rollouts) the clipped hourly cost of the controlled and of the no-control reference building,
    i.e. exactly the two series CityLearn's cost_total KPI divides."""
    out = {}
    n_t = env.time_steps
    for b in env.buildings:
        sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, dtype=float)[:n_t]
        occ = np.asarray(b.occupant_count, dtype=float)[:n_t] > 0
        band = np.asarray(b.comfort_band, dtype=float).reshape(-1)
        band = band[:n_t] if band.size >= n_t else np.full(n_t, float(band[0]))
        if reference:
            T = np.asarray(b.indoor_dry_bulb_temperature_without_partial_load, dtype=float)[:n_t]
        else:
            T = np.asarray(b.indoor_dry_bulb_temperature, dtype=float)[:n_t]
        n = min(len(T), len(sp), len(occ))
        viol = np.abs(T[:n] - sp[:n]) > band[:n]
        rec = {"occ": [], "viol_occ": []}
        if not reference:
            c = np.clip(np.asarray(b.net_electricity_consumption_cost, dtype=float)[:n], 0, None)
            c0 = np.clip(np.asarray(b.net_electricity_consumption_cost_without_storage_and_partial_load,
                                    dtype=float)[:n], 0, None)
            rec["cost"], rec["cost_ref"] = [], []
        for d in range(n // 24):
            s = slice(24 * d, 24 * (d + 1))
            rec["occ"].append(int(occ[s].sum()))
            rec["viol_occ"].append(int((viol[s] & occ[s]).sum()))
            if not reference:
                rec["cost"].append(float(c[s].sum()))
                rec["cost_ref"].append(float(c0[s].sum()))
        out[b.name] = rec
    return out


def kpis(env):
    df = env.evaluate()
    dist = df[df["name"] == "District"]
    res = {}
    for cf in ("cost_total", "carbon_emissions_total", "daily_peak_average", "discomfort_proportion"):
        row = dist[dist["cost_function"] == cf]
        res[cf] = float(row["value"].iloc[0]) if len(row) else float("nan")
    return res


def record(env, t0):
    return {"daily": daily(env), "kpis": kpis(env), "seconds": time.time() - t0}


def git_commit():
    if os.environ.get("CODE_COMMIT"):
        return os.environ["CODE_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--output_dir", default="results_rolling")
    args = ap.parse_args()

    np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        pass
    cfg = SETTINGS[args.setting]
    obs_template = json.load(open(os.path.join(CACHE, cfg["train"][0], "schema.json")))["observations"]
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    rec = {"setting": args.setting, "seed": args.seed, "train": list(cfg["train"]),
           "eval": {k: list(v) for k, v in cfg["eval"].items()}, "train_episodes": args.train_episodes,
           "lambda_grid": lambdas, "anchor_gains": list(ANCHOR_GAINS),
           "git_commit": git_commit(), "runs": {}, "reference": {}}
    t_all = time.time()

    t0 = time.time()
    sac = SAC(make_env(cfg["train"], args.seed, reward=GRID_REWARD, obs_template=obs_template))
    sac.learn(episodes=args.train_episodes)
    rec["train_seconds_sac"] = time.time() - t0
    t0 = time.time()
    cws = SAC(make_env(cfg["train"], args.seed, reward=COMFORT_WEIGHTED_REWARD, obs_template=obs_template))
    cws.learn(episodes=args.train_episodes)
    rec["train_seconds_comfort_weighted"] = time.time() - t0

    # the anchor gain is chosen on the TRAINING period only: the gain with the lowest occupied-hour
    # violation rate there. Calibration and deployment periods play no part in this choice.
    train_viol = {}
    for g in ANCHOR_GAINS:
        env = make_env(cfg["train"], args.seed, obs_template=obs_template)
        rollout(env, blend_fn(sac, env, 1.0, g))
        dd = daily(env, reference=False)
        train_viol[str(g)] = sum(sum(v["viol_occ"]) for v in dd.values()) / sum(sum(v["occ"]) for v in dd.values())
    gain = float(min(ANCHOR_GAINS, key=lambda g: train_viol[str(g)]))
    rec["anchor_gain"] = gain
    rec["anchor_train_violation"] = train_viol

    for pname, period in cfg["eval"].items():
        runs = {}
        env = make_env(period, args.seed, obs_template=obs_template)
        for k, lam in enumerate(lambdas):
            t0 = time.time()
            env = make_env(period, args.seed, obs_template=obs_template)
            rollout(env, blend_fn(sac, env, lam, gain))
            runs[f"lam{k}"] = record(env, t0)
        rec["reference"][pname] = daily(env, reference=True)
        for g in ANCHOR_GAINS:
            if g == gain:
                continue
            t0 = time.time()
            env = make_env(period, args.seed, obs_template=obs_template)
            rollout(env, blend_fn(sac, env, 1.0, g))
            runs[f"anchor_g{g}"] = record(env, t0)
        for name, fn in (("basic_rbc", lambda e: BasicRBC(e).predict),
                         ("comfort_weighted_sac", lambda e: (lambda o: cws.predict(o, deterministic=True))),
                         ("shielded_sac", lambda e: shield_fn(sac, e, gain))):
            t0 = time.time()
            env = make_env(period, args.seed, obs_template=obs_template)
            rollout(env, fn(env))
            runs[name] = record(env, t0)
        rec["runs"][pname] = runs
        print(f"[{args.setting} seed{args.seed}] period {pname} done", flush=True)

    rec["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"rolling_{args.setting}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump(rec, f)
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
