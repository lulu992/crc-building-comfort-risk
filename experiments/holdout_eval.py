"""Calibrate-then-deploy evaluation (the protocol behind the ERE revision).

The earlier driver (train_eval.py) calibrated CRC on random halves of the time blocks of one
episode and then reported KPIs from a rollout of that same episode, so the reported comfort
numbers were partly in-sample. Here the controller is trained AND calibrated on period A only,
then deployed unchanged on a later period B that was never seen. Nothing on B is used to pick
any parameter.

Settings (CityLearn 2023, v2.5.0 datasets):
  S1  A = phase_1 (720 h, buildings 1-3)
      B = phase_2_online_evaluation_1 (2208 h, same 3 buildings, a different weather record,
          stochastic power outages on)
  S2  A = phase_3_1 hours [0, 1104)     (6 buildings)
      B = phase_3_1 hours [1104, 2208)  (same 6 buildings, the second half of the season)

For every period we roll out the whole deferral grid lambda in {0, 0.1, ..., 1} (lambda=0 is the
grid-selfish SAC, lambda=1 is the demand-follow anchor) plus RBC, the Lagrangian SAC and the
shielded SAC, and store per-building daily occupied-hour violation counts and per-building cost.
All CRC / savings analysis (any alpha, marginal or per-building) is then done offline by
experiments/analyze_holdout.py, so one run per (setting, seed) covers every table.

Run: python experiments/holdout_eval.py --setting S1 --seed 0 --output_dir results_holdout
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from citylearn_env import build_env_window, rollout  # noqa: E402
from comfort_fallback import demand_follow_policy  # noqa: E402
from citylearn.agents.rbc import RBC  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from train_eval import GRID_REWARD, LAGRANGIAN_REWARD, interp_fn, sac_predict_fn, shield_fn  # noqa: E402

P1 = "citylearn_challenge_2023_phase_1"
P2 = "citylearn_challenge_2023_phase_2_online_evaluation_1"
P3 = "citylearn_challenge_2023_phase_3_1"

# (schema, start, end) with end exclusive; None = whole dataset
SETTINGS = {
    "S1": {"A": (P1, None, None), "B": (P2, None, None)},
    "S2": {"A": (P3, 0, 1104), "B": (P3, 1104, 2208)},
}


def make_env(period, seed, reward=None, obs_template=None):
    schema, start, end = period
    return build_env_window(schema, seed=seed, reward_function=reward, start=start, end=end,
                            obs_template=obs_template)


def daily_counts(env):
    """Per building, per 24-h day: occupied hours, occupied hours outside the comfort band,
    and all hours outside the band. Same violation test as CityLearn's discomfort KPI."""
    out = {}
    for b in env.buildings:
        T = np.asarray(b.indoor_dry_bulb_temperature, dtype=float)
        sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, dtype=float)
        band = np.asarray(b.comfort_band, dtype=float).reshape(-1)
        occ = np.asarray(b.occupant_count, dtype=float)
        n = min(len(T), len(sp), len(occ), env.time_steps)
        band = band[:n] if band.size >= n else np.full(n, float(band[0]))
        viol = np.abs(T[:n] - sp[:n]) > band
        occd = occ[:n] > 0
        days = n // 24
        rec = {"occ": [], "viol_occ": [], "viol_all": []}
        for d in range(days):
            s = slice(24 * d, 24 * (d + 1))
            rec["occ"].append(int(occd[s].sum()))
            rec["viol_occ"].append(int((viol[s] & occd[s]).sum()))
            rec["viol_all"].append(int(viol[s].sum()))
        out[b.name] = rec
    return out


def kpis(env):
    df = env.evaluate()
    want = ["cost_total", "carbon_emissions_total", "electricity_consumption_total",
            "ramping_average", "daily_peak_average", "discomfort_proportion"]
    dist = df[df["name"] == "District"]
    res = {"district": {}, "building": {}}
    for cf in want:
        row = dist[dist["cost_function"] == cf]
        res["district"][cf] = float(row["value"].iloc[0]) if len(row) else float("nan")
    for b in env.buildings:
        bd = df[df["name"] == b.name]
        res["building"][b.name] = {
            cf: float(bd[bd["cost_function"] == cf]["value"].iloc[0])
            for cf in ("cost_total", "carbon_emissions_total", "discomfort_proportion")
            if len(bd[bd["cost_function"] == cf])
        }
    return res


def record(env, t0):
    return {"daily": daily_counts(env), "kpis": kpis(env), "seconds": time.time() - t0}


def git_commit():
    if os.environ.get("CODE_COMMIT"):
        return os.environ["CODE_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--output_dir", default="results_holdout")
    args = ap.parse_args()

    np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        pass
    cfg = SETTINGS[args.setting]
    # B must expose exactly A's observation vector (phase_1 hides the power-outage flag that
    # phase_2 shows), otherwise an A-trained policy cannot read B's observations.
    obs_template = json.load(open(os.path.join(
        os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets"), cfg["A"][0], "schema.json")))["observations"]

    rec = {"setting": args.setting, "seed": args.seed, "periods": {k: list(v) for k, v in cfg.items()},
           "train_episodes": args.train_episodes, "anchor_gain": 0.9, "git_commit": git_commit(),
           "lambda_grid": np.linspace(0.0, 1.0, args.n_lambda).tolist(), "runs": {}}
    t_all = time.time()

    t0 = time.time()
    sac = SAC(make_env(cfg["A"], args.seed, reward=GRID_REWARD, obs_template=obs_template))
    sac.learn(episodes=args.train_episodes)
    rec["train_seconds_sac"] = time.time() - t0
    t0 = time.time()
    lag = SAC(make_env(cfg["A"], args.seed, reward=LAGRANGIAN_REWARD, obs_template=obs_template))
    lag.learn(episodes=args.train_episodes)
    rec["train_seconds_lagrangian"] = time.time() - t0

    for pname in ("A", "B"):
        runs = {}
        for k, lam in enumerate(rec["lambda_grid"]):
            t0 = time.time()
            env = make_env(cfg[pname], args.seed, obs_template=obs_template)
            rollout(env, interp_fn(sac, env, lam))
            runs[f"lam{k}"] = record(env, t0)
        t0 = time.time()
        env = make_env(cfg[pname], args.seed, obs_template=obs_template)
        rollout(env, RBC(env).predict)
        runs["rbc"] = record(env, t0)
        t0 = time.time()
        env = make_env(cfg[pname], args.seed, obs_template=obs_template)
        rollout(env, sac_predict_fn(lag))
        runs["lagrangian"] = record(env, t0)
        t0 = time.time()
        env = make_env(cfg[pname], args.seed, obs_template=obs_template)
        rollout(env, shield_fn(sac, env))
        runs["shielding"] = record(env, t0)
        rec["runs"][pname] = runs
        print(f"[{args.setting} seed{args.seed}] period {pname} done", flush=True)

    rec["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"holdout_{args.setting}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump(rec, f)
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
