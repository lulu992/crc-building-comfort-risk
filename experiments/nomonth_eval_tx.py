"""Setting T diagnostic (analysis-plan amendment 3, docs/PLAN_T_texas.md): are the learned controllers' high
deployed risks on T an artefact of the `month` observation?

T's default observation set includes `month`; M's does not (the only calendar feature T has and M lacks; `hour` and
`day_type` are in both). Every learned controller is trained on June only, so July-August presents a month value it
never saw in training. This script reruns the comfort-weighted SAC and the primal-dual Lagrangian SAC arms on T
exactly as rolling_eval_tx.py / lagrangian_eval_tx.py do, except that `month` is switched off in the schema of every
environment (training and both evaluation rollouts), so the agent never observes it. One arm per call.

Arms:  cw_sac      comfort-weighted SAC (SolarPenaltyAndComfortReward, weights 1:1), 25 episodes on June
       lagr_0.1    primal-dual Lagrangian SAC, threshold 0.1, dual step 10, 25 episodes on June
       lagr_0.2    as above, threshold 0.2
Each trained policy is rolled out deterministically on July-August (with the one-day lead-in of setting T) and on
its own June training month. Output: <output_dir>/nomonth_T_<arm>_seed<seed>.json, keys as the original T files.

Run: python experiments/nomonth_eval_tx.py --arm cw_sac --seed 0 --output_dir ~/hcsg/results_tx_nomonth
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import rolling_eval_tx as rtx  # noqa: E402
from citylearn_env import rollout  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from citylearn.citylearn import CityLearnEnv  # noqa: E402
from gymnasium import spaces  # noqa: E402
from rolling_eval import COMFORT_WEIGHTED_REWARD, git_commit  # noqa: E402

DROP = ("month",)
LAGR_REWARD = "lagrangian_reward.LagrangianComfortReward"


def make_env(buildings, period, seed, reward=None, reward_attributes=None):
    """rolling_eval_tx.make_env with the observations in DROP switched off in the schema; everything else
    (full-year autosizing, one fixed episode, cooling-only action space) is identical."""
    start, end = period
    path = os.path.join(rtx.CACHE, rtx.TX, "schema.json")
    d = json.load(open(path))
    d["root_directory"] = os.path.dirname(path)
    for name in DROP:
        d["observations"][name]["active"] = False
    d["central_agent"] = False
    d["simulation_start_time_step"] = 0
    d["simulation_end_time_step"] = 8759
    d["episode_time_steps"] = [[int(start), int(end) - 1]]
    d["rolling_episode_split"] = False
    d["random_episode_split"] = False
    for name, b in d["buildings"].items():
        b["include"] = name in buildings
    if reward is not None:
        d["reward_function"] = {"type": reward, "attributes": dict(reward_attributes or {})}
    env = CityLearnEnv(d, central_agent=False, random_seed=seed)
    for b in env.buildings:
        i = b.active_actions.index(rtx.HVAC)
        lo = np.asarray(b.action_space.low, dtype=np.float32).copy()
        hi = np.asarray(b.action_space.high, dtype=np.float32).copy()
        hi[i] = 0.0  # summer: no heating
        b.action_space = spaces.Box(low=lo, high=hi, dtype=np.float32)
    return env


def make_eval_env(buildings, period, seed, **kw):
    """Evaluation environment with the one-day lead-in of setting T (rtx.record drops it)."""
    return make_env(buildings, (period[0] - rtx.LEAD_IN, period[1]), seed, **kw)


def obs_facts(env):
    b = env.buildings[0]
    return {"active_observations": list(b.active_observations),
            "dropped_present": [n for n in DROP if n in b.active_observations],
            "obs_dim": int(env.observation_space[0].shape[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["cw_sac", "lagr_0.1", "lagr_0.2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--lr", type=float, default=10.0)
    ap.add_argument("--n_buildings", type=int, default=20)
    ap.add_argument("--days", type=int, default=None, help="smoke test: truncate both periods to this many days")
    ap.add_argument("--output_dir", default="results_tx_nomonth")
    args = ap.parse_args()
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    blds = rtx.load_buildings(args.n_buildings)
    train, ev = rtx.JUNE, rtx.JULAUG
    if args.days:
        train, ev = (rtx.JUNE[0], rtx.JUNE[0] + 24 * args.days), (rtx.JULAUG[0], rtx.JULAUG[0] + 24 * args.days)
    rec = {"setting": "T", "variant": "no_month", "dropped_observations": list(DROP), "arm": args.arm,
           "seed": args.seed, "buildings": blds, "train": list(train), "eval": {"E": list(ev)},
           "train_episodes": args.train_episodes, "git_commit": git_commit(), "runs": {"E": {}, "T": {}}}
    t0 = time.time()
    if args.arm == "cw_sac":
        key = "comfort_weighted_sac"
        env_tr = make_env(blds, train, args.seed, reward=COMFORT_WEIGHTED_REWARD)
    else:
        thr = float(args.arm.split("_")[1])
        key = f"lagrangian_sac_{thr}"
        env_tr = make_env(blds, train, args.seed, reward=LAGR_REWARD,
                              reward_attributes={"threshold": thr, "lr": args.lr})
        rec["lr"] = args.lr
    rec["obs_train"] = obs_facts(env_tr)
    assert not rec["obs_train"]["dropped_present"], rec["obs_train"]
    agent = SAC(env_tr)
    agent.learn(episodes=args.train_episodes)
    rec["train_seconds"] = time.time() - t0
    if args.arm != "cw_sac":
        rec["dual_history"] = {str(thr): env_tr.reward_function.history}
    print(f"[T no-month {args.arm} seed{args.seed}] trained in {rec['train_seconds']:.0f}s", flush=True)

    t0 = time.time()
    env = make_eval_env(blds, ev, args.seed)
    rec["obs_eval"] = obs_facts(env)
    assert not rec["obs_eval"]["dropped_present"], rec["obs_eval"]
    rollout(env, lambda o: agent.predict(o, deterministic=True))
    rec["runs"]["E"][key] = rtx.record(env, t0)
    t0 = time.time()
    env = make_env(blds, train, args.seed)
    rollout(env, lambda o: agent.predict(o, deterministic=True))
    rec["runs"]["T"][key] = rtx.record(env, t0)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"nomonth_T_{args.arm}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump(rec, f)
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
