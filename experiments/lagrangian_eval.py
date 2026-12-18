"""Primal-dual Lagrangian SAC baseline for setting M (v2 protocol), requested by the simulated review.

For each constraint threshold, SAC is trained on M's training period (June) with LagrangianComfortReward (dual
ascent on the occupied-hour violation rate), then rolled out once over the evaluation period (July-August) with the
same daily records as rolling_eval.py, so analyze_rolling.py can score it like every other baseline.

Run: python experiments/lagrangian_eval.py --seed 0 --output_dir results_rolling
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from citylearn_env import build_env_window, rollout  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from rolling_eval import CACHE, SETTINGS, git_commit, make_env, record  # noqa: E402

REWARD = "lagrangian_reward.LagrangianComfortReward"
THRESHOLDS = (0.10, 0.20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--lr", type=float, default=10.0)
    ap.add_argument("--output_dir", default="results_rolling")
    ap.add_argument("--thresholds", default="0.1,0.2")
    ap.add_argument("--tag", default="", help="suffix for sensitivity runs, e.g. _lr3")
    args = ap.parse_args()
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    cfg = SETTINGS["M"]
    obs = json.load(open(os.path.join(CACHE, cfg["train"][0], "schema.json")))["observations"]
    rec = {"setting": "M", "seed": args.seed, "train": list(cfg["train"]), "eval": {"E": list(cfg["eval"]["E"])},
           "lr": args.lr, "train_episodes": args.train_episodes, "git_commit": git_commit(), "runs": {"E": {}},
           "dual_history": {}}
    for thr in [float(x) for x in args.thresholds.split(",")]:
        t0 = time.time()
        schema, start, end = cfg["train"]
        env_tr = build_env_window(schema, seed=args.seed, reward_function=REWARD, start=start, end=end,
                                  obs_template=obs, reward_attributes={"threshold": thr, "lr": args.lr})
        agent = SAC(env_tr)
        agent.learn(episodes=args.train_episodes)
        rec["dual_history"][str(thr)] = env_tr.reward_function.history
        rec[f"train_seconds_{thr}"] = time.time() - t0
        t0 = time.time()
        env = make_env(cfg["eval"]["E"], args.seed, obs_template=obs)
        rollout(env, lambda o: agent.predict(o, deterministic=True))
        rec["runs"]["E"][f"lagrangian_sac_{thr}"] = record(env, t0)
        # the same deterministic policy on its own training month, to separate the train-to-deploy gap
        # (new weather) from the stochastic-versus-deterministic gap
        t0 = time.time()
        env = make_env(cfg["train"], args.seed, obs_template=obs)
        rollout(env, lambda o: agent.predict(o, deterministic=True))
        rec["runs"].setdefault("T", {})[f"lagrangian_sac_{thr}"] = record(env, t0)
        print(f"[M seed{args.seed}] threshold {thr} done; final mu {rec['dual_history'][str(thr)][-1]['mu']}", flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"lagrangian_M_seed{args.seed}{args.tag}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
