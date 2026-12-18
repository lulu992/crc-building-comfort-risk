"""Primal-dual Lagrangian SAC baseline for setting T (Texas), identical to lagrangian_eval.py (setting M) except for
the environment builder (rolling_eval_tx.make_env: cooling-only action space, full-year autosizing).

Run: python experiments/lagrangian_eval_tx.py --seed 0 --output_dir results_tx
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from citylearn_env import rollout  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from rolling_eval import git_commit  # noqa: E402
from rolling_eval_tx import JULAUG, JUNE, load_buildings, make_env, make_eval_env, record  # noqa: E402

REWARD = "lagrangian_reward.LagrangianComfortReward"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--lr", type=float, default=10.0)
    ap.add_argument("--thresholds", default="0.1,0.2")
    ap.add_argument("--n_buildings", type=int, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--output_dir", default="results_tx")
    args = ap.parse_args()
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    blds = load_buildings(args.n_buildings)
    train, ev = JUNE, JULAUG
    if args.days:
        train, ev = (JUNE[0], JUNE[0] + 24 * args.days), (JULAUG[0], JULAUG[0] + 24 * args.days)
    rec = {"setting": "T", "seed": args.seed, "buildings": blds, "train": list(train), "eval": {"E": list(ev)},
           "lr": args.lr, "train_episodes": args.train_episodes, "git_commit": git_commit(), "runs": {"E": {}, "T": {}},
           "dual_history": {}}
    for thr in [float(x) for x in args.thresholds.split(",")]:
        t0 = time.time()
        env_tr = make_env(blds, train, args.seed, reward=REWARD, reward_attributes={"threshold": thr, "lr": args.lr})
        agent = SAC(env_tr)
        agent.learn(episodes=args.train_episodes)
        rec["dual_history"][str(thr)] = env_tr.reward_function.history
        rec[f"train_seconds_{thr}"] = time.time() - t0
        t0 = time.time()
        env = make_eval_env(blds, ev, args.seed)
        rollout(env, lambda o: agent.predict(o, deterministic=True))
        rec["runs"]["E"][f"lagrangian_sac_{thr}"] = record(env, t0)
        t0 = time.time()
        env = make_env(blds, train, args.seed)
        rollout(env, lambda o: agent.predict(o, deterministic=True))
        rec["runs"]["T"][f"lagrangian_sac_{thr}"] = record(env, t0)
        print(f"[T seed{args.seed}] threshold {thr} done; final mu {rec['dual_history'][str(thr)][-1]['mu']}", flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"lagrangian_T_seed{args.seed}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
