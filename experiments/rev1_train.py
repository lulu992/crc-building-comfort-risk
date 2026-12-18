"""Train and save one learned controller for the first-revision experiments.

kinds
  grid          grid-only SAC with SolarPenaltyReward (the performance policy of the Letter, retrained and saved)
  cost          SAC whose reward is the evaluation cost (rev1_tools.PriceCostReward: price-weighted in M, grid import
                in T), requested by reviewer 2 (reward vs evaluation cost)
  lagrdi<tau>   Lagrangian SAC (primal-dual, threshold tau) that also observes the anchor's cooling signal
                (rev1_tools.DemandInformedSAC): the learned baseline with matched information, recalibrated per window
                downstream (rev1_counterfactual.py / rev1_chained.py)

Training period, episodes and seeds are those of the Letter (June, 25 episodes). After saving, the model is reloaded on
a fresh evaluation environment and its actions are compared with the in-memory agent on the first 48 hours; any
difference stops the run.

Run: python experiments/rev1_train.py --setting M --seed 0 --kind grid --model_dir ~/hcsg/rev1/models
"""
import argparse
import json
import os
import time

import numpy as np

import rev1_common as rc
import rev1_tools as rt
from citylearn.agents.sac import SAC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kind", required=True, choices=rc.KINDS)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--lagr_lr", type=float, default=10.0)
    ap.add_argument("--days", type=int, default=None, help="smoke test only")
    ap.add_argument("--model_dir", required=True)
    args = ap.parse_args()
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    if args.kind == "grid":
        env, cls = S.train_env(args.seed, reward=rc.GRID_REWARD), SAC
    elif args.kind == "cost":
        env, cls = S.train_env(args.seed, reward=rc.COST_REWARD, attrs={"use_price": args.setting == "M"}), SAC
    else:
        tau = float(args.kind[len("lagrdi"):])
        env = S.train_env(args.seed, reward=rc.LAGR_REWARD, attrs={"threshold": tau, "lr": args.lagr_lr})
        cls = rt.DemandInformedSAC
    t0 = time.time()
    agent = cls(env)
    agent.learn(episodes=args.train_episodes)
    secs = time.time() - t0
    meta = {"setting": args.setting, "seed": args.seed, "kind": args.kind, "train_episodes": args.train_episodes,
            "train_period": list(S.train_period), "reward": type(env.reward_function).__name__,
            "train_seconds": secs, "git_commit": rc.git_commit()}
    if hasattr(env.reward_function, "history"):
        meta["dual_history"] = env.reward_function.history
    os.makedirs(args.model_dir, exist_ok=True)
    path = rc.model_path(args.model_dir, args.setting, args.seed, args.kind)
    rt.save_agent(agent, path, meta)

    # reload check on two fresh evaluation environments, stepped with the in-memory agent's actions
    e1, e2 = S.eval_env(args.seed), S.eval_env(args.seed)
    loaded = rt.load_agent(path, e2)
    o1, _ = e1.reset(); o2, _ = e2.reset()
    f1, f2 = S.policy(agent, e1), S.policy(loaded, e2)
    maxdiff = 0.0
    for _ in range(48):
        a1, a2 = f1(o1), f2(o2)
        if len(a1) != len(a2):
            raise RuntimeError("reloaded agent returns actions for a different number of buildings")
        for x, y in zip(a1, a2):   # buildings may have different action dimensions (setting T)
            maxdiff = max(maxdiff, float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))))
        o1, *_ = e1.step(a1); o2, *_ = e2.step(a1)
    if maxdiff != 0.0:
        raise RuntimeError(f"reloaded agent differs from the trained one: max |a diff| = {maxdiff}")
    meta["reload_check_max_abs_diff"] = maxdiff
    json.dump(meta, open(path.replace(".pkl", ".json"), "w"), indent=1)
    print("SAVED", path, f"train {secs:.0f}s, reload check identical", flush=True)


if __name__ == "__main__":
    main()
