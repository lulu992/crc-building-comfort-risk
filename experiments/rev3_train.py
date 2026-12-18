"""Train one learned controller of the third-round experiments (equal training conditions; Travis County groups).

kinds
  grid          the Letter's grid SAC (SolarPenaltyReward, CityLearn observation, no correction), as rev1_train.py;
                trained for every label so that the Travis County groups T2-T5 repeat the Letter's comparison
  eqgrid        EqualInfoSAC (corrected observation + cooling signal + persistence summaries), SolarPenaltyReward
  eqcost        EqualInfoSAC, reward = evaluation cost (rev1_tools.PriceCostReward)
  eqlagr<tau>   EqualInfoSAC, reward = evaluation cost - mu * comfort violation, dual ascent with threshold tau
The eq* kinds enable the observation correction (src/obs_fix.py) before any environment is built; all kinds use the
same training month (June), number of episodes, seeds and SAC hyper-parameters (CityLearn defaults).

After saving, the model is reloaded and its actions are compared with the in-memory agent on the first 48 hours of a
fresh evaluation environment; any difference stops the run.

Run: python experiments/rev3_train.py --label T2 --seed 0 --kind grid --model_dir ~/hcsg/rev3/models
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kind", required=True)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--lagr_lr", type=float, default=10.0)
    ap.add_argument("--days", type=int, default=None, help="smoke test only")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--tag", default="", help="suffix of the kind in the file name (e.g. _ep75)")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    import rev3_common as c3
    if args.kind not in c3.KINDS:
        raise ValueError(f"unknown kind {args.kind}")
    keys = None
    if args.kind.startswith("eq"):
        import obs_fix
        keys = list(obs_fix.enable())
    import rev1_common as rc
    import rev1_tools as rt
    import rev3_tools as r3
    from citylearn.agents.sac import SAC

    rc.seed_all(args.seed)
    S = c3.Setting3(args.label, days=args.days)
    use_price = S.name == "M"
    if args.kind == "grid":
        env, cls = S.train_env(args.seed, reward=rc.GRID_REWARD), SAC
    elif args.kind == "eqgrid":
        env, cls = S.train_env(args.seed, reward=rc.GRID_REWARD), r3.EqualInfoSAC
    elif args.kind == "eqcost":
        env, cls = S.train_env(args.seed, reward=rc.COST_REWARD, attrs={"use_price": use_price}), r3.EqualInfoSAC
    else:
        tau = float(args.kind[len("eqlagr"):])
        env = S.train_env(args.seed, reward="rev3_tools.LagrangianCostReward",
                          attrs={"threshold": tau, "lr": args.lagr_lr, "use_price": use_price})
        cls = r3.EqualInfoSAC
    t0 = time.time()
    agent = cls(env)
    agent.learn(episodes=args.train_episodes)
    secs = time.time() - t0
    kind_file = args.kind + args.tag
    meta = {"label": args.label, "setting": S.name, "seed": args.seed, "kind": args.kind, "kind_file": kind_file,
            "train_episodes": args.train_episodes, "train_period": list(S.train_period),
            "buildings": sorted(b.name for b in env.buildings), "reward": type(env.reward_function).__name__,
            "agent_class": type(agent).__name__, "extra_features": list(r3.FEATURES) if args.kind.startswith("eq")
            else [], "train_seconds": secs, "git_commit": rc.git_commit(), "obs_fix": keys}
    if hasattr(env.reward_function, "history"):
        meta["dual_history"] = env.reward_function.history
    os.makedirs(args.model_dir, exist_ok=True)
    path = c3.model_path(args.model_dir, args.label, args.seed, kind_file)
    rt.save_agent(agent, path + ".tmp", meta)
    os.replace(path + ".tmp", path)

    e1, e2 = S.eval_env(args.seed), S.eval_env(args.seed)
    loaded = r3.load_agent(path, e2)
    o1, _ = e1.reset(); o2, _ = e2.reset()
    f1, f2 = S.policy(agent, e1), S.policy(loaded, e2)
    maxdiff = 0.0
    for _ in range(48):
        a1, a2 = f1(o1), f2(o2)
        if len(a1) != len(a2):
            raise RuntimeError("reloaded agent returns actions for a different number of buildings")
        for x, y in zip(a1, a2):
            maxdiff = max(maxdiff, float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))))
        o1, *_ = e1.step(a1); o2, *_ = e2.step(a1)
    if maxdiff != 0.0:
        raise RuntimeError(f"reloaded agent differs from the trained one: max |a diff| = {maxdiff}")
    meta["reload_check_max_abs_diff"] = maxdiff
    json.dump(meta, open(path.replace(".pkl", ".json"), "w"), indent=1)
    print("SAVED", path, f"train {secs:.0f}s, reload check identical", flush=True)


if __name__ == "__main__":
    main()
