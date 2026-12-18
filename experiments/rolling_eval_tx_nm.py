"""Setting T, uniform no-month version (analysis-plan amendment 4, docs/PLAN_T_texas.md) plus the chained
deployment of docs/PLAN_chained.md.

Identical to rolling_eval_tx.py (same 20 houses, seeds, 25 training episodes, rewards, anchor-gain rule, lambda grid,
baselines, one-day lead-in), except that
  * `month` is switched off in the schema of EVERY environment (training and evaluation), via
    nomonth_eval_tx.make_env, so no SAC used in setting T observes the calendar month: the grid-only SAC inside the
    CRC blend, the shielded SAC and the comfort-weighted SAC are all retrained without it (the Lagrangian SACs already
    were, in results_tx_nomonth);
  * Python's `random` module is seeded as well (CityLearn's replay buffer samples with it), so a rerun is repeatable;
  * after the rolling-protocol record is saved, the chained deployment (chained_eval.run_chained) is run with the
    same grid-only SAC and the same counterfactual lambda-grid rollouts.

Outputs: <output_dir>/rolling_T_seed<seed>.json (same keys as rolling_eval_tx.py) and
         <chained_dir>/chained_T_seed<seed>.json.
Run: python experiments/rolling_eval_tx_nm.py --seed 0 --output_dir ~/hcsg/results_tx_nm --chained_dir ~/hcsg/results_chained
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import nomonth_eval_tx as nme  # noqa: E402
import rolling_eval_tx as rtx  # noqa: E402
from chained_eval import run_chained, seed_all  # noqa: E402
from citylearn_env import rollout  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from rolling_eval import COMFORT_WEIGHTED_REWARD, GRID_REWARD, git_commit  # noqa: E402

# every environment built through rtx (make_env, and make_eval_env which calls it) now has `month` switched off
rtx.make_env = nme.make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--n_buildings", type=int, default=20)
    ap.add_argument("--days", type=int, default=None, help="smoke test: truncate both periods to this many days")
    ap.add_argument("--output_dir", default="results_tx_nm")
    ap.add_argument("--chained_dir", default="results_chained")
    args = ap.parse_args()
    seed_all(args.seed)
    blds = rtx.load_buildings(args.n_buildings)
    train, ev = rtx.JUNE, rtx.JULAUG
    if args.days:
        train, ev = (rtx.JUNE[0], rtx.JUNE[0] + 24 * args.days), (rtx.JULAUG[0], rtx.JULAUG[0] + 24 * args.days)
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    rec = {"setting": "T", "variant": "no_month_uniform", "dropped_observations": list(nme.DROP), "dataset": rtx.TX,
           "buildings": blds, "seed": args.seed, "train": list(train), "eval": {"E": list(ev)},
           "train_episodes": args.train_episodes, "lambda_grid": lambdas, "anchor_gains": list(rtx.ANCHOR_GAINS),
           "eval_lead_in_hours": rtx.LEAD_IN, "cost_unit": "kWh grid import (dataset has no price signal)",
           "git_commit": git_commit(), "python_random_seeded": True, "runs": {}, "reference": {}}
    t_all = time.time()
    env0 = rtx.make_env(blds, train, args.seed)
    env0.reset()
    rec["env_facts_train"] = rtx.env_facts(env0)
    t0 = time.time()
    env_tr = rtx.make_env(blds, train, args.seed, reward=GRID_REWARD)
    rec["obs_train"] = nme.obs_facts(env_tr)
    assert not rec["obs_train"]["dropped_present"], rec["obs_train"]
    sac = SAC(env_tr)
    sac.learn(episodes=args.train_episodes)
    rec["train_seconds_sac"] = time.time() - t0
    print(f"[T-nm seed{args.seed}] grid SAC trained in {rec['train_seconds_sac']:.0f}s", flush=True)
    t0 = time.time()
    cws = SAC(rtx.make_env(blds, train, args.seed, reward=COMFORT_WEIGHTED_REWARD))
    cws.learn(episodes=args.train_episodes)
    rec["train_seconds_comfort_weighted"] = time.time() - t0
    print(f"[T-nm seed{args.seed}] comfort-weighted SAC trained in {rec['train_seconds_comfort_weighted']:.0f}s", flush=True)

    train_viol = {}
    for g in rtx.ANCHOR_GAINS:
        env = rtx.make_env(blds, train, args.seed)
        rollout(env, rtx.anchor_fn(env, g))
        dd = rtx.daily(env)
        train_viol[str(g)] = sum(sum(v["viol_occ"]) for v in dd.values()) / max(1, sum(sum(v["occ"]) for v in dd.values()))
    gain = float(min(rtx.ANCHOR_GAINS, key=lambda g: train_viol[str(g)]))
    rec["anchor_gain"], rec["anchor_train_violation"] = gain, train_viol

    runs = {}
    env = None
    for k, lam in enumerate(lambdas):
        t0 = time.time()
        env = rtx.make_eval_env(blds, ev, args.seed)
        if k == 0:
            rec["obs_eval"] = nme.obs_facts(env)
            assert not rec["obs_eval"]["dropped_present"], rec["obs_eval"]
        rollout(env, rtx.blend_fn(sac, env, lam, gain))
        runs[f"lam{k}"] = rtx.record(env, t0)
        if k == 0:
            rec["env_facts_eval"] = rtx.env_facts(env)
    rec["reference"]["E"] = rtx.daily(env, reference=True)
    for g in rtx.ANCHOR_GAINS:
        if g == gain:
            continue
        t0 = time.time()
        env = rtx.make_eval_env(blds, ev, args.seed)
        rollout(env, rtx.anchor_fn(env, g))
        runs[f"anchor_g{g}"] = rtx.record(env, t0)
    for name, fn in (("basic_rbc", rtx.rbc_summer),
                     ("comfort_weighted_sac", lambda e: (lambda o: cws.predict(o, deterministic=True))),
                     ("shielded_sac", lambda e: rtx.shield_fn(sac, e, gain))):
        t0 = time.time()
        env = rtx.make_eval_env(blds, ev, args.seed)
        rollout(env, fn(env))
        runs[name] = rtx.record(env, t0)
    rec["runs"]["E"] = runs
    rec["wall_seconds_rolling"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"rolling_T_seed{args.seed}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, f"wall {rec['wall_seconds_rolling']:.0f}s", flush=True)

    ch = {k: rec[k] for k in ("setting", "variant", "seed", "buildings", "train", "eval", "lambda_grid",
                               "anchor_gain", "git_commit", "python_random_seeded")}
    ch["runs"], ch["reference"] = {"E": {f"lam{k}": runs[f"lam{k}"] for k in range(len(lambdas))}}, rec["reference"]
    ch["counterfactual_record"] = path
    ch["chained"] = run_chained(
        ch, make_eval_env=lambda: rtx.make_eval_env(blds, ev, args.seed),
        make_blend=lambda e, lam: rtx.blend_fn(sac, e, lam, gain), record_fn=rtx.record,
        lead_in_fn=rtx.lead_in_hours, tag=f" T-nm seed{args.seed}")
    ch["wall_seconds"] = time.time() - t_all
    os.makedirs(args.chained_dir, exist_ok=True)
    path = os.path.join(args.chained_dir, f"chained_T_seed{args.seed}.json")
    json.dump(ch, open(path, "w"))
    print("SAVED", path, f"wall {ch['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
