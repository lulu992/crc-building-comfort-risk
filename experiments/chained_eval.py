"""Chained (state-continuous) rolling deployment, planned in docs/PLAN_chained.md before any run.

In the rolling evaluation of analyze_rolling.py every lambda has its own continuous trajectory over the evaluation
period, and a deployment week is scored on the trajectory of the lambda selected for it, so the week starts from the
state that ALWAYS running that lambda would have left. A real rolling deployment switches lambda week by week and the
building state (indoor temperature, battery and tank state of charge) carries over from the lambda that actually ran
the week before. This script simulates that.

Per setting and seed:
  1. train the grid-only SAC on June and choose the anchor gain on June, exactly as rolling_eval.py
     (rolling_eval_tx_nm.py for setting T, where `month` is removed from the observation);
  2. roll out the 11-value lambda grid once each over the evaluation period (July-August). These are the
     counterfactual calibration rollouts: the calibration window of week k is cut from them, as in the existing
     rolling evaluation;
  3. for each target alpha, select lambda_hat_k at every week boundary with analyze_rolling.select (pooled CRC on the
     monotone envelope, with abstention) on the W calibration days before the week, i.e. exactly the selection the
     existing rolling evaluation makes for that window;
  4. run ONE continuous simulation of the evaluation period in which days [0, W) run the anchor (no calibration
     window exists yet; this is what an abstaining deployment runs) and week k runs lambda_hat_k (the anchor when
     CRC abstains), starting from the state the previous week left. Days after the last full week run the anchor and
     are not scored.
Schedules that coincide across alphas are simulated once. A mechanics check runs the same chained machinery with a
constant lambda = 0.5 schedule and compares it with the independent lambda = 0.5 rollout (they must be identical).

Run: python experiments/chained_eval.py --setting M --seed 0 --output_dir ~/hcsg/results_chained
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from citylearn_env import rollout  # noqa: E402
import analyze_rolling as ar  # noqa: E402

ALPHAS = ar.ALPHAS            # (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30): every target of the main tables
W_CAL = 14                    # the calibration window of the headline rolling results
H = ar.HORIZON                # 7-day deployment week
CHECK_LAMBDA_INDEX = 5        # lambda = 0.5 (queries the SAC every hour)


def week_starts(n_days, W=W_CAL, h=H):
    return list(range(W, n_days - h + 1, h))


def schedules(rec, period="E", W=W_CAL, alphas=ALPHAS):
    """Per alpha: list of (week_start, lambda index, certified) from the counterfactual record rec."""
    nd = ar.n_days(rec, period)
    out = {}
    for al in alphas:
        rows = []
        for s in week_starts(nd, W):
            k = ar.select(rec, period, s - W, s, al)
            rows.append([s, int(k if k is not None else ar.n_lam(rec) - 1), k is not None])
        out[str(al)] = rows
    return out


def day_lambda_index(sched_rows, n_days, n_lam):
    """Lambda index for every recorded day: anchor before the first week and after the last full week."""
    idx = [n_lam - 1] * n_days
    for s, k, _ in sched_rows:
        for d in range(s, min(s + H, n_days)):
            idx[d] = k
    return idx


def chained_policy(env, day_idx, lambdas, make_blend, lead_in_fn):
    """One policy for the whole episode: on recorded day d it acts as the blend with lambda = lambdas[day_idx[d]].
    The blend functions are built once per lambda on THIS env, so the state simply carries over between weeks.
    Unrecorded lead-in hours (setting T) belong to day 0; lead_in_fn is evaluated after reset (first call)."""
    fns = {k: make_blend(env, lambdas[k]) for k in sorted(set(day_idx))}
    lead = []

    def f(obs):
        if not lead:
            lead.append(int(lead_in_fn(env)))
        d = (int(env.time_step) - lead[0]) // 24
        d = min(max(d, 0), len(day_idx) - 1)
        return fns[day_idx[d]](obs)
    return f


def run_chained(rec, make_eval_env, make_blend, record_fn, lead_in_fn, period="E", W=W_CAL, alphas=ALPHAS, tag=""):
    """Steps 3-4 above on the counterfactual record rec; returns the chained part of the output file."""
    lambdas = rec["lambda_grid"]
    nd = ar.n_days(rec, period)
    nl = ar.n_lam(rec)
    sch = schedules(rec, period, W, alphas)
    out = {"W": W, "H": H, "alphas": list(alphas), "week_starts": week_starts(nd, W), "schedules": sch,
           "runs": {}, "alpha_to_run": {}}
    cache = {}
    for al in alphas:
        day_idx = day_lambda_index(sch[str(al)], nd, nl)
        key = "sched_" + "-".join(str(k) for _, k, _ in sch[str(al)])
        out["alpha_to_run"][str(al)] = key
        if key in cache:
            continue
        t0 = time.time()
        env = make_eval_env()
        rollout(env, chained_policy(env, day_idx, lambdas, make_blend, lead_in_fn))
        out["runs"][key] = record_fn(env, t0)
        out["runs"][key]["day_lambda_index"] = day_idx
        cache[key] = True
        print(f"[chained{tag}] alpha {al}: schedule {key} simulated in {time.time() - t0:.0f}s", flush=True)
    # mechanics check: constant lambda = 0.5 through the chained machinery == independent lambda = 0.5 rollout
    t0 = time.time()
    env = make_eval_env()
    rollout(env, chained_policy(env, [CHECK_LAMBDA_INDEX] * nd, lambdas, make_blend, lead_in_fn))
    chk = record_fn(env, t0)
    ref = rec["runs"][period][f"lam{CHECK_LAMBDA_INDEX}"]["daily"]
    diffs = []
    for b in ref:
        for fld in ("viol_occ", "occ", "cost"):
            diffs.append(float(np.max(np.abs(np.asarray(ref[b][fld], float) - np.asarray(chk["daily"][b][fld], float)))))
    out["mechanics_check"] = {"lambda": lambdas[CHECK_LAMBDA_INDEX], "max_abs_diff": max(diffs),
                              "identical": bool(max(diffs) == 0.0)}
    print(f"[chained{tag}] mechanics check max |diff| = {max(diffs)}", flush=True)
    return out


def seed_all(seed):
    random.seed(seed)        # CityLearn's replay buffer samples with Python's `random`
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def main_mx():
    """Settings M and X (rolled within record R2 = M3): train, counterfactual lambda grid on E, chained runs."""
    import rolling_eval as re_
    from citylearn.agents.sac import SAC
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "X"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--days", type=int, default=None, help="smoke test: truncate both periods to this many days")
    ap.add_argument("--output_dir", default="results_chained")
    args = ap.parse_args()
    seed_all(args.seed)
    cfg = re_.SETTINGS[args.setting]
    train, ev = cfg["train"], cfg["eval"]["E"]
    if args.days:
        train = (train[0], train[1], train[1] + 24 * args.days)
        ev = (ev[0], ev[1], ev[1] + 24 * args.days)
    obs_template = json.load(open(os.path.join(re_.CACHE, cfg["train"][0], "schema.json")))["observations"]
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    rec = {"setting": args.setting, "seed": args.seed, "train": list(train), "eval": {"E": list(ev)},
           "train_episodes": args.train_episodes, "lambda_grid": lambdas, "anchor_gains": list(re_.ANCHOR_GAINS),
           "git_commit": re_.git_commit(), "python_random_seeded": True, "runs": {"E": {}}, "reference": {}}
    t_all = time.time()
    t0 = time.time()
    sac = SAC(re_.make_env(train, args.seed, reward=re_.GRID_REWARD, obs_template=obs_template))
    sac.learn(episodes=args.train_episodes)
    rec["train_seconds_sac"] = time.time() - t0
    print(f"[{args.setting} seed{args.seed}] grid SAC trained in {rec['train_seconds_sac']:.0f}s", flush=True)
    train_viol = {}
    for g in re_.ANCHOR_GAINS:
        env = re_.make_env(train, args.seed, obs_template=obs_template)
        rollout(env, re_.blend_fn(sac, env, 1.0, g))
        dd = re_.daily(env)
        train_viol[str(g)] = sum(sum(v["viol_occ"]) for v in dd.values()) / sum(sum(v["occ"]) for v in dd.values())
    gain = float(min(re_.ANCHOR_GAINS, key=lambda g: train_viol[str(g)]))
    rec["anchor_gain"], rec["anchor_train_violation"] = gain, train_viol
    env = None
    for k, lam in enumerate(lambdas):
        t0 = time.time()
        env = re_.make_env(ev, args.seed, obs_template=obs_template)
        rollout(env, re_.blend_fn(sac, env, lam, gain))
        rec["runs"]["E"][f"lam{k}"] = re_.record(env, t0)
    rec["reference"]["E"] = re_.daily(env, reference=True)
    print(f"[{args.setting} seed{args.seed}] counterfactual lambda grid done", flush=True)
    rec["chained"] = run_chained(
        rec, make_eval_env=lambda: re_.make_env(ev, args.seed, obs_template=obs_template),
        make_blend=lambda e, lam: re_.blend_fn(sac, e, lam, gain), record_fn=re_.record,
        lead_in_fn=lambda e: 0, tag=f" {args.setting} seed{args.seed}")
    rec["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"chained_{args.setting}_seed{args.seed}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, f"wall {rec['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main_mx()
