"""Ablation requested by the second simulated review: replace the learned controller by a do-nothing controller
(storage idle, no cooling), so a(lambda) = lambda * a_anchor. If CRC over this family certifies the same comfort at
the same cost as CRC over the SAC blend, the learned controller contributes nothing at the certified operating points.
The anchor gain is the one each setting selected on its training period. No training is involved.

Run: python experiments/ablation_noop.py --setting M --output_dir results_rolling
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
from comfort_fallback import demand_follow_policy  # noqa: E402
from rolling_eval import CACHE, SETTINGS, git_commit, make_env, record  # noqa: E402


def noop_blend(env, lam, gain):
    fb = demand_follow_policy(env, gain=gain)
    return lambda obs: [(lam * np.asarray(a)).tolist() for a in fb(obs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--output_dir", default="results_rolling")
    args = ap.parse_args()
    cfg = SETTINGS[args.setting]
    r0 = json.load(open(os.path.join(args.output_dir, f"rolling_{args.setting}_seed0.json")))
    gain = r0["anchor_gain"]
    obs = json.load(open(os.path.join(CACHE, cfg["train"][0], "schema.json")))["observations"]
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    rec = {"setting": args.setting, "seed": 0, "anchor_gain": gain, "lambda_grid": lambdas, "git_commit": git_commit(),
           "runs": {}, "mean_cooling_action": {}}
    for pname, period in cfg["eval"].items():
        runs = {}
        for k, lam in enumerate(lambdas):
            t0 = time.time()
            env = make_env(period, 0, obs_template=obs)
            rollout(env, noop_blend(env, lam, gain))
            runs[f"lam{k}"] = record(env, t0)
        rec["runs"][pname] = runs
        print(f"[{args.setting}] {pname} done", flush=True)
    path = os.path.join(args.output_dir, f"ablation_noop_{args.setting}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
