"""Do-nothing ablation for setting T, as ablation_noop.py for M: a(lambda) = lambda * a_anchor (storage idle, cooling
fraction scaled), anchor gain = the one rolling_T_seed0 selected on its training period. No training.

Run: python experiments/ablation_noop_tx.py --output_dir results_tx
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
from rolling_eval import git_commit  # noqa: E402
from rolling_eval_tx import anchor_fn, make_eval_env, record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--output_dir", default="results_tx")
    args = ap.parse_args()
    r0 = json.load(open(os.path.join(args.output_dir, "rolling_T_seed0.json")))
    gain, blds, ev = r0["anchor_gain"], r0["buildings"], tuple(r0["eval"]["E"])
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    rec = {"setting": "T", "seed": 0, "anchor_gain": gain, "buildings": blds, "lambda_grid": lambdas,
           "git_commit": git_commit(), "runs": {"E": {}}}
    for k, lam in enumerate(lambdas):
        t0 = time.time()
        env = make_eval_env(blds, ev, 0)
        fb = anchor_fn(env, gain)
        rollout(env, lambda obs, fb=fb, lam=lam: [(lam * np.asarray(a)).tolist() for a in fb(obs)])
        rec["runs"]["E"][f"lam{k}"] = record(env, t0)
        print(f"[T noop] lam{k} done", flush=True)
    path = os.path.join(args.output_dir, "ablation_noop_T.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, flush=True)


if __name__ == "__main__":
    main()
