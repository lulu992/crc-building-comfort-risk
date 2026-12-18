"""Counterfactual rollouts of the Letter's rolling protocol for the first-revision controls (one setting, one seed).

Every controller is rolled out once over July-August (as rolling_eval.py), with the same daily records, so that the
calibration windows and deployment weeks are cut offline. Runs (keys of runs["E"]):

  lam<k>          SAC blend with the ideal-load anchor (the Letter's family; retrained, saved SAC)
  est_lam<k>      SAC blend with the anchor fed by the June-fitted cooling-load estimate (gain re-chosen on June)
  est085_lam<k>,  same, with the estimate scaled by 0.85 / 1.15 during July-August only (estimator drift; gain and
  est115_lam<k>   estimator from June unchanged)
  estnoop_lam<k>  scaled estimated anchor lam * a_anchor (no learning), as the scaled-anchor control of the Letter
  cost_lam<k>     blend of the cost-reward SAC with the ideal-load anchor
  lagrdi<tau>     demand-informed Lagrangian SAC, threshold tau, run unchanged (the family members of the recalibrated
                  Lagrangian baseline; the anchor run is lam10)

Run: python experiments/rev1_counterfactual.py --setting M --seed 0 --model_dir ~/hcsg/rev1/models \
       --prep_dir ~/hcsg/rev1/prep --output_dir ~/hcsg/rev1/counterfactual
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import rev1_common as rc
import rev1_tools as rt
from citylearn_env import rollout

EST_SCALES = {"est": 1.0, "est085": 0.85, "est115": 1.15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prep_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--only", default=None, help="comma-separated run groups (smoke tests)")
    args = ap.parse_args()
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting, days=args.days)
    prep = pickle.load(open(os.path.join(args.prep_dir, f"prep_{args.setting}.pkl"), "rb"))
    est = prep["estimator"]
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    groups = ["lam", "est", "est085", "est115", "estnoop", "cost", "lagrdi"]
    if args.only:
        groups = [g for g in groups if g in args.only.split(",")]
    env0 = S.eval_env(args.seed)
    models = {}
    for kind in ["grid", "cost"] + [f"lagrdi{t:.2f}" for t in rc.LAGR_TAUS]:
        if kind == "cost" and "cost" not in groups or kind.startswith("lagrdi") and "lagrdi" not in groups:
            continue
        models[kind] = rc.load_model(args.model_dir, S, args.seed, kind, env0)
    g_ideal, rates_ideal = rc.choose_gain(S, args.seed)
    g_est, rates_est = rc.choose_gain(S, args.seed, demand_factory=lambda e: rt.estimated_demand_source(est, e))
    rec = {"setting": args.setting, "seed": args.seed, "eval": {"E": list(S.eval_period)}, "lambda_grid": lambdas,
           "anchor_gain": g_ideal, "anchor_train_violation": rates_ideal, "anchor_gain_est": g_est,
           "anchor_train_violation_est": rates_est, "groups": groups, "git_commit": rc.git_commit(),
           "models": {k: v[1] for k, v in models.items()}, "runs": {"E": {}}, "reference": {}}
    runs = rec["runs"]["E"]
    t_all = time.time()
    sac = models["grid"][0]

    def go(key, make):
        t0 = time.time()
        env = S.eval_env(args.seed)
        rollout(env, make(env))
        runs[key] = S.record(env, t0)
        return env

    env = None
    for g in groups:
        if g in ("lam", "est", "est085", "est115", "estnoop", "cost"):
            for k, lam in enumerate(lambdas):
                key = f"lam{k}" if g == "lam" else f"{g}_lam{k}"
                if g == "lam":
                    env = go(key, lambda e, lam=lam: S.blend(sac, e, lam, g_ideal))
                elif g == "cost":
                    env = go(key, lambda e, lam=lam: S.blend(models["cost"][0], e, lam, g_ideal))
                elif g == "estnoop":
                    def mk(e, lam=lam):
                        fb = S.anchor(e, g_est, rt.estimated_demand_source(est, e))
                        return lambda o: [(lam * np.asarray(a)).tolist() for a in fb(o)]
                    env = go(key, mk)
                else:
                    sc = EST_SCALES[g]
                    env = go(key, lambda e, lam=lam, sc=sc: S.blend(sac, e, lam, g_est,
                                                                    rt.estimated_demand_source(est, e, sc)))
            print(f"[{args.setting} seed{args.seed}] group {g} done ({time.time() - t_all:.0f}s)", flush=True)
        elif g == "lagrdi":
            for t in rc.LAGR_TAUS:
                kind = f"lagrdi{t:.2f}"
                env = go(kind, lambda e, kind=kind: S.policy(models[kind][0], e))
            print(f"[{args.setting} seed{args.seed}] group lagrdi done ({time.time() - t_all:.0f}s)", flush=True)
    rec["reference"]["E"] = S.daily(env, reference=True)
    # the ideal-anchor run lam10 must not depend on the SAC: equal to an anchor-only rollout
    if "lam" in groups:
        chk = S.eval_env(args.seed); rollout(chk, S.anchor(chk, g_ideal))
        d1, d2 = runs[f"lam{len(lambdas) - 1}"]["daily"], S.daily(chk)
        if d1 != d2:
            raise RuntimeError("lam10 differs from the anchor-only rollout")
        rec["check_lam10_equals_anchor"] = True
    rec["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "" if not args.only else "_" + "-".join(groups)     # one file per group when split into processes
    path = os.path.join(args.output_dir, f"cf_{args.setting}_seed{args.seed}{suffix}.json")
    json.dump(rec, open(path, "w"))
    print("SAVED", path, f"wall {rec['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
