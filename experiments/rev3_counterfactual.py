"""Counterfactual rollouts of the third-round experiments (one label, one seed, one family per process).

Every controller is rolled out once over July-August (setting T with its one-day lead-in) and the daily records are
stored, so that the 14-day calibration windows and 7-day deployment weeks are cut offline (rev3_analyze.py), exactly as
in the Letter's counterfactual protocol (rev1_counterfactual.py).

families
  anchor   seed-independent runs (environment seed 0): the ideal-load anchor (gain chosen on June, rev1_common rule)
           -> lam10, the scaled anchor lam * a_anchor for lam = 0, 0.1, ..., 0.9 -> noop_lam<k>, and the
           no-control reference; also writes the chosen gain to gain_<label>.json for the other families
  grid     blend of the grid SAC with the anchor, lam = 0, ..., 0.9 -> lam<k>                 (no observation fix)
  eqgrid   same with the equal-information SAC trained on SolarPenaltyReward                    (observation fix)
  eqcost   same with the equal-information SAC trained on the evaluation cost                    (observation fix)
  eqlagr   the four equal-information Lagrangian SACs run unchanged, tau = 0.30, 0.20, 0.10, 0.05 -> lagr<tau>
                                                                                               (observation fix)
Output: <output_dir>/cf3_<label>_seed<seed>_<family>.json

Run: python experiments/rev3_counterfactual.py --label T2 --seed 0 --family grid --model_dir ~/hcsg/rev3/models \
       --output_dir ~/hcsg/rev3/cf
"""
import argparse
import json
import os
import time

import numpy as np

FAMILIES = ("anchor", "grid", "eqgrid", "eqcost", "eqlagr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--kind_tag", default="", help="model file suffix (e.g. _ep75)")
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    import rev3_common as c3
    keys = None
    if args.family.startswith("eq"):
        import obs_fix
        keys = list(obs_fix.enable())
    import rev1_common as rc
    from citylearn_env import rollout

    rc.seed_all(args.seed)
    S = c3.Setting3(args.label, days=args.days)
    lambdas = [round(0.1 * k, 1) for k in range(11)]
    os.makedirs(args.output_dir, exist_ok=True)
    gain_file = os.path.join(args.output_dir, f"gain_{args.label}{'_d' + str(args.days) if args.days else ''}.json")
    rec = {"label": args.label, "setting": S.name, "seed": args.seed, "family": args.family,
           "eval": {"E": list(S.eval_period)}, "lambda_grid": lambdas, "obs_fix": keys,
           "buildings": sorted(S.blds) if S.name == "T" else None, "git_commit": rc.git_commit(),
           "runs": {"E": {}}}
    runs = rec["runs"]["E"]
    t_all = time.time()

    def go(key, make):
        t0 = time.time()
        env = S.eval_env(args.seed if args.family != "anchor" else 0)
        rollout(env, make(env))
        runs[key] = S.record(env, t0)
        print(f"  {key} {runs[key]['seconds']:.0f}s", flush=True)
        return env

    if args.family == "anchor":
        g, rates = rc.choose_gain(S, 0)
        json.dump({"label": args.label, "anchor_gain": g, "anchor_train_violation": rates}, open(gain_file, "w"))
        rec["anchor_gain"], rec["anchor_train_violation"] = g, rates
        env = go("lam10", lambda e: S.anchor(e, g))
        rec["reference"] = {"E": S.daily(env, reference=True)}
        for k, lam in enumerate(lambdas[:-1]):
            def mk(e, lam=lam):
                fb = S.anchor(e, g)
                return lambda o: [(lam * np.asarray(a)).tolist() for a in fb(o)]
            go(f"noop_lam{k}", mk)
    else:
        g = json.load(open(gain_file))["anchor_gain"]
        rec["anchor_gain"] = g
        env0 = S.eval_env(args.seed)
        if args.family == "eqlagr":
            for tau in sorted(c3.EQ_LAGR_TAUS, reverse=True):
                kind = f"eqlagr{tau:.2f}"
                agent, info = c3.load_model(args.model_dir, S, args.seed, kind + args.kind_tag, env0)
                rec.setdefault("models", {})[kind] = info
                go(f"lagr{tau:.2f}", lambda e, agent=agent: S.policy(agent, e))
        else:
            agent, info = c3.load_model(args.model_dir, S, args.seed, args.family + args.kind_tag, env0)
            rec["models"] = {args.family: info}
            for k, lam in enumerate(lambdas[:-1]):
                go(f"lam{k}", lambda e, lam=lam: S.blend(agent, e, lam, g))
    rec["wall_seconds"] = time.time() - t_all
    path = os.path.join(args.output_dir, f"cf3_{args.label}_seed{args.seed}_{args.family}{args.kind_tag}"
                        f"{'_d' + str(args.days) if args.days else ''}.json")
    json.dump(rec, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("SAVED", path, f"wall {rec['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
