"""Follow-up of rev1_perbuilding_check.py: size and origin of the differences between a fresh rollout and the stored
counterfactual record of the same controller (one setting, one seed, ideal anchor, grid SAC).

  P1  Setting.blend at lambda = 0.5, torch with 1 thread      (the original code path)
  P4  Setting.blend at lambda = 0.5, torch with 4 threads     (as eval.sbatch ran rev1_counterfactual.py)
  Q   per-building blend, all buildings 0.5, 1 thread         (must equal P1 exactly)
  Z1  Setting.blend at lambda = 0, 1 thread

Each is compared with the stored run (lam5 or lam0): per field (occ, viol_occ, cost, cost_ref) whether all buildings
are equal, the max abs difference, the max relative difference of the daily cost and cost_ref, and the max abs
difference of the 7-day district cost ratio over the 42 deployment weeks.

Run: python experiments/rev1_perbuilding_check_detail.py --setting M --seed 0 --model_dir ... --cf_dir ... --output_dir ...
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import rev1_common as rc
from citylearn_env import rollout
from rev1_perbuilding_check import blend_per_building

FIELDS = ("occ", "viol_occ", "cost", "cost_ref")


def compare(d, ref):
    names = sorted(ref)
    out = {}
    for k in FIELDS:
        a = np.asarray([d[n][k] for n in names], float); b = np.asarray([ref[n][k] for n in names], float)
        e = {"equal": bool(np.array_equal(a, b)), "max_abs": float(np.max(np.abs(a - b)))}
        if k in ("cost", "cost_ref"):
            e["max_rel"] = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-9)))
        out[k] = e
    c = np.asarray([d[n]["cost"] for n in names], float); c0 = np.asarray([d[n]["cost_ref"] for n in names], float)
    rc_ = np.asarray([ref[n]["cost"] for n in names], float); rc0 = np.asarray([ref[n]["cost_ref"] for n in names], float)
    D = c.shape[1]
    wr = [abs(c[:, s + 14:s + 21].sum() / c0[:, s + 14:s + 21].sum() - rc_[:, s + 14:s + 21].sum() / rc0[:, s + 14:s + 21].sum())
          for s in range(D - 21 + 1)]
    out["week_cost_ratio_max_abs"] = float(max(wr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["M", "T"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--cf_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    rc.seed_all(args.seed)
    S = rc.Setting(args.setting)
    cf = json.load(open(os.path.join(args.cf_dir, f"cf_{args.setting}_seed{args.seed}_lam.json")))
    g = float(cf["anchor_gain"])
    env0 = S.eval_env(args.seed)
    agent, meta = rc.load_model(args.model_dir, S, args.seed, "grid", env0)
    names = sorted(b.name for b in env0.buildings)
    runs = {}
    t_all = time.time()
    for name, lam, threads, per_b in (("P1", 0.5, 1, False), ("P4", 0.5, 4, False), ("Q", 0.5, 1, True),
                                      ("Z1", 0.0, 1, False)):
        torch.set_num_threads(threads)
        env = S.eval_env(args.seed)
        pol = blend_per_building(S, agent, env, {n: lam for n in names}, g) if per_b else S.blend(agent, env, lam, g)
        rollout(env, pol)
        runs[name] = json.loads(json.dumps(S.daily(env)))
        print(f"[{args.setting} seed{args.seed}] {name} done ({time.time() - t_all:.0f}s)", flush=True)
    res = {"setting": args.setting, "seed": args.seed, "model": meta,
           "P1_vs_cf_lam5": compare(runs["P1"], cf["runs"]["E"]["lam5"]["daily"]),
           "P4_vs_cf_lam5": compare(runs["P4"], cf["runs"]["E"]["lam5"]["daily"]),
           "Q_vs_P1": compare(runs["Q"], runs["P1"]),
           "P4_vs_P1": compare(runs["P4"], runs["P1"]),
           "Z1_vs_cf_lam0": compare(runs["Z1"], cf["runs"]["E"]["lam0"]["daily"])}
    for k, v in res.items():
        if isinstance(v, dict) and "occ" in v:
            print(f"  {k:16s} " + " ".join(f"{f}:{'=' if v[f]['equal'] else 'DIFF'}(abs {v[f]['max_abs']:.3g}"
                                           + (f", rel {v[f]['max_rel']:.2g})" if 'max_rel' in v[f] else ")")
                                           for f in FIELDS) + f" week_cost_ratio {v['week_cost_ratio_max_abs']:.2g}",
                  flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    p = os.path.join(args.output_dir, f"check_detail_{args.setting}_seed{args.seed}.json")
    json.dump(res, open(p, "w"), indent=1)
    print("SAVED", p, flush=True)


if __name__ == "__main__":
    main()
