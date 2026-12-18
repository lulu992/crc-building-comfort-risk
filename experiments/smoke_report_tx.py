"""Sanity report for the setting-T smoke test (12-day periods, 2 training episodes): environment facts, mechanics
(does the anchor hold the set point, does lambda move risk and cost, does the reference stay comfortable) and timing
extrapolated to the full run (720 h training x 25 episodes, 1488 h evaluation). Not a result of the experiment.

Run: python experiments/smoke_report_tx.py <smoke dir>
"""
import json
import os
import sys

import numpy as np


def risk_cost(run):
    d = run["daily"]
    occ = sum(sum(v["occ"]) for v in d.values()); vio = sum(sum(v["viol_occ"]) for v in d.values())
    c = sum(sum(v["cost"]) for v in d.values()); c0 = sum(sum(v["cost_ref"]) for v in d.values())
    return vio / max(occ, 1), c / max(c0, 1e-9)


def main():
    d = sys.argv[1]
    r = json.load(open(os.path.join(d, "rolling_T_seed0.json")))
    days = (r["eval"]["E"][1] - r["eval"]["E"][0]) // 24
    print("buildings", len(r["buildings"]), "train", r["train"], "eval", r["eval"], "git", r["git_commit"])
    for tag in ("env_facts_train", "env_facts_eval"):
        ef = r[tag]
        months = sorted({tuple(v["first_last_month"]) for v in ef.values()})
        print(tag, "months", months, "n_steps", sorted({v["n_steps"] for v in ef.values()}),
              "bands", sorted({x for v in ef.values() for x in v["comfort_band_values"]}))
        print("  action spaces (low/high) distinct:", sorted({(tuple(v["active_actions"]), tuple(v["action_space_low"]),
                                                               tuple(v["action_space_high"])) for v in ef.values()}))
        cn = [v["cooling_nominal_power"] for v in ef.values()]
        print(f"  cooling nominal kW min/median/max {min(cn):.2f}/{np.median(cn):.2f}/{max(cn):.2f}; "
              f"battery kWh {sorted(round(v['battery_capacity'], 1) for v in ef.values())}")
    same = all(r["env_facts_train"][b]["cooling_nominal_power"] == r["env_facts_eval"][b]["cooling_nominal_power"]
               and r["env_facts_train"][b]["battery_capacity"] == r["env_facts_eval"][b]["battery_capacity"]
               for b in r["buildings"])
    print("equipment identical in training and evaluation env:", same)
    print("anchor gain", r["anchor_gain"], "train violation by gain", r["anchor_train_violation"])
    ref = r["reference"]["E"]
    print("reference (no-control) risk", sum(sum(v["viol_occ"]) for v in ref.values()) / max(1, sum(sum(v["occ"]) for v in ref.values())))
    print("per-controller pooled risk / cost ratio over the smoke evaluation period:")
    for k, run in r["runs"]["E"].items():
        rk, cr = risk_cost(run)
        print(f"  {k:24s} risk {rk:.3f} cost {cr:.3f} disc_kpi {run['kpis'].get('discomfort_proportion'):.3f} sec {run['seconds']:.1f}")
    k_anchor = f"lam{len(r['lambda_grid']) - 1}"
    perb = {b: (sum(v["viol_occ"]) / max(1, sum(v["occ"]))) for b, v in r["runs"]["E"][k_anchor]["daily"].items()}
    print("anchor per-building risk:", {b[-6:]: round(x, 3) for b, x in perb.items()})
    # timing extrapolation
    n_eval_rollouts = len(r["runs"]["E"])
    per_step_roll = np.mean([run["seconds"] for run in r["runs"]["E"].values()]) / (24 * days)
    ep_steps = r["train"][1] - r["train"][0]
    # training: first episode explores (no updates), later episodes update; smoke has 2 episodes
    # upper bound: attribute all training time to the (train_episodes - 1) update episodes
    per_step_train = r["train_seconds_sac"] / ((r["train_episodes"] - 1) * ep_steps)
    full_train = 2 * per_step_train * 25 * 720
    full_roll = per_step_roll * (n_eval_rollouts * 1488 + 5 * 720)
    print(f"timing: rollout {per_step_roll * 1000:.1f} ms/step, training {per_step_train * 1000:.1f} ms/step (upper bound per "
          f"update step)")
    print(f"extrapolated main run per seed: training {full_train / 3600:.1f} h + rollouts {full_roll / 3600:.1f} h = "
          f"{(full_train + full_roll) / 3600:.1f} h")
    lf = os.path.join(d, "lagrangian_T_seed0.json")
    if os.path.exists(lf):
        lg = json.load(open(lf))
        t = [v for k, v in lg.items() if k.startswith("train_seconds_")][0]
        per = t / ((lg["train_episodes"] - 1) * ep_steps)
        print(f"lagrangian: {per * 1000:.1f} ms/step training; extrapolated per seed (2 thresholds) "
              f"{2 * per * 25 * 720 / 3600 + 2 * per_step_roll * (1488 + 720) / 3600:.1f} h; history {lg['dual_history']}")
    ab = os.path.join(d, "ablation_noop_T.json")
    if os.path.exists(ab):
        a = json.load(open(ab))
        print("do-nothing ablation risk/cost by lambda:", [tuple(round(x, 3) for x in risk_cost(v)) for v in a["runs"]["E"].values()])


if __name__ == "__main__":
    main()
