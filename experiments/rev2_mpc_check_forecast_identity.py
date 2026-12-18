"""Checks of the forecast MPC (src/mpc_forecast.py), 3-day rollouts in both settings.

  identity   PersistenceDistrictMPC whose forecast is replaced by the actual series must reproduce the perfect-forecast
             DistrictMPC exactly (zero-change check of experiment-norms section 9).
  causality  at hours t = 30, 50, 70 of a rollout, perturbing every forecast input at the hours the information rule
             treats as unknown (t + 1 onwards; t onwards for inputs not observed at hour t) and the plant's indoor
             temperature from hour t onwards must leave each building's plan unchanged.
  schedules  share of days on which the hourly occupant count, cooling set-point and comfort band equal the previous
             day's (first three buildings).
Prints one line per check and exits with an error if one fails.

Run: python experiments/rev2_mpc_check_forecast_identity.py ~/hcsg/rev1/prep
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import rev1_common as rc  # noqa: E402
from citylearn_env import rollout  # noqa: E402
import mpc_forecast as mf  # noqa: E402
from mpc_controller import DistrictMPC  # noqa: E402


class Ident(mf.PersistenceBuildingMPC):
    def _fill(self, c, x, t, H):
        return x.copy()


class IdentDistrict(mf.PersistenceDistrictMPC):
    def __init__(self, env, twin, theta, *a):
        DistrictMPC.__init__(self, env, twin, theta, *a)
        self.ctrl = [Ident(env, i, twin.theta[b.name], theta, *a) for i, b in enumerate(env.buildings)]


def main():
    prep_dir = sys.argv[1]
    failed = []
    for S in "MT":
        st = rc.Setting(S, days=3)
        twin = pickle.load(open(os.path.join(prep_dir, f"prep_{S}.pkl"), "rb"))["twin"]
        recs = {}
        for name, cls in (("perfect", DistrictMPC), ("ident", IdentDistrict), ("persist", mf.PersistenceDistrictMPC)):
            env = st.eval_env(0)
            pol = cls(env, twin, 0.5, 24, 100.0, S == "M", True)
            rollout(env, pol)
            recs[name] = st.daily(env)
            v = sum(sum(d["viol_occ"]) for d in recs[name].values())
            c = sum(sum(d["cost"]) for d in recs[name].values())
            sm = pol.summary()
            print(S, name, "viol_occ", v, "cost", round(c, 4), json.dumps({k: sm.get(k) for k in (
                "open_loop_q_max_abs_diff", "n_flat_persistence_series_hours", "hour_t_observed", "forecast_mae_To",
                "forecast_mae_occ", "forecast_mae_sp", "forecast_mae_base", "battery_delivered_minus_planned_kwh",
                "battery_stored_energy_realised_minus_planned_kwh")}), flush=True)
        ok = recs["perfect"] == recs["ident"]
        print(S, "IDENTITY perfect == ident:", ok, flush=True)
        if not ok:
            failed.append(f"{S} identity")
        # day-to-day variability of the schedule-like inputs (first three buildings)
        env = st.eval_env(0); env.reset()
        for b in env.buildings[:3]:
            es = b.energy_simulation
            for name, arr in (("occupant_count", es.occupant_count),
                              ("cooling_set_point", es.indoor_dry_bulb_temperature_cooling_set_point),
                              ("comfort_band", es.comfort_band)):
                x = np.asarray(arr, float).reshape(-1)
                n = (min(len(x), env.time_steps) // 24) * 24
                if n < 48:
                    print(S, b.name[-8:], name, "too short"); continue
                D = x[:n].reshape(-1, 24)
                print(S, b.name[-8:], name, "days identical to the previous day:",
                      round(float(np.mean(np.all(D[1:] == D[:-1], axis=1))), 3), flush=True)
        # causality: several hours t, forecast inputs and the plant's future indoor temperature perturbed
        env = st.eval_env(0); obs, _ = env.reset()
        pol = mf.PersistenceDistrictMPC(env, twin, 0.5, 24, 100.0, S == "M", True)
        rng = np.random.default_rng(0)
        worst = 0.0
        for t_check in (30, 50, 70):
            while int(env.time_step) < t_check:
                obs, *_ = env.step(pol(obs))
            t = int(env.time_step)
            for m in pol.ctrl:
                es = env.buildings[m.bi].energy_simulation
                lp_saved = m.last_plan          # the policy's own record of the previous hour (open-loop check)
                a1 = m.plan(env); p1 = dict(m.last_plan)
                saved = {c: v.copy() for c, v in m._act.items()}
                T_saved = np.asarray(es.indoor_dry_bulb_temperature).copy()
                for c, v in m._act.items():
                    s0 = t + 1 if m.k0_observed[c] else t
                    v[s0:] = v[s0:] + rng.normal(0.0, 1.0 + np.abs(v[s0:]), size=len(v) - s0)
                es.indoor_dry_bulb_temperature[t:] = es.indoor_dry_bulb_temperature[t:] + 5.0
                a2 = m.plan(env); p2 = dict(m.last_plan)
                m._act = saved
                m.last_plan = lp_saved
                es.indoor_dry_bulb_temperature[:] = T_saved
                worst = max(worst, abs(a1[0] - a2[0]), abs(a1[1] - a2[1]), abs(p1["T0"] - p2["T0"]))
        print(S, f"CAUSALITY at t=30,50,70: max plan change after perturbing unknown hours = {worst}", flush=True)
        if worst != 0.0:
            failed.append(f"{S} causality")
    if failed:
        raise SystemExit(f"checks failed: {failed}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
