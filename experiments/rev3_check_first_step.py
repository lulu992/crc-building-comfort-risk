"""First-step heat-pump capacity check (as experiments/check_tx_first_step.py, amendment (2) of docs/PLAN_T_texas.md)
for every house of the groups G1-G5 (configs/tx_groups.json), at the June training start (hour 3624) and at the
evaluation start with the one-day lead-in (hour 4320). CityLearn 2.5.0 books the ideal load of an episode's first step
at reset() and again when the first action is applied, so a house whose 2 * load / COP exceeds the nominal heat-pump
power at a first step cannot be simulated from that start. Writes configs/tx_groups_first_step.json.

Run: python experiments/rev3_check_first_step.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from rolling_eval_tx import make_env  # noqa: E402

groups = json.load(open(os.path.join(HERE, "..", "configs", "tx_groups.json")))["groups"]
res = {}
for g, blds in groups.items():
    res[g] = {}
    for start in (3624, 4320):
        env = make_env(blds, (start, start + 48), 0); env.reset()
        bad = []
        for b in env.buildings:
            T = float(np.asarray(b.weather.outdoor_dry_bulb_temperature)[0])
            d = float(np.asarray(b.energy_simulation.cooling_demand)[0])
            cop = float(b.cooling_device.get_cop(T, heating=False)); nom = float(b.cooling_device.nominal_power)
            if 2 * d / cop > nom + 1e-6:
                bad.append({"building": b.name, "load": d, "two_load_over_cop": 2 * d / cop, "nominal": nom})
        res[g][str(start)] = bad
        print(g, start, "failing", [x["building"][-6:] for x in bad], flush=True)
json.dump(res, open(os.path.join(HERE, "..", "configs", "tx_groups_first_step.json"), "w"), indent=1)
