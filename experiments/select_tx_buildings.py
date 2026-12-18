"""Planned building selection for setting T (docs/PLAN_T_texas.md). Reads only the dataset's input files
(no simulation, no results). Writes configs/tx_buildings.json.

Eligible: the schema gives the building a cooling_device, its EnergyPlus ideal cooling load is > 0 in at least one
hour of June-August, and hvac_mode permits cooling (1 or 3) in every hour of June-August.
Selection: eligible names sorted, permuted with numpy RandomState(20261019), first N_MAX kept in that order; the
runs use the first N (N = 20 unless the smoke-test timing rule in the analysis plan reduces it).

Run: python experiments/select_tx_buildings.py
"""
import csv
import json
import os

import numpy as np

CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")
TX = "tx_travis_county_neighborhood"
SEED = 20261019
N_MAX = 20
SUMMER = (6, 7, 8)


def main():
    root = os.path.join(CACHE, TX)
    schema = json.load(open(os.path.join(root, "schema.json")))
    stats, eligible = {}, []
    for name, b in schema["buildings"].items():
        rows = list(csv.DictReader(open(os.path.join(root, b["energy_simulation"]))))
        s = [r for r in rows if int(float(r["month"])) in SUMMER]
        cool = [float(r["cooling_demand"]) for r in s]
        mode = [int(float(r["hvac_mode"])) for r in s]
        st = {"summer_hours": len(s), "cooling_hours": int(sum(c > 0 for c in cool)),
              "cooling_kwh": float(sum(cool)),
              "heating_hours": int(sum(float(r["heating_demand"]) > 0 for r in s)),
              "occupied_hours": int(sum(float(r["occupant_count"]) > 0 for r in s)),
              "mode_cooling_ok_hours": int(sum(m in (1, 3) for m in mode)),
              "setpoints_equal_hours": int(sum(float(r["indoor_dry_bulb_temperature_cooling_set_point"])
                                               == float(r["indoor_dry_bulb_temperature_heating_set_point"]) for r in s)),
              "has_cooling_device": b.get("cooling_device") is not None}
        st["eligible"] = bool(st["has_cooling_device"] and st["cooling_hours"] > 0
                              and st["mode_cooling_ok_hours"] == st["summer_hours"])
        stats[name] = st
        if st["eligible"]:
            eligible.append(name)
    eligible = sorted(eligible)
    perm = np.random.RandomState(SEED).permutation(len(eligible))
    selected = [eligible[i] for i in perm[:N_MAX]]
    out = {"dataset": TX, "rule": __doc__.split("\n\n")[1], "seed": SEED, "n_buildings": len(schema["buildings"]),
           "n_eligible": len(eligible), "selected": selected,
           "selected_stats": {n: stats[n] for n in selected},
           "all_buildings_summary": {k: int(sum(v[k] for v in stats.values()))
                                     for k in ("eligible", "has_cooling_device")} |
                                    {"n_with_summer_heating_hours": int(sum(v["heating_hours"] > 0 for v in stats.values())),
                                     "n_setpoints_always_equal": int(sum(v["setpoints_equal_hours"] == v["summer_hours"]
                                                                         for v in stats.values()))}}
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "tx_buildings.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_buildings", "n_eligible", "selected", "all_buildings_summary")}, indent=1))


if __name__ == "__main__":
    main()
