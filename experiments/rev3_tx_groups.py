"""Disjoint Travis County house groups for the independent test of the setting-T finding (third round, reviewer 2).

The setting-T houses of the Letter are the first 20 of a seeded permutation of the 100 eligible houses
(experiments/select_tx_buildings.py, RandomState(20261019)). The remaining 80 houses of the same permutation, in the
same order, form four further groups of 20: G2 = positions 20-39, G3 = 40-59, G4 = 60-79, G5 = 80-99. G1 = positions
0-19 = configs/tx_buildings.json (checked). The groups are fixed by the permutation alone, before any simulation of
G2-G5. Houses that fail CityLearn's first-step capacity check at the training or evaluation start
(experiments/rev3_check_first_step.py -> configs/tx_groups_first_step.json; the issue of amendment (2) of
docs/PLAN_T_texas.md) are removed from their group and listed under "excluded"; the check reads only the input files.
Writes configs/tx_groups.json.

Run: python experiments/rev3_tx_groups.py
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")
TX = "tx_travis_county_neighborhood"
SEED = 20261019
SUMMER = (6, 7, 8)


def main():
    root = os.path.join(CACHE, TX)
    schema = json.load(open(os.path.join(root, "schema.json")))
    eligible = []
    for name, b in schema["buildings"].items():          # eligibility rule of select_tx_buildings.py
        rows = list(csv.DictReader(open(os.path.join(root, b["energy_simulation"]))))
        s = [r for r in rows if int(float(r["month"])) in SUMMER]
        cool = [float(r["cooling_demand"]) for r in s]
        mode = [int(float(r["hvac_mode"])) for r in s]
        if b.get("cooling_device") is not None and sum(c > 0 for c in cool) > 0 and all(m in (1, 3) for m in mode):
            eligible.append(name)
    eligible = sorted(eligible)
    perm = np.random.RandomState(SEED).permutation(len(eligible))
    order = [eligible[i] for i in perm]
    sel = json.load(open(os.path.join(HERE, "..", "configs", "tx_buildings.json")))["selected"]
    if order[:20] != sel:
        raise RuntimeError("first 20 of the permutation differ from configs/tx_buildings.json")
    if len(order) != 100:
        raise RuntimeError(f"{len(order)} eligible houses, expected 100")
    groups = {f"G{g + 1}": order[20 * g:20 * (g + 1)] for g in range(5)}
    excluded = {}
    fs = os.path.join(HERE, "..", "configs", "tx_groups_first_step.json")
    if os.path.isfile(fs):
        for g, starts in json.load(open(fs)).items():
            for start, bad in starts.items():
                for x in bad:
                    excluded.setdefault(g, []).append({"building": x["building"], "start_hour": int(start),
                                                       "two_load_over_cop": x["two_load_over_cop"],
                                                       "nominal": x["nominal"]})
        for g, xs in excluded.items():
            if g == "G1":
                raise RuntimeError("a house of the Letter's group fails the first-step check")
            drop = {x["building"] for x in xs}
            groups[g] = [b for b in groups[g] if b not in drop]
    out = {"dataset": TX, "seed": SEED, "rule": __doc__.split("\n\n")[1], "n_eligible": len(order), "groups": groups,
           "excluded": excluded, "groups_before_exclusion": {f"G{g + 1}": order[20 * g:20 * (g + 1)] for g in range(5)}}
    path = os.path.join(HERE, "..", "configs", "tx_groups.json")
    json.dump(out, open(path, "w"), indent=1)
    print({k: len(v) for k, v in groups.items()}, "->", path)


if __name__ == "__main__":
    main()
