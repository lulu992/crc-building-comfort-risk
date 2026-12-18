"""Dataset facts behind the setup description (REVISION_NOTES, dataset description correction).

Match each CityLearn 2023 challenge building to the Travis County houses on hourly non-shiftable load, hot-water
demand, occupancy, cooling set-point and cooling demand (Pearson r, June window; for phase_3_1 offsets of up to one
week around 1 June are tried). Prints the best match per series and the houses selected for setting T.
Run on a machine with ~12 GB of memory: python -I experiments/check_dataset_overlap.py
"""
import json
import os

import numpy as np
import pandas as pd

D = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets/")
HERE = os.path.dirname(os.path.abspath(__file__))
sel = json.load(open(os.path.join(HERE, "..", "configs", "tx_buildings.json")))["selected"]
s = json.load(open(D + "tx_travis_county_neighborhood/schema.json"))["buildings"]
cols = ["non_shiftable_load", "dhw_demand", "occupant_count", "indoor_dry_bulb_temperature_cooling_set_point",
        "cooling_demand"]
T = {k: pd.read_csv(D + "tx_travis_county_neighborhood/" + v["energy_simulation"], usecols=lambda c: c in cols)
     for k, v in s.items()}


def match(series, col, offsets):
    best = (-2, None, None)
    x = series[col].values
    for k, t in T.items():
        y = t[col].values
        for off in offsets:
            seg = y[off:off + len(x)]
            if len(seg) < len(x) or seg.std() == 0 or x.std() == 0:
                continue
            r = float(np.corrcoef(x, seg)[0, 1])
            if r > best[0]:
                best = (round(r, 4), k.split("-")[-1], off)
    return best


june2018 = [3624]  # hour index of 1 June in the 8760-h Travis County year
for ds, offs in [("citylearn_challenge_2023_phase_1", june2018),
                 ("citylearn_challenge_2023_phase_3_1", list(range(3624 - 24 * 7, 3624 + 24 * 7 + 1, 24)))]:
    sch = json.load(open(D + ds + "/schema.json"))["buildings"]
    for b in sch:
        df = pd.read_csv(D + ds + "/" + sch[b]["energy_simulation"])
        if len(df) > 720:
            df = df.iloc[:720]
        out = {c: match(df, c, offs) for c in cols if c in df}
        print(ds.replace("citylearn_challenge_2023_", ""), b, out, flush=True)
print("selected T houses (suffix):", [n.split("-")[-1] for n in sel])
