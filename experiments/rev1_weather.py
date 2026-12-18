"""Daily outdoor temperature and ideal cooling load of the evaluation period, and monthly temperature statistics, for
settings M and T (reviewer 3, comment 3). Reads the dataset files only (weather.csv and the building files named in
schema.json); the ideal cooling load is the dataset's `cooling_demand` column, i.e. the load the anchor follows.

Run: python experiments/rev1_weather.py <out_json>
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")
SETS = {"M": ("citylearn_challenge_2023_phase_3_1", None, 0, 720, 720, 2208),
        "T": ("tx_travis_county_neighborhood", "configs/tx_buildings.json", 3624, 4344, 4344, 5832)}
MONTHS = {"M": {"June": (0, 720), "July": (720, 1464), "August": (1464, 2208)},
          "T": {"June": (3624, 4344), "July": (4344, 5088), "August": (5088, 5832)}}


def col(path, name):
    with open(path) as f:
        return [float(r[name]) for r in csv.DictReader(f)]


def main():
    out = {}
    root = os.path.join(os.path.dirname(__file__), "..")
    for s, (ds, sel, tr0, tr1, e0, e1) in SETS.items():
        d = os.path.join(CACHE, ds)
        schema = json.load(open(os.path.join(d, "schema.json")))
        names = json.load(open(os.path.join(root, sel)))["selected"][:20] if sel else \
            [n for n, b in schema["buildings"].items() if b.get("include", True)]
        To = col(os.path.join(d, schema["buildings"][names[0]]["weather"]), "outdoor_dry_bulb_temperature")
        loads = [col(os.path.join(d, schema["buildings"][n]["energy_simulation"]), "cooling_demand") for n in names]
        n_days = (e1 - e0) // 24
        daily_T = [sum(To[e0 + 24 * k:e0 + 24 * (k + 1)]) / 24 for k in range(n_days)]
        daily_L = [sum(sum(L[e0 + 24 * k:e0 + 24 * (k + 1)]) for L in loads) / len(loads) for k in range(n_days)]
        mon = {}
        for m, (a, b) in MONTHS[s].items():
            x = To[a:b]; days = [x[i:i + 24] for i in range(0, len(x), 24)]
            L = [sum(sum(Lb[a + 24 * i:a + 24 * (i + 1)]) for Lb in loads) / len(loads) for i in range(len(days))]
            mon[m] = {"mean_temp": sum(x) / len(x), "mean_daily_max": sum(max(v) for v in days) / len(days),
                      "mean_daily_min": sum(min(v) for v in days) / len(days),
                      "mean_daily_cooling_load_kwh_per_building": sum(L) / len(L)}
        out[s] = {"dataset": ds, "buildings": names, "monthly": mon,
                  "daily_eval": {"temp": daily_T, "load": daily_L}}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps({s: v["monthly"] for s, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
