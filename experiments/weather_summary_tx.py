"""Outdoor dry-bulb temperature of the periods used by settings M/X (CityLearn 2023 records R2 and R1) and T (Texas),
for the setup section. Reads the dataset weather files only.

Run: python experiments/weather_summary_tx.py [results_tx]   -> results_tx/WEATHER.json
"""
import csv
import json
import os
import sys

CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")


def temps(ds):
    with open(os.path.join(CACHE, ds, "weather.csv")) as f:
        return [float(r["outdoor_dry_bulb_temperature"]) for r in csv.DictReader(f)]


def stats(x):
    days = [x[i:i + 24] for i in range(0, len(x) - len(x) % 24, 24)]
    return sum(x) / len(x), sum(max(d) for d in days) / len(days)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results_tx"
    r2 = temps("citylearn_challenge_2023_phase_3_1")
    r1 = temps("citylearn_challenge_2023_phase_1")
    tx = temps("tx_travis_county_neighborhood")
    periods = {"MJune": r2[0:720], "MJulAug": r2[720:2208], "ROneJune": r1[0:720],
               "TJune": tx[3624:4344], "TJulAug": tx[4344:5832]}
    res = {}
    for k, x in periods.items():
        m, dmax = stats(x)
        res[k + "Mean"] = m; res[k + "DailyMax"] = dmax
    res["note"] = "outdoor dry-bulb temperature, deg C; mean over hours and mean of daily maxima"
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "WEATHER.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
