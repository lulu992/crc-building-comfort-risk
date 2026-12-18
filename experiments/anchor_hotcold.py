"""Split the comfort anchor's violations into too-cold and too-hot occupied hours, per building and period.
The anchor needs no training, so this re-runs only the anchor at the gain each setting selected on its
training period (read from a rolling_*.json result file).

Run: python experiments/anchor_hotcold.py results_rolling
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from citylearn_env import rollout  # noqa: E402
from comfort_fallback import demand_follow_policy  # noqa: E402
from rolling_eval import CACHE, SETTINGS, make_env  # noqa: E402


def split(env, d0, d1):
    out = {}
    n_t = env.time_steps
    for b in env.buildings:
        T = np.asarray(b.indoor_dry_bulb_temperature, float)[:n_t]
        sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, float)[:n_t]
        occ = np.asarray(b.occupant_count, float)[:n_t] > 0
        band = float(np.asarray(b.comfort_band, float).reshape(-1)[0])
        n = min(len(T), len(sp), len(occ))
        s = slice(24 * d0, min(24 * d1, n))
        cold = (T[s] < sp[s] - band) & occ[s]
        hot = (T[s] > sp[s] + band) & occ[s]
        out[b.name] = {"occupied": int(occ[s].sum()), "too_cold": int(cold.sum()), "too_hot": int(hot.sum())}
    return out


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results_rolling"
    res = {}
    for setting in ("M", "X"):
        r0 = json.load(open(os.path.join(d, f"rolling_{setting}_seed0.json")))
        gain = r0["anchor_gain"]
        cfg = SETTINGS[setting]
        obs = json.load(open(os.path.join(CACHE, cfg["train"][0], "schema.json")))["observations"]
        res[setting] = {"gain": gain}
        for pname, period in cfg["eval"].items():
            env = make_env(period, 0, obs_template=obs)
            rollout(env, demand_follow_policy(env, gain=gain))
            days = env.time_steps // 24
            if setting == "M":
                res[setting]["calibration_July"] = split(env, 0, 31)
                res[setting]["deployment_August"] = split(env, 31, days)
            else:
                res[setting]["calibration_R2" if pname == "E" else "deployment_R1"] = split(env, 0, days)
    for s, v in res.items():
        for k, per in v.items():
            if k == "gain":
                continue
            c = sum(x["too_cold"] for x in per.values()); h = sum(x["too_hot"] for x in per.values())
            print(s, k, "too cold", c, "too hot", h, "share cold", round(c / max(c + h, 1), 3))
    with open(os.path.join(d, "anchor_hotcold.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
