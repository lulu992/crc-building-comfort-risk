"""Check what the observation returned by CityLearn v2.5.0 after step t contains: indoor temperature and storage SoC
of the hour just simulated (t), of the next hour (t + 1, not yet simulated), or something else. Used to answer whether
the SAC observes its own state. Runs the anchor for 48 h in both settings and compares, per building and hour, the
observed indoor_dry_bulb_temperature / electrical_storage_soc with the building arrays at t - 1, t and t + 1.

Run: python experiments/rev2_check_obs_timing.py <out_json>
"""
import json
import sys

import numpy as np

import rev1_common as rc


def main():
    out = {}
    for name in ("M", "T"):
        S = rc.Setting(name)
        env = S.eval_env(0)
        obs, _ = env.reset()
        pol = S.anchor(env, 1.0)
        names = env.observation_names
        rec = []
        for k in range(48):
            t_before = int(env.time_step)
            obs, _, term, trunc, _ = env.step(pol(obs))
            t = int(env.time_step)
            for bi, b in enumerate(env.buildings):
                nm = names[bi] if isinstance(names[0], list) else names
                row = {"step_before": t_before, "time_step_after": t, "building": b.name}
                T = np.asarray(b.energy_simulation.indoor_dry_bulb_temperature, float)
                Tnc = np.asarray(b.energy_simulation.indoor_dry_bulb_temperature_without_control, float) \
                    if hasattr(b.energy_simulation, "indoor_dry_bulb_temperature_without_control") else None
                if "indoor_dry_bulb_temperature" in nm:
                    o = float(obs[bi][nm.index("indoor_dry_bulb_temperature")])
                    row.update({"obs_T": o, "T[t-1]": float(T[t - 1]), "T[t]": float(T[t]),
                                "T[t+1]": float(T[t + 1]) if t + 1 < len(T) else None,
                                "Tnc[t]": float(Tnc[t]) if Tnc is not None else None})
                if "electrical_storage_soc" in nm:
                    soc = np.asarray(b.electrical_storage.soc, float)
                    o = float(obs[bi][nm.index("electrical_storage_soc")])
                    row.update({"obs_soc": o, "soc[t-1]": float(soc[t - 1]), "soc[t]": float(soc[t])})
                rec.append(row)
            if term or trunc:
                break
        def match(key):
            xs = [r for r in rec if "obs_T" in r and r.get(key) is not None and r["step_before"] > 0]
            return float(np.mean([abs(r["obs_T"] - r[key]) < 1e-6 for r in xs])) if xs else None
        def match_soc(key):
            xs = [r for r in rec if "obs_soc" in r and r["step_before"] > 0]
            return float(np.mean([abs(r["obs_soc"] - r[key]) < 1e-6 for r in xs])) if xs else None
        out[name] = {"share_obs_T_equals": {k: match(k) for k in ("T[t-1]", "T[t]", "T[t+1]", "Tnc[t]")},
                     "share_obs_soc_equals": {k: match_soc(k) for k in ("soc[t-1]", "soc[t]")},
                     "observation_names_building0": names[0] if isinstance(names[0], list) else names,
                     "rows": rec[:12]}
        print(name, out[name]["share_obs_T_equals"], out[name]["share_obs_soc_equals"], flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
