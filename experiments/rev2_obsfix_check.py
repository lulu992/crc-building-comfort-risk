"""Checks of the observation correction src/obs_fix.py (second revision, option B). No training.

Per setting (M, T), a 72-h rollout with the correction enabled (anchor cooling at gain 0.6 plus seeded random actions
for every storage device). For every building and active observation key, two values of the same hour h are recorded:

  before[h]    the uncorrected agent observation of hour h, read right after the step that advanced time to h (hour h
               not simulated yet: what CityLearn returns to the agent)
  realised[h]  the same key for hour h read after hour h has been simulated (one step later, with the building's time
               step set back to h, through the uncorrected function)

and the corrected observation returned by env.step at the step that advanced time to h + 1. Pass conditions (exit
non-zero otherwise):
  corrected keys      corrected observation at h + 1 == realised[h] at every step (the agent sees the realised value of
                      the hour just simulated); placeholder_seen reports whether before[h] != realised[h] at some step
                      (False is possible for quantities that stay zero in the cooling season, e.g. heating)
  uncorrected keys    the corrected observation equals the uncorrected one at every step (unchanged), and
                      before[h] == realised[h] at every step (the key is not a placeholder that the correction misses)
  physics and reward  replaying the same action sequence with the correction switched off gives identical rewards and
                      daily records
Run: python experiments/rev2_obsfix_check.py <out_json>
"""
import json
import sys

import numpy as np

import rev1_common as rc
import obs_fix
from citylearn.building import Building

STEPS = 72
TOL = 1e-9


def policy(S, env, gain, seed):
    base = S.anchor(env, gain)
    rng = np.random.default_rng(seed)

    def f(obs):
        acts = [list(a) for a in base(obs)]
        for i, b in enumerate(env.buildings):
            for j, name in enumerate(b.active_actions):
                if "storage" in name:
                    acts[i][j] = float(rng.uniform(-0.5, 0.5))
        return acts
    return f


def orig_at(b, h):
    t = b.time_step
    b.time_step = h
    try:
        return obs_fix._ORIG(b)
    finally:
        b.time_step = t


def main():
    keys = obs_fix.enable()
    out = {"keys": list(keys), "settings": {}}
    ok = True
    for name in ("M", "T"):
        S = rc.Setting(name)
        env = S.eval_env(0)
        obs, _ = env.reset()
        pol = policy(S, env, 0.6, 1)
        names = env.observation_names
        for bi, b in enumerate(env.buildings):
            if list(obs_fix._ORIG(b).keys()) != names[bi]:
                raise RuntimeError(f"{name} {b.name}: observation order differs from observation_names")
        before, realised, corrected, acts, rews = {}, {}, {}, [], []
        for k in range(STEPS):
            a = pol(obs)
            acts.append(a)
            obs, r, term, trunc, _ = env.step(a)
            rews.append([float(x) for x in r])
            h = int(env.time_step)
            for bi, b in enumerate(env.buildings):
                before[(bi, h)] = dict(obs_fix._ORIG(b))
                corrected[(bi, h)] = dict(zip(names[bi], [float(v) for v in obs[bi]]))
                if h - 1 >= 1:
                    realised[(bi, h - 1)] = dict(orig_at(b, h - 1))
            if term or trunc:
                break
        res, fails = {}, []
        for (bi, h), cor in corrected.items():
            if (bi, h - 1) not in realised or (bi, h - 1) not in before:
                continue
            for key, v in cor.items():
                e = res.setdefault(key, {"corrected": key in keys, "max_err_vs_realised_prev": 0.0,
                                         "placeholder_seen": False, "max_change_by_fix": 0.0, "n": 0})
                e["n"] += 1
                rp, bp = float(realised[(bi, h - 1)][key]), float(before[(bi, h - 1)][key])
                e["placeholder_seen"] |= abs(bp - rp) > TOL
                if key in keys:
                    e["max_err_vs_realised_prev"] = max(e["max_err_vs_realised_prev"], abs(v - rp))
                else:
                    e["max_change_by_fix"] = max(e["max_change_by_fix"], abs(v - float(before[(bi, h)][key])))
        for key, e in res.items():
            if e["corrected"] and e["max_err_vs_realised_prev"] > 1e-6:
                fails.append(f"{key}: corrected value differs from the realised value of the hour just simulated")
            if not e["corrected"] and e["max_change_by_fix"] > TOL:
                fails.append(f"{key}: changed although not corrected")
            if not e["corrected"] and e["placeholder_seen"]:
                fails.append(f"{key}: placeholder in the observation but not corrected")
        # physics and reward unchanged without the correction
        Building.observations = obs_fix._ORIG
        try:
            env2 = S.eval_env(0)
            env2.reset()
            rews2 = []
            for a in acts:
                _, r, term, trunc, _ = env2.step(a)
                rews2.append([float(x) for x in r])
                if term or trunc:
                    break
        finally:
            Building.observations = obs_fix._patched
        same_reward, same_daily = rews2 == rews, S.daily(env2) == S.daily(env)
        if not (same_reward and same_daily):
            fails.append(f"physics/reward changed by the correction: reward {same_reward}, daily {same_daily}")
        out["settings"][name] = {"per_key": res, "fails": fails, "same_reward_without_fix": same_reward,
                                 "same_daily_without_fix": same_daily}
        print(name, "fails:", fails or "none", "| corrected, placeholder seen:",
              sorted(k for k, e in res.items() if e["corrected"] and e["placeholder_seen"]),
              "| corrected, no placeholder in this run:",
              sorted(k for k, e in res.items() if e["corrected"] and not e["placeholder_seen"]), flush=True)
        ok &= not fails
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
