"""Setting T: the v2 rolling protocol (rolling_eval.py, setting M) on a second, independent CityLearn dataset,
tx_travis_county_neighborhood (CityLearn 2.5.0; ResStock single-family houses, Travis County, Texas).
The planned design is in docs/PLAN_T_texas.md; it was committed before any run.

Differences from M, all forced by the dataset and fixed before any run:
  * One HVAC action, cooling_or_heating_device in [-1, 1]. CityLearn 2.5.0 (building.py, apply_actions):
        cooling_device_action = abs(min(a, 0.0)); heating_device_action = abs(max(a, 0.0))
    i.e. a < 0 cools. Every controller here works in the summer half only: the upper bound of that action is set to
    0 in each building's action space (so SAC's squashed output and its exploration live in [-1, 0]), the anchor
    and the rule-based baseline send -cooling_fraction.
  * The dataset has no electricity-price (or carbon) file, so CityLearn prices every hour at 0. The cost used for
    savings is therefore grid-import energy (net consumption clipped at 0, kWh), i.e. a flat tariff; the reference
    is the same quantity for CityLearn's no-control building (ideal load, no storage), exactly as in M.
  * Devices are autosized by CityLearn. Autosizing uses the simulation window, so the simulation window is the
    whole year (8760 h) and only the EPISODE is restricted to June (training) or July-August (evaluation); the
    equipment is then identical in every environment. Device random seeds come from the dataset's own random_seed
    (CityLearn 2.5.0 ignores the env seed for them), so they do not change across our seeds either.
  * CityLearn's BasicRBC maps cooling_or_heating_device to HEATING at night (it was written for the heating
    season), which makes no sense in July. The rule-based baseline is BasicRBC's own cooling_device hour map
    (0.8 of nominal power 09-21 h, 0.4 otherwise) sent as negative cooling_or_heating_device, plus BasicRBC's
    storage map: i.e. the controller M's BasicRBC would be on a cooling-only building.

Run: python experiments/rolling_eval_tx.py --seed 0 --output_dir results_tx
     (smoke: --train_episodes 1 --days 3)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from citylearn_env import rollout  # noqa: E402
from citylearn.citylearn import CityLearnEnv  # noqa: E402
from citylearn.agents.rbc import HourRBC  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from rolling_eval import COMFORT_WEIGHTED_REWARD, GRID_REWARD, git_commit, kpis  # noqa: E402

TX = "tx_travis_county_neighborhood"
CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")
HVAC = "cooling_or_heating_device"
# hours of the (non-leap) calendar year in the data files: June = days 151..180, July-August = days 181..242
JUNE = (3624, 4344)
JULAUG = (4344, 5832)
ANCHOR_GAINS = (0.8, 0.9, 1.0, 1.1, 1.2)
# Evaluation episodes start one day early (June 30) and that lead-in day is simulated but not recorded. Reason (smoke
# test, before any full run): CityLearn 2.5.0 books the ideal load of the first episode step at reset() and books it
# again when the first action is applied, so the first step only has nominal_power - load/COP of heat-pump capacity;
# building ...224341 has a 15.5 kWh ideal cooling load at 00:00 on July 1 and fails the device-capacity assertion.
# With the lead-in no selected building violates 2*load/COP <= nominal at the first step (checked for all 20), and the
# LSTM warm-up hours (ideal load, lookback 13) fall on the lead-in day instead of on July 1.
LEAD_IN = 24
BUILDINGS_FILE = os.path.join(os.path.dirname(__file__), "..", "configs", "tx_buildings.json")


def load_buildings(n=None):
    sel = json.load(open(BUILDINGS_FILE))
    names = sel["selected"]
    return names if n is None else names[:n]


def make_env(buildings, period, seed, reward=None, reward_attributes=None):
    """Full-year simulation window (autosizing), one fixed episode = hours [start, end)."""
    start, end = period
    path = os.path.join(CACHE, TX, "schema.json")
    d = json.load(open(path))
    d["root_directory"] = os.path.dirname(path)
    d["central_agent"] = False
    d["simulation_start_time_step"] = 0
    d["simulation_end_time_step"] = 8759
    d["episode_time_steps"] = [[int(start), int(end) - 1]]
    d["rolling_episode_split"] = False
    d["random_episode_split"] = False
    for name, b in d["buildings"].items():
        b["include"] = name in buildings
    if reward is not None:
        d["reward_function"] = {"type": reward, "attributes": dict(reward_attributes or {})}
    env = CityLearnEnv(d, central_agent=False, random_seed=seed)
    for b in env.buildings:
        i = b.active_actions.index(HVAC)
        lo = np.asarray(b.action_space.low, dtype=np.float32).copy()
        hi = np.asarray(b.action_space.high, dtype=np.float32).copy()
        hi[i] = 0.0  # summer: no heating
        b.action_space = spaces.Box(low=lo, high=hi, dtype=np.float32)
    return env


def make_eval_env(buildings, period, seed, **kw):
    """Evaluation environment: episode = [start - LEAD_IN, end); daily() drops the lead-in day."""
    return make_env(buildings, (period[0] - LEAD_IN, period[1]), seed, **kw)


def lead_in_hours(env):
    return LEAD_IN if env.episode_tracker.episode_start_time_step == JULAUG[0] - LEAD_IN else 0


def hvac_index(env):
    return [b.active_actions.index(HVAC) for b in env.buildings]


def _cur(env, arr):
    arr = np.asarray(arr, dtype=float)
    return float(arr[min(int(env.time_step), len(arr) - 1)])


def anchor_fn(env, gain):
    """Demand-follow anchor (as comfort_fallback.demand_follow_policy): cooling fraction
    gain * ideal cooling load / (nominal power * COP), sent as a negative HVAC action; storage idle."""
    idx = hvac_index(env)

    def f(obs):
        out = []
        for b, i in zip(env.buildings, idx):
            demand = _cur(env, b.cooling_demand)
            cop = _cur(env, b.cooling_device_cop)
            denom = max(float(b.cooling_device.nominal_power) * cop, 1e-6)
            a = [0.0] * len(b.active_actions)
            a[i] = -float(np.clip(gain * demand / denom, 0.0, 1.0))
            out.append(a)
        return out
    return f


def blend_fn(agent, env, lam, gain):
    fb = anchor_fn(env, gain)

    def f(obs):
        a_r = fb(obs)
        if lam >= 1.0:
            return a_r
        a_s = agent.predict(obs, deterministic=True)
        return [((1.0 - lam) * np.asarray(s) + lam * np.asarray(r)).tolist() for s, r in zip(a_s, a_r)]
    return f


def shield_fn(agent, env, gain):
    fb = anchor_fn(env, gain)
    idx = hvac_index(env)

    def f(obs):
        a_sac = agent.predict(obs, deterministic=True)
        a_safe = fb(obs)
        out = []
        for bi, (b, i) in enumerate(zip(env.buildings, idx)):
            a = list(np.asarray(a_sac[bi], dtype=float))
            if _cur(env, b.indoor_dry_bulb_temperature) > _cur(env, b.indoor_dry_bulb_temperature_cooling_set_point):
                a[i] = float(a_safe[bi][i])
            out.append(a)
        return out
    return f


def rbc_summer(env):
    storage, cool = {}, {}
    for hour in range(1, 25):
        storage[hour] = -0.08 if 9 <= hour <= 21 else 0.091
        cool[hour] = -(0.8 if 9 <= hour <= 21 else 0.4)
    names = sorted({a for b in env.buildings for a in b.active_actions})
    amap = {n: (cool if n == HVAC else storage) for n in names}
    return HourRBC(env, action_map=amap).predict


def daily(env, reference=False):
    """As rolling_eval.daily, but cost = grid-import energy (no price signal in this dataset)."""
    out = {}
    n_t = env.time_steps
    h0 = lead_in_hours(env)
    for b in env.buildings:
        sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, dtype=float)[h0:n_t]
        occ = np.asarray(b.occupant_count, dtype=float)[h0:n_t] > 0
        band = np.asarray(b.comfort_band, dtype=float).reshape(-1)
        band = band[h0:n_t] if band.size >= n_t else np.full(n_t - h0, float(band[0]))
        T = np.asarray(b.indoor_dry_bulb_temperature_without_partial_load if reference else b.indoor_dry_bulb_temperature,
                       dtype=float)[h0:n_t]
        n = min(len(T), len(sp), len(occ))
        viol = np.abs(T[:n] - sp[:n]) > band[:n]
        rec = {"occ": [], "viol_occ": []}
        if not reference:
            c = np.clip(np.asarray(b.net_electricity_consumption, dtype=float)[h0:h0 + n], 0, None)
            c0 = np.clip(np.asarray(b.net_electricity_consumption_without_storage_and_partial_load, dtype=float)[h0:h0 + n],
                         0, None)
            rec["cost"], rec["cost_ref"] = [], []
        for d in range(n // 24):
            s = slice(24 * d, 24 * (d + 1))
            rec["occ"].append(int(occ[s].sum()))
            rec["viol_occ"].append(int((viol[s] & occ[s]).sum()))
            if not reference:
                rec["cost"].append(float(c[s].sum()))
                rec["cost_ref"].append(float(c0[s].sum()))
        out[b.name] = rec
    return out


def record(env, t0):
    return {"daily": daily(env), "kpis": kpis(env), "seconds": time.time() - t0}


def env_facts(env):
    """Sanity facts written into every result file (checked by hand after the smoke test)."""
    f = {}
    for b in env.buildings:
        m = np.asarray(b.energy_simulation.month, dtype=int)
        f[b.name] = {"cooling_nominal_power": float(b.cooling_device.nominal_power),
                     "heating_nominal_power": float(b.heating_device.nominal_power),
                     "battery_capacity": float(b.electrical_storage.capacity),
                     "pv_nominal_power": float(b.pv.nominal_power) if b.pv is not None else 0.0,
                     "action_space_low": [float(x) for x in b.action_space.low],
                     "action_space_high": [float(x) for x in b.action_space.high],
                     "active_actions": list(b.active_actions),
                     "first_last_month": [int(m[0]), int(m[-1])], "n_steps": int(len(m)),
                     "comfort_band_values": sorted({float(x) for x in np.asarray(b.energy_simulation.comfort_band).ravel()})[:5]}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_episodes", type=int, default=25)
    ap.add_argument("--n_lambda", type=int, default=11)
    ap.add_argument("--n_buildings", type=int, default=None)
    ap.add_argument("--days", type=int, default=None, help="smoke test: truncate both periods to this many days")
    ap.add_argument("--output_dir", default="results_tx")
    args = ap.parse_args()

    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    blds = load_buildings(args.n_buildings)
    train, ev = JUNE, JULAUG
    if args.days:
        train, ev = (JUNE[0], JUNE[0] + 24 * args.days), (JULAUG[0], JULAUG[0] + 24 * args.days)
    lambdas = np.linspace(0.0, 1.0, args.n_lambda).tolist()
    rec = {"setting": "T", "dataset": TX, "buildings": blds, "seed": args.seed, "train": list(train),
           "eval": {"E": list(ev)}, "train_episodes": args.train_episodes, "lambda_grid": lambdas,
           "anchor_gains": list(ANCHOR_GAINS), "eval_lead_in_hours": LEAD_IN, "cost_unit": "kWh grid import (dataset has no price signal)",
           "git_commit": git_commit(), "runs": {}, "reference": {}}
    t_all = time.time()

    env0 = make_env(blds, train, args.seed)
    env0.reset()
    rec["env_facts_train"] = env_facts(env0)
    t0 = time.time()
    sac = SAC(make_env(blds, train, args.seed, reward=GRID_REWARD))
    sac.learn(episodes=args.train_episodes)
    rec["train_seconds_sac"] = time.time() - t0
    print(f"[T seed{args.seed}] grid SAC trained in {rec['train_seconds_sac']:.0f}s", flush=True)
    t0 = time.time()
    cws = SAC(make_env(blds, train, args.seed, reward=COMFORT_WEIGHTED_REWARD))
    cws.learn(episodes=args.train_episodes)
    rec["train_seconds_comfort_weighted"] = time.time() - t0
    print(f"[T seed{args.seed}] comfort-weighted SAC trained in {rec['train_seconds_comfort_weighted']:.0f}s", flush=True)

    # anchor gain chosen on the TRAINING period only (lowest occupied-hour violation rate), as for M
    train_viol = {}
    for g in ANCHOR_GAINS:
        env = make_env(blds, train, args.seed)
        rollout(env, anchor_fn(env, g))
        dd = daily(env)
        train_viol[str(g)] = sum(sum(v["viol_occ"]) for v in dd.values()) / max(1, sum(sum(v["occ"]) for v in dd.values()))
    gain = float(min(ANCHOR_GAINS, key=lambda g: train_viol[str(g)]))
    rec["anchor_gain"] = gain
    rec["anchor_train_violation"] = train_viol

    runs = {}
    env = None
    for k, lam in enumerate(lambdas):
        t0 = time.time()
        env = make_eval_env(blds, ev, args.seed)
        rollout(env, blend_fn(sac, env, lam, gain))
        runs[f"lam{k}"] = record(env, t0)
        if k == 0:
            rec["env_facts_eval"] = env_facts(env)
    rec["reference"]["E"] = daily(env, reference=True)
    for g in ANCHOR_GAINS:
        if g == gain:
            continue
        t0 = time.time()
        env = make_eval_env(blds, ev, args.seed)
        rollout(env, anchor_fn(env, g))
        runs[f"anchor_g{g}"] = record(env, t0)
    for name, fn in (("basic_rbc", rbc_summer),
                     ("comfort_weighted_sac", lambda e: (lambda o: cws.predict(o, deterministic=True))),
                     ("shielded_sac", lambda e: shield_fn(sac, e, gain))):
        t0 = time.time()
        env = make_eval_env(blds, ev, args.seed)
        rollout(env, fn(env))
        runs[name] = record(env, t0)
    rec["runs"]["E"] = runs
    rec["wall_seconds"] = time.time() - t_all
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"rolling_T_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump(rec, f)
    print("SAVED", path, f"wall {rec['wall_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
