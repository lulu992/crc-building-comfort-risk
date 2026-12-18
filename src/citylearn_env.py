"""CityLearn interaction helpers: build env, roll out an arbitrary per-step policy,
extract KPIs, and compute the realized per-household comfort-violation signal that our
conformal layer calibrates against.

Comfort violation (per building, per hour): |indoor_temp - cooling_setpoint| > comfort_band.
This mirrors CityLearn's own `discomfort_proportion` KPI but is recomputed step-wise so we
can aggregate it into (building x time-block) calibration units for conformal risk control.
"""
from __future__ import annotations

import numpy as np
from citylearn.citylearn import CityLearnEnv


import json
import os

_CACHE = os.path.expanduser("~/.cache/citylearn/v2.5.0/datasets")


def build_env(schema: str, seed: int | None = None, central_agent: bool = False,
              reward_function: str | None = None, stress: bool = False) -> CityLearnEnv:
    # stress=True builds a resource-constrained variant (no PV, tiny battery) so cooling must be
    # bought from the grid in real time -> savings and comfort become a genuine conflict, unlike
    # the base scenario where free solar + storage let a controller have both.
    # Load the LOCAL cached schema as a dict and pass the dict to CityLearn. This (a) avoids the
    # GitHub dataset-name API call (which rate-limits to 403 under many concurrent env builds),
    # and (b) lets us cleanly override the reward function class. We set root_directory to the
    # cached dataset folder so the building CSVs resolve.
    #
    # reward_function overrides the schema's default (phase_1 defaults to ComfortReward, which
    # makes SAC comfort-safe on its own). For a grid-operator MARL that ignores occupant comfort,
    # pass 'citylearn.reward_function.SolarPenaltyReward'. We must rewrite the schema's
    # reward_function block (type + empty attributes) because CityLearn's reward_function_kwargs
    # override is short-circuited by an `or` bug (empty {} falls back to the schema attributes).
    # NOTE: reward only changes the TRAINING objective; evaluate() KPIs are reward-independent.
    local = os.path.join(_CACHE, schema, "schema.json")
    kwargs = {"central_agent": central_agent}
    if seed is not None:
        kwargs["random_seed"] = seed
    if os.path.isfile(local):
        d = json.load(open(local))
        d["root_directory"] = os.path.dirname(local)
        if reward_function is not None:
            d["reward_function"] = {"type": reward_function, "attributes": {}}
        if stress:
            for _bn, _b in d["buildings"].items():
                if "pv" in _b:
                    _b["pv"]["attributes"]["nominal_power"] = 0.0
                if "electrical_storage" in _b:
                    _b["electrical_storage"]["attributes"]["capacity"] = 0.5
        return CityLearnEnv(d, **kwargs)
    # fallback: dataset not cached -> use the name (may hit GitHub)
    if reward_function is not None:
        kwargs["reward_function"] = reward_function
    return CityLearnEnv(schema, **kwargs)


def rollout(env: CityLearnEnv, predict_fn) -> CityLearnEnv:
    """Run one full episode. predict_fn(obs_list) -> action_list (list per building)."""
    obs, _ = env.reset()
    done = False
    while not done:
        actions = predict_fn(obs)
        obs, _, terminated, truncated, _ = env.step(actions)
        done = terminated or truncated
    return env


def building_violation_series(env: CityLearnEnv) -> dict[str, np.ndarray]:
    """Per-building hourly 0/1 comfort-violation series over the completed episode."""
    out = {}
    for i, b in enumerate(env.buildings):
        T = np.asarray(b.indoor_dry_bulb_temperature, dtype=float)
        sp = np.asarray(b.indoor_dry_bulb_temperature_cooling_set_point, dtype=float)
        band = float(np.asarray(b.comfort_band, dtype=float).reshape(-1)[0])
        n = min(len(T), len(sp))
        viol = (np.abs(T[:n] - sp[:n]) > band).astype(float)
        out[f"Building_{i + 1}"] = viol
    return out


def block_violation_rates(env: CityLearnEnv, n_blocks: int = 12) -> np.ndarray:
    """Aggregate hourly violations into (n_buildings, n_blocks) rates — the calibration
    units for conformal risk control (each (building, time-block) is one exchangeable unit)."""
    series = building_violation_series(env)
    rates = []
    for _, v in series.items():
        splits = np.array_split(v, n_blocks)
        rates.append([float(s.mean()) if len(s) else 0.0 for s in splits])
    return np.asarray(rates)  # (n_buildings, n_blocks)


def extract_kpis(env: CityLearnEnv) -> dict:
    """Return district-level KPIs (relative to baseline; lower is better) + per-building
    discomfort_proportion."""
    df = env.evaluate()
    want = ["cost_total", "carbon_emissions_total", "electricity_consumption_total",
            "ramping_average", "monthly_one_minus_load_factor_average", "discomfort_proportion"]
    d = df[(df["name"] == "District")] if "name" in df.columns else df
    kpis = {}
    for cf in want:
        row = d[d["cost_function"] == cf]
        kpis[cf] = float(row["value"].iloc[0]) if len(row) else float("nan")
    # per-building discomfort
    perb = {}
    bdf = df[df["cost_function"] == "discomfort_proportion"]
    for _, r in bdf.iterrows():
        if r.get("name") != "District":
            perb[str(r["name"])] = float(r["value"])
    kpis["discomfort_by_building"] = perb
    return kpis


def build_env_window(schema: str, seed: int | None = None, reward_function: str | None = None,
                     start: int | None = None, end: int | None = None,
                     obs_template: dict | None = None, reward_attributes: dict | None = None) -> CityLearnEnv:
    """Like build_env, but restricted to hours [start, end) of the dataset and optionally with
    the observation flags of another schema, so a policy trained on one dataset can be deployed
    on another with an identical observation vector."""
    local = os.path.join(_CACHE, schema, "schema.json")
    d = json.load(open(local))
    d["root_directory"] = os.path.dirname(local)
    if reward_function is not None:
        d["reward_function"] = {"type": reward_function, "attributes": dict(reward_attributes or {})}
    if start is not None:
        d["simulation_start_time_step"] = int(start)
    if end is not None:
        d["simulation_end_time_step"] = int(end) - 1
    if obs_template is not None:
        d["observations"] = json.loads(json.dumps(obs_template))
    kwargs = {"central_agent": False}
    if seed is not None:
        kwargs["random_seed"] = seed
    return CityLearnEnv(d, **kwargs)
