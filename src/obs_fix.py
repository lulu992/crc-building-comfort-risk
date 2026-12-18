"""Observation correction for CityLearn v2.5.0 (second revision, option B).

In CityLearn v2.5.0, `CityLearnEnv.step` computes the reward from the buildings' observations at time step t (the hour
just simulated), then advances time, and returns the agent observations read at the NEW time step t + 1. For quantities
that the simulation writes during a step (indoor temperature, storage state of charge, delivered energy, electricity
consumption), index t + 1 has not been simulated yet, so the agent receives a placeholder: the dataset's uncontrolled
value or zero (experiments/rev2_check_obs_timing.py). The controller therefore never observes the state it produced.

`enable()` patches `citylearn.building.Building.observations` so that, for the AGENT observations only, every key in
CONTROLLED is read at the last simulated time step (t - 1 relative to the building's current time step) instead of the
placeholder at t. All other keys (weather, forecasts, prices, schedules, set-points, non-shiftable load, solar generation
of the current hour) are unchanged. The reward path (`include_all=True`, CityLearnEnv.step) and the LSTM dynamics input
(`include_all=True`, LSTMDynamicsBuilding) are left untouched, so the reward and the simulated physics are identical to
the uncorrected environment. At the first time step of an episode nothing has been simulated yet and the observation is
returned unchanged. The two temperature deltas are taken entirely at t - 1, i.e. the realised indoor temperature of
the hour just simulated minus that hour's set-point.

On the first corrected observation of every building the patch checks that no other active observation is simulated
during a step (EV chargers, washing machines, charging constraints); if one is, it raises, because it would still be a
placeholder.

The patch is process-wide (class level), so it also applies to deep copies of an environment (realised-state twins).
`enabled()` tells whether it is active; scripts record it in their outputs.
"""
from __future__ import annotations

from citylearn.building import Building

# Keys whose value is written by the simulation during a step (checked empirically by
# experiments/rev2_obsfix_check.py: the uncorrected observation does not depend on the control, the realised value does).
CONTROLLED = (
    "indoor_dry_bulb_temperature",
    "indoor_dry_bulb_temperature_cooling_delta",
    "indoor_dry_bulb_temperature_heating_delta",
    "cooling_storage_soc", "heating_storage_soc", "dhw_storage_soc", "electrical_storage_soc",
    "cooling_demand", "heating_demand", "dhw_demand",
    "net_electricity_consumption",
    "cooling_electricity_consumption", "heating_electricity_consumption", "dhw_electricity_consumption",
    "cooling_storage_electricity_consumption", "heating_storage_electricity_consumption",
    "dhw_storage_electricity_consumption", "electrical_storage_electricity_consumption",
)

# Simulated during a step but not covered by the correction: refuse to run if any is an active observation.
UNCOVERED_SIMULATED = ("washing_machine_electricity_consumption", "electric_vehicles_chargers_dict",
                       "washing_machines_dict", "charging_building_headroom_kw")

_ORIG = Building.observations
_STATE = {"enabled": False, "keys": ()}
_CHECKED = set()


def _check_coverage(b):
    active = set(b.active_observations)
    bad = sorted(k for k in active if k in UNCOVERED_SIMULATED or k.startswith("charging_")
                 or k.startswith("electric_vehicle") or k.startswith("washing_machine"))
    if bad:
        raise RuntimeError(f"{b.name}: active simulated observations not covered by obs_fix: {bad}")


def _patched(self, include_all=None, normalize=None, periodic_normalization=None, check_limits=None):
    obs = _ORIG(self, include_all=include_all, normalize=normalize, periodic_normalization=periodic_normalization,
                check_limits=check_limits)
    if include_all:
        return obs
    if id(self) not in _CHECKED:
        _check_coverage(self)
        _CHECKED.add(id(self))
    if self.time_step == 0:
        return obs
    keys = [k for k in _STATE["keys"] if k in obs]
    if not keys:
        return obs
    t = self.time_step
    self.time_step = t - 1
    try:
        prev = _ORIG(self, include_all=include_all, normalize=normalize, periodic_normalization=periodic_normalization,
                     check_limits=False)
    finally:
        self.time_step = t
    if self.time_step != t:
        raise RuntimeError("time step not restored")
    for k in keys:
        obs[k] = prev[k]
    return obs


def enable(keys=CONTROLLED):
    """Activate the correction for `keys` (default CONTROLLED). Idempotent; raises if called with different keys."""
    keys = tuple(keys)
    if _STATE["enabled"]:
        if keys != _STATE["keys"]:
            raise RuntimeError("obs_fix already enabled with other keys")
        return keys
    unknown = set(keys) - set(CONTROLLED)
    if unknown:
        raise ValueError(f"not a controlled observation: {unknown}")
    _STATE.update(enabled=True, keys=keys)
    Building.observations = _patched
    return keys


def enabled():
    return dict(_STATE)
