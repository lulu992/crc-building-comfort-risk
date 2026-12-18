"""Closed-loop thermostat = the comfort-safe fallback the conformal layer defers toward.

CityLearn 2023 uses an LSTM building-temperature model: the `cooling_device` action is the
fraction [0,1] of heat-pump nominal power. Saturating it (1.0) overcools (temp crashes below
band -> cold discomfort); zero undercools (temp climbs -> hot discomfort). A comfort-safe
policy must MODULATE cooling on temperature feedback to hold indoor temp within setpoint +/- band.
Storage actions are left idle (0) so the fallback only guarantees comfort, not savings.
"""
from __future__ import annotations

import numpy as np


def thermostat_policy(env, kp: float = 0.5, c0: float = 0.35):
    """Proportional thermostat on cooling_device. cool = clip(kp*(T - setpoint) + c0, 0, 1).

    At T==setpoint it holds a baseline c0; it ramps cooling up as the room warms past the
    setpoint and eases off (toward 0) as it cools below, keeping T near the band.
    """
    def cur(b, arr_name):
        arr = np.asarray(getattr(b, arr_name), dtype=float)
        t = min(int(getattr(env, "time_step", len(arr) - 1)), len(arr) - 1)
        return float(arr[t])

    def predict(obs):
        actions = []
        for b in env.buildings:
            T = cur(b, "indoor_dry_bulb_temperature")
            sp = cur(b, "indoor_dry_bulb_temperature_cooling_set_point")
            cool = float(np.clip(kp * (T - sp) + c0, 0.0, 1.0))
            actions.append([0.0, 0.0, cool])
        return actions

    return predict


def _cur(env, b, name):
    arr = np.asarray(getattr(b, name), dtype=float)
    t = min(int(getattr(env, "time_step", len(arr) - 1)), len(arr) - 1)
    return float(arr[t])


def demand_follow_policy(env, gain: float = 1.0):
    """Physics-based comfort fallback: set cooling_device to the power fraction that meets
    the current cooling demand, i.e. a = gain * cooling_demand / (nominal_power * COP).
    This precisely serves the thermal load, holding indoor temp near the setpoint band."""
    def predict(obs):
        actions = []
        for b in env.buildings:
            demand = _cur(env, b, "cooling_demand")
            nominal = float(getattr(b.cooling_device, "nominal_power", 1.0))
            try:
                cop = _cur(env, b, "cooling_device_cop")
            except Exception:
                cop = 3.0
            denom = max(nominal * cop, 1e-6)
            a = float(np.clip(gain * demand / denom, 0.0, 1.0))
            actions.append([0.0, 0.0, a])
        return actions
    return predict


def constant_policy(cool: float):
    """Constant cooling_device action (storage idle)."""
    def predict(obs):
        return [[0.0, 0.0, float(cool)] for _ in obs]
    return predict
