"""Building blocks for the first-revision experiments (Electronics Letters ELL-2026-10-0563, reviewers 1-3).

  PriceCostReward        SAC reward equal to the evaluation cost: -max(net consumption, 0) * price per building-hour
                         (setting M); setting T has no price signal and uses -max(net consumption, 0), its cost metric.
  DemandInformedSAC      SAC whose observation is extended by the anchor's cooling signal, so a learned baseline has the
                         same cooling-load information as the demand-following anchor.
  DemandEstimator        ridge regression of the ideal cooling load on weather, calendar and occupancy, fitted on the
                         training month only; replaces the ideal load inside the anchor.
  ArxTwin                per-building ARX model of the indoor temperature identified on training-month excitation
                         rollouts of the plant; used as an independently specified calibration twin.
  save_agent/load_agent  persist a trained SAC (policy weights, observation encoders and normalisation).

No silent fallbacks: missing keys, shape mismatches and failed checks raise.
"""
from __future__ import annotations

import pickle
import types
from typing import Any, Callable, List, Mapping, Union

import numpy as np
import torch
from citylearn.agents.sac import SAC
from citylearn.reward_function import RewardFunction


# --------------------------------------------------------------------------------------------------------------------
# reward equal to the evaluation cost
# --------------------------------------------------------------------------------------------------------------------
class PriceCostReward(RewardFunction):
    """r_b = -max(e_b, 0) * p, with e_b the net electricity consumption of building b in the hour and p the electricity
    price (attribute use_price=True, setting M), or r_b = -max(e_b, 0) (use_price=False, setting T). This is the hourly
    quantity whose sum is the evaluation cost of the Letter (clipped hourly cost in M, grid import in T)."""

    def __init__(self, env_metadata: Mapping[str, Any], use_price: bool = True, **kwargs):
        super().__init__(env_metadata, **kwargs)
        self.use_price = bool(use_price)

    def calculate(self, observations: List[Mapping[str, Union[int, float]]]) -> List[float]:
        out = []
        for o in observations:
            e = max(float(o["net_electricity_consumption"]), 0.0)
            out.append(-e * float(o["electricity_pricing"]) if self.use_price else -e)
        return out


# --------------------------------------------------------------------------------------------------------------------
# cooling signal of the anchor (gain 1): fraction of nominal heat-pump power that meets the cooling load
# --------------------------------------------------------------------------------------------------------------------
def _at(env, arr) -> float:
    a = np.asarray(arr, dtype=float)
    t = int(env.time_step)
    if t >= len(a):
        raise IndexError(f"time step {t} outside array of length {len(a)}")
    return float(a[t])


def ideal_demand(env, bi: int) -> float:
    """Ideal cooling load of building bi at the current step, as the original anchor reads it."""
    b = env.buildings[bi]
    return float(np.asarray(b.cooling_demand, dtype=float)[min(int(env.time_step), len(b.cooling_demand) - 1)])


def cooling_fraction(env, bi: int, demand: float, gain: float) -> float:
    b = env.buildings[bi]
    cop = _at(env, b.cooling_device_cop)
    denom = max(float(b.cooling_device.nominal_power) * cop, 1e-6)
    return float(np.clip(gain * demand / denom, 0.0, 1.0))


# --------------------------------------------------------------------------------------------------------------------
# SAC with the anchor's cooling signal as an extra observation
# --------------------------------------------------------------------------------------------------------------------
class DemandInformedSAC(SAC):
    """The extra observation of building b at step t is cooling_fraction(env, b, ideal load, gain=1), i.e. exactly the
    information the anchor uses. `feature_env` is the environment whose current step defines the feature; it is the
    training environment during learn() and must be set to the deployment environment before predict()."""

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self.feature_env = env
        self._last_feature = None
        self.set_networks(internal_observation_count=1)

    def _feature(self) -> List[float]:
        e = self.feature_env
        return [cooling_fraction(e, i, ideal_demand(e, i), 1.0) for i in range(len(e.buildings))]

    def get_encoded_observations(self, index: int, observations: List[float]):
        o = list(observations)
        base = super().get_encoded_observations(index, o[:-1])
        return np.append(base, float(o[-1]))

    def predict(self, observations, deterministic=None):
        f = self._feature()
        self._last_feature = f
        aug = [list(o) + [fi] for o, fi in zip(observations, f)]
        return super().predict(aug, deterministic=deterministic)

    def update(self, observations, actions, reward, next_observations, terminated, truncated):
        if self._last_feature is None:
            raise RuntimeError("update() before predict()")
        f_next = self._feature()
        o_aug = [list(o) + [fi] for o, fi in zip(observations, self._last_feature)]
        n_aug = [list(o) + [fi] for o, fi in zip(next_observations, f_next)]
        return super().update(o_aug, actions, reward, n_aug, terminated, truncated)


# --------------------------------------------------------------------------------------------------------------------
# persistence of trained agents
# --------------------------------------------------------------------------------------------------------------------
STATE_KEYS = ("norm_mean", "norm_std", "r_norm_mean", "r_norm_std", "normalized", "encoders")


def save_agent(agent: SAC, path: str, meta: dict):
    state = {k: getattr(agent, k) for k in STATE_KEYS}
    state["policy"] = [p.state_dict() for p in agent.policy_net]
    state["class"] = type(agent).__name__
    state["meta"] = meta
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_agent(path: str, env) -> SAC:
    with open(path, "rb") as f:
        state = pickle.load(f)
    cls = {"SAC": SAC, "DemandInformedSAC": DemandInformedSAC}[state["class"]]
    agent = cls(env)
    for k in STATE_KEYS:
        setattr(agent, k, state[k])
    if len(state["policy"]) != len(agent.policy_net):
        raise ValueError(f"{path}: {len(state['policy'])} policies for {len(agent.policy_net)} buildings")
    for p, sd in zip(agent.policy_net, state["policy"]):
        p.load_state_dict(sd)
    if not all(agent.normalized):
        raise ValueError(f"{path}: agent was never normalised (training too short?)")
    agent.loaded_meta = state["meta"]
    return agent


# --------------------------------------------------------------------------------------------------------------------
# estimated cooling load
# --------------------------------------------------------------------------------------------------------------------
def _series(b, name: str) -> np.ndarray:
    if name in ("outdoor_dry_bulb_temperature", "outdoor_relative_humidity", "diffuse_solar_irradiance",
                "direct_solar_irradiance"):
        return np.asarray(getattr(b.weather, name), dtype=float)
    return np.asarray(getattr(b.energy_simulation, name), dtype=float)


def demand_features(b, n: int) -> np.ndarray:
    """Exogenous features an operator has at hour t without a building simulation: outdoor temperature and humidity,
    solar irradiance, hour of day, day type, occupant count and cooling set-point, plus 3-h and 24-h means of the
    outdoor temperature (thermal mass). Rows t = 0..n-1 of the episode."""
    To = _series(b, "outdoor_dry_bulb_temperature")[:n]
    rh = _series(b, "outdoor_relative_humidity")[:n]
    sd = _series(b, "direct_solar_irradiance")[:n]
    sf = _series(b, "diffuse_solar_irradiance")[:n]
    hour = _series(b, "hour")[:n].astype(int) % 24
    occ = _series(b, "occupant_count")[:n]
    sp = _series(b, "indoor_dry_bulb_temperature_cooling_set_point")[:n]
    dt = _series(b, "day_type")[:n]
    for name, x in (("To", To), ("rh", rh), ("sd", sd), ("sf", sf), ("hour", hour), ("occ", occ), ("sp", sp),
                    ("dt", dt)):
        if len(x) != n:
            raise ValueError(f"{b.name}: feature {name} has {len(x)} rows, expected {n}")
    def trailing_mean(x, w):
        c = np.cumsum(np.r_[np.full(w - 1, x[0]), x])
        return (c[w - 1:] - np.r_[0.0, c[:-w]]) / w
    To3, To24 = trailing_mean(To, 3), trailing_mean(To, 24)
    H = np.eye(24)[hour]
    weekend = (dt >= 6).astype(float)
    cols = [np.ones(n), To, To ** 2, rh, sd, sf, occ, sp, To - sp, To3, To24, weekend]
    X = np.column_stack(cols + [H[:, 1:], H[:, 1:] * To[:, None]])
    return X


class DemandEstimator:
    """Per-building ridge regression of the ideal cooling load (cooling_demand_without_control) on demand_features,
    fitted on the hours of the training environment only."""

    def __init__(self, ridge: float = 1e-2):
        self.ridge = float(ridge)
        self.coef: dict[str, np.ndarray] = {}
        self.mu: dict[str, np.ndarray] = {}
        self.sd: dict[str, np.ndarray] = {}
        self.fit_report: dict[str, dict] = {}

    def fit(self, env_train):
        n = env_train.time_steps
        for b in env_train.buildings:
            X = demand_features(b, n)
            y = _series(b, "cooling_demand_without_control")[:n]
            mu, sd = X.mean(0), X.std(0)
            sd[sd < 1e-9] = 1.0
            mu[0], sd[0] = 0.0, 1.0
            Z = (X - mu) / sd
            A = Z.T @ Z + self.ridge * n * np.eye(Z.shape[1])
            A[0, 0] -= self.ridge * n
            w = np.linalg.solve(A, Z.T @ y)
            yhat = np.clip(Z @ w, 0.0, None)
            self.coef[b.name], self.mu[b.name], self.sd[b.name] = w, mu, sd
            self.fit_report[b.name] = _fit_stats(y, yhat)
        return self

    def predict_env(self, env) -> dict[str, np.ndarray]:
        n = env.time_steps
        out = {}
        for b in env.buildings:
            if b.name not in self.coef:
                raise KeyError(f"no demand model for building {b.name}")
            Z = (demand_features(b, n) - self.mu[b.name]) / self.sd[b.name]
            out[b.name] = np.clip(Z @ self.coef[b.name], 0.0, None)
        return out

    def report_env(self, env, h0: int = 0) -> dict[str, dict]:
        pred = self.predict_env(env)
        n = env.time_steps
        rep = {}
        for b in env.buildings:
            y = _series(b, "cooling_demand_without_control")[:n]
            rep[b.name] = _fit_stats(y[h0:], pred[b.name][h0:])
        return rep


def _fit_stats(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = float(((y - y.mean()) ** 2).sum())
    return {"n": int(len(y)), "r2": float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else None,
            "nmae": float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9)),
            "bias": float((yhat.sum() - y.sum()) / max(y.sum(), 1e-9))}


def anchor_policy(env, gain: float, demand: Callable[[Any, int], float], layout: str) -> Callable:
    """Demand-following anchor with an arbitrary cooling-load source demand(env, bi). layout 'M': action
    [dhw, battery, cooling]; layout 'T': HVAC action negative (cooling) at the HVAC index, all else 0."""
    if layout == "M":
        def f(obs):
            return [[0.0, 0.0, cooling_fraction(env, i, demand(env, i), gain)] for i in range(len(env.buildings))]
        return f
    if layout == "T":
        idx = [b.active_actions.index("cooling_or_heating_device") for b in env.buildings]

        def f(obs):
            out = []
            for i, (b, j) in enumerate(zip(env.buildings, idx)):
                a = [0.0] * len(b.active_actions)
                a[j] = -cooling_fraction(env, i, demand(env, i), gain)
                out.append(a)
            return out
        return f
    raise ValueError(layout)


def estimated_demand_source(estimator: DemandEstimator, env, scale: float = 1.0) -> Callable[[Any, int], float]:
    """demand(env, bi) reading the estimator's precomputed prediction for this episode (exogenous features only, so it
    does not depend on the control and holds for copies of env as well)."""
    pred = estimator.predict_env(env)
    names = [b.name for b in env.buildings]
    table = np.stack([pred[n] for n in names]) * float(scale)

    def demand(e, bi):
        t = int(e.time_step)
        return float(table[bi, min(t, table.shape[1] - 1)])
    return demand


# --------------------------------------------------------------------------------------------------------------------
# ARX twin of the indoor temperature
# --------------------------------------------------------------------------------------------------------------------
ARX_NAMES = ("T_prev", "To", "To_minus_Tprev", "sd", "sf", "occ", "Q", "Q_prev", "sin_h", "cos_h", "const")


def _arx_row(T_prev, To, sd, sf, occ, Q, Q_prev, hour):
    T_prev, To, sd, sf, occ, Q, Q_prev, hour = (np.asarray(v, float) for v in (T_prev, To, sd, sf, occ, Q, Q_prev, hour))
    w = 2 * np.pi * (hour % 24) / 24
    return np.column_stack([T_prev, To, To - T_prev, sd, sf, occ, Q, Q_prev, np.sin(w), np.cos(w),
                            np.ones_like(T_prev)])


def arx_dataset(b, t0: int, t1: int):
    """Regression rows for steps t in [t0, t1) of a completed rollout of the plant building b: target T_t - T_{t-1}."""
    T = _series(b, "indoor_dry_bulb_temperature")
    Q = _series(b, "cooling_demand")             # after control: cooling energy delivered in each hour
    To = _series(b, "outdoor_dry_bulb_temperature")
    sd, sf = _series(b, "direct_solar_irradiance"), _series(b, "diffuse_solar_irradiance")
    occ, hour = _series(b, "occupant_count"), _series(b, "hour")
    t = np.arange(max(t0, 1), t1)
    X = _arx_row(T[t - 1], To[t], sd[t], sf[t], occ[t], Q[t], Q[t - 1], hour[t])
    return X, T[t] - T[t - 1]


class ArxTwin:
    def __init__(self, ridge: float = 1e-3):
        self.ridge = float(ridge)
        self.theta: dict[str, np.ndarray] = {}
        self.report: dict[str, dict] = {}

    def fit(self, rows: dict[str, list]):
        for name, parts in rows.items():
            X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
            sd = X.std(0); sd[sd < 1e-9] = 1.0; sd[-1] = 1.0
            Z = X / sd
            A = Z.T @ Z + self.ridge * len(y) * np.eye(Z.shape[1]); A[-1, -1] -= self.ridge * len(y)
            w = np.linalg.solve(A, Z.T @ y) / sd
            self.theta[name] = w
            self.report[name] = {"n": int(len(y)), "one_step_rmse": float(np.sqrt(np.mean((X @ w - y) ** 2)))}
        return self

    def free_run(self, b, t0: int, t1: int) -> np.ndarray:
        """Simulate T over [t0, t1) of a completed plant rollout from the plant's T_{t0-1}, with the plant's delivered
        cooling as input (open-loop check of the twin)."""
        w = self.theta[b.name]
        T = _series(b, "indoor_dry_bulb_temperature"); Q = _series(b, "cooling_demand")
        To = _series(b, "outdoor_dry_bulb_temperature")
        sd, sf = _series(b, "direct_solar_irradiance"), _series(b, "diffuse_solar_irradiance")
        occ, hour = _series(b, "occupant_count"), _series(b, "hour")
        out = np.empty(t1 - t0); prev = T[t0 - 1]
        for k, t in enumerate(range(t0, t1)):
            x = _arx_row([prev], [To[t]], [sd[t]], [sf[t]], [occ[t]], [Q[t]], [Q[t - 1]], [hour[t]])[0]
            prev = prev + float(x @ w); out[k] = prev
        return out

    def install(self, env):
        """Replace the LSTM temperature update of every building of env (a deep copy of the plant) by the ARX model."""
        for b in env.buildings:
            if b.name not in self.theta:
                raise KeyError(f"no ARX model for building {b.name}")
            w = self.theta[b.name]

            def update(self_b, w=w):
                t = int(self_b.time_step)
                es, we = self_b.energy_simulation, self_b.weather
                T = es.indoor_dry_bulb_temperature
                x = _arx_row([T[t - 1]], [we.outdoor_dry_bulb_temperature[t]], [we.direct_solar_irradiance[t]],
                             [we.diffuse_solar_irradiance[t]], [es.occupant_count[t]], [es.cooling_demand[t]],
                             [es.cooling_demand[t - 1]], [es.hour[t]])[0]
                T[t] = float(T[t - 1] + x @ w)
            b.update_indoor_dry_bulb_temperature = types.MethodType(update, b)
        return env


def detach_dynamics(env):
    """Detach the LSTM hidden states of every building from the autograd graph so that env can be deep-copied.
    CityLearn reads only `.data` of these tensors in the next step, so the simulation is unchanged."""
    for b in env.buildings:
        d = getattr(b, "dynamics", None)
        hs = getattr(d, "_hidden_state", None)
        if hs is not None:
            d._hidden_state = tuple(h.detach() for h in hs)
    return env


def perturb_state(env, rng: np.random.Generator, temp_sd: float, soc_sd: float):
    """State-estimation error: offset the twin's current indoor temperature (deg C) and the state of charge of every
    storage device (fraction of capacity) by Gaussian noise. Only meaningful for an ARX twin, which reads the
    temperature array; returns the offsets applied."""
    # At the start of step t the last simulated values are those of hour t - 1 (step t overwrites hour t).
    t = int(env.time_step)
    if t == 0:
        return [{"skipped": "snapshot at the episode start: no simulated state to perturb"}]
    applied = []
    for b in env.buildings:
        dT = float(rng.normal(0.0, temp_sd))
        b.energy_simulation.indoor_dry_bulb_temperature[t - 1] += dT
        dsoc = {}
        for name in ("electrical_storage", "dhw_storage", "cooling_storage"):
            st = getattr(b, name, None)
            if st is None or float(st.capacity) <= 1e-9:
                continue
            soc = st.soc
            d = float(rng.normal(0.0, soc_sd))
            soc[t - 1] = float(np.clip(soc[t - 1] + d, 0.0, 1.0)); dsoc[name] = d
        applied.append({"building": b.name, "dT": dT, "dsoc": dsoc})
    return applied
