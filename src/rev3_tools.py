"""Building blocks for the third-round (minor revision) experiments of ELL-2026-10-0563.R2.

Reviewer 2: "the additional benefit attributed to learning remains uncertain because equivalent training conditions
were not applied to all controllers". In the submitted comparison the controllers differed in what they observed and
what they were trained on: the grid SAC observed CityLearn's placeholder indoor temperature (issue #165), had no
cooling-load signal and was trained on SolarPenaltyReward; the Lagrangian SACs observed the anchor's cooling signal and
were trained on SolarPenaltyReward plus a comfort term; the MPC used day-ahead persistence forecasts.

This module gives every learned controller of the equal-condition comparison the same information and the same
objective:

  EqualInfoSAC          SAC whose observation is CityLearn's (with the observation correction of src/obs_fix.py
                        enabled by the calling script), extended by the anchor's cooling signal at hour t and by
                        day-ahead persistence summaries of the exogenous inputs the MPC forecasts (outdoor temperature,
                        occupant count, base electrical load) and by the tariff, all available at the decision time.
  LagrangianCostReward  evaluation cost (rev1_tools.PriceCostReward) minus a per-building multiplier times the
                        occupied-hour comfort violation, multiplier updated by dual ascent after every episode
                        (as src/lagrangian_reward.py, but on the evaluation cost instead of SolarPenaltyReward).

No silent fallbacks: missing arrays and shape mismatches raise.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Union

import numpy as np
from citylearn.agents.sac import SAC
from citylearn.reward_function import RewardFunction

import rev1_tools as rt

# ----------------------------------------------------------------------------------------------------------------------
# extra observation of EqualInfoSAC
# ----------------------------------------------------------------------------------------------------------------------
FEATURES = ("cool_signal_t",
            "To_persist_mean_1_6", "To_persist_mean_1_24",
            "occ_persist_mean_1_6", "occ_persist_mean_1_24",
            "base_load_persist_mean_1_6", "base_load_persist_mean_1_24",
            "price_mean_1_6", "price_mean_1_24")
N_FEATURES = len(FEATURES)


def _a(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


class _Series:
    """Episode arrays of one building, read once per episode (the arrays do not depend on the control)."""

    def __init__(self, b):
        es, we = b.energy_simulation, b.weather
        self.To = _a(we.outdoor_dry_bulb_temperature)
        self.occ = _a(es.occupant_count)
        pv = _a(es.solar_generation) * (float(b.pv.nominal_power) / 1000.0 if b.pv is not None else 0.0)
        self.base = _a(es.non_shiftable_load) + _a(es.dhw_demand) - pv
        self.price = _a(b.pricing.electricity_pricing) if b.pricing is not None else np.zeros_like(self.To)
        n = len(self.To)
        for k in ("occ", "base", "price"):
            if len(getattr(self, k)) != n:
                raise ValueError(f"{b.name}: series {k} has {len(getattr(self, k))} rows, outdoor temperature {n}")
        self.n = n


def _persist_mean(x: np.ndarray, t: int, k: int) -> float:
    """Mean over hours t+1..t+k of the day-ahead persistence forecast x[t + j - 24] (indices <= t, clipped at 0)."""
    idx = np.clip(np.arange(t + 1, t + k + 1) - 24, 0, len(x) - 1)
    return float(x[idx].mean())


def _future_mean(x: np.ndarray, t: int, k: int) -> float:
    """Mean of a series known in advance (the tariff) over hours t+1..t+k (clipped at the end of the episode)."""
    idx = np.clip(np.arange(t + 1, t + k + 1), 0, len(x) - 1)
    return float(x[idx].mean())


def equal_info_features(env, cache: dict) -> List[List[float]]:
    t = int(env.time_step)
    key = (id(env), int(env.episode_tracker.episode_start_time_step), int(env.episode_tracker.episode_end_time_step))
    if cache.get("key") != key:
        cache["key"] = key
        cache["series"] = [_Series(b) for b in env.buildings]
    out = []
    for i, s in enumerate(cache["series"]):
        if t >= s.n:
            raise IndexError(f"time step {t} outside the episode arrays ({s.n})")
        out.append([rt.cooling_fraction(env, i, rt.ideal_demand(env, i), 1.0),
                    _persist_mean(s.To, t, 6), _persist_mean(s.To, t, 24),
                    _persist_mean(s.occ, t, 6), _persist_mean(s.occ, t, 24),
                    _persist_mean(s.base, t, 6), _persist_mean(s.base, t, 24),
                    _future_mean(s.price, t, 6), _future_mean(s.price, t, 24)])
    return out


class EqualInfoSAC(rt.DemandInformedSAC):
    """DemandInformedSAC with N_FEATURES extra observations (equal_info_features). Subclass of DemandInformedSAC so
    that rev1_common sets `feature_env` before every predict()."""

    def __init__(self, env, **kwargs):
        SAC.__init__(self, env, **kwargs)
        self.feature_env = env
        self._last_feature = None
        self._cache = {}
        self.set_networks(internal_observation_count=N_FEATURES)

    def _feature(self) -> List[List[float]]:
        return equal_info_features(self.feature_env, self._cache)

    def get_encoded_observations(self, index: int, observations: List[float]):
        o = list(observations)
        base = SAC.get_encoded_observations(self, index, o[:-N_FEATURES])
        return np.append(base, np.asarray(o[-N_FEATURES:], dtype=float))

    def predict(self, observations, deterministic=None):
        f = self._feature()
        self._last_feature = f
        aug = [list(o) + list(fi) for o, fi in zip(observations, f)]
        return SAC.predict(self, aug, deterministic=deterministic)

    def update(self, observations, actions, reward, next_observations, terminated, truncated):
        if self._last_feature is None:
            raise RuntimeError("update() before predict()")
        f_next = self._feature()
        o_aug = [list(o) + list(fi) for o, fi in zip(observations, self._last_feature)]
        n_aug = [list(o) + list(fi) for o, fi in zip(next_observations, f_next)]
        return SAC.update(self, o_aug, actions, reward, n_aug, terminated, truncated)


# ----------------------------------------------------------------------------------------------------------------------
# Lagrangian comfort constraint on the evaluation cost
# ----------------------------------------------------------------------------------------------------------------------
class LagrangianCostReward(RewardFunction):
    """r_b = c_b - mu_b * v_b with c_b the PriceCostReward of building b (evaluation cost, negative) and v_b = 1 in an
    occupied hour outside the comfort band; mu_b <- max(0, mu_b + lr * (rate_b - threshold)) after every episode."""

    def __init__(self, env_metadata: Mapping[str, Any], threshold: float = 0.1, lr: float = 10.0, mu0: float = 0.0,
                 use_price: bool = True, **kwargs):
        self._cost = rt.PriceCostReward(env_metadata, use_price=use_price)
        super().__init__(env_metadata, **kwargs)
        self.threshold, self.lr, self.mu0 = float(threshold), float(lr), float(mu0)
        self.mu: list[float] | None = None
        self._occ: list[int] = []
        self._viol: list[int] = []
        self.history: list[dict] = []

    @RewardFunction.env_metadata.setter
    def env_metadata(self, env_metadata: Mapping[str, Any]):
        RewardFunction.env_metadata.fset(self, env_metadata)
        self._cost.env_metadata = env_metadata

    def calculate(self, observations: List[Mapping[str, Union[int, float]]]) -> List[float]:
        r = self._cost.calculate(observations)
        n = len(observations)
        if self.mu is None:
            self.mu = [self.mu0] * n
        if len(self._occ) != n:
            self._occ, self._viol = [0] * n, [0] * n
        out = []
        for b, o in enumerate(observations):
            occupied = o.get("occupant_count", 0.0) > 0
            band = o.get("comfort_band", 2.0)
            viol = occupied and abs(o["indoor_dry_bulb_temperature"]
                                    - o["indoor_dry_bulb_temperature_cooling_set_point"]) > band
            self._occ[b] += int(occupied)
            self._viol[b] += int(viol)
            out.append(float(r[b]) - self.mu[b] * float(viol))
        return out

    def reset(self):
        super().reset()
        if self.mu is not None and any(self._occ):
            rates = [v / o if o else 0.0 for v, o in zip(self._viol, self._occ)]
            self.mu = [max(0.0, m + self.lr * (r - self.threshold)) for m, r in zip(self.mu, rates)]
            self.history.append({"violation_rate": rates, "mu": list(self.mu)})
        self._occ, self._viol = [0] * len(self._occ), [0] * len(self._viol)


# ----------------------------------------------------------------------------------------------------------------------
# persistence (adds EqualInfoSAC to rev1_tools.load_agent's classes)
# ----------------------------------------------------------------------------------------------------------------------
def load_agent(path: str, env) -> SAC:
    import pickle
    with open(path, "rb") as f:
        state = pickle.load(f)
    cls = {"SAC": SAC, "DemandInformedSAC": rt.DemandInformedSAC, "EqualInfoSAC": EqualInfoSAC}[state["class"]]
    agent = cls(env)
    for k in rt.STATE_KEYS:
        setattr(agent, k, state[k])
    if len(state["policy"]) != len(agent.policy_net):
        raise ValueError(f"{path}: {len(state['policy'])} policies for {len(agent.policy_net)} buildings")
    for p, sd in zip(agent.policy_net, state["policy"]):
        p.load_state_dict(sd)
    if not all(agent.normalized):
        raise ValueError(f"{path}: agent was never normalised (training too short?)")
    agent.loaded_meta = state["meta"]
    return agent
