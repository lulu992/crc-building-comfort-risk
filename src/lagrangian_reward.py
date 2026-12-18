"""Primal-dual (Lagrangian) comfort constraint for CityLearn SAC.

Each building b receives  r_b = r_grid_b - mu_b * v_b,  where r_grid is CityLearn's SolarPenaltyReward and v_b is 1
in an occupied hour outside the comfort band (the same test as the paper's comfort risk). After every training episode
(CityLearn calls reset() at the start of the next one) the multiplier is updated by dual ascent on the constraint
"occupied-hour violation rate <= threshold":

    mu_b <- max(0, mu_b + lr * (rate_b - threshold)).

This is the standard primal-dual treatment of a constrained MDP (Altman 1999; Tessler et al. 2019), with the
constraint threshold fixed in advance.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Union

from citylearn.reward_function import RewardFunction, SolarPenaltyReward


class LagrangianComfortReward(RewardFunction):
    def __init__(self, env_metadata: Mapping[str, Any], threshold: float = 0.1, lr: float = 10.0, mu0: float = 0.0,
                 **kwargs):
        self._grid = SolarPenaltyReward(env_metadata)
        super().__init__(env_metadata, **kwargs)
        self.threshold = float(threshold)
        self.lr = float(lr)
        self.mu0 = float(mu0)
        self.mu: list[float] | None = None
        self._occ: list[int] = []
        self._viol: list[int] = []
        self.history: list[dict] = []        # per episode: violation rates and multipliers

    @RewardFunction.env_metadata.setter
    def env_metadata(self, env_metadata: Mapping[str, Any]):
        RewardFunction.env_metadata.fset(self, env_metadata)
        self._grid.env_metadata = env_metadata

    def calculate(self, observations: List[Mapping[str, Union[int, float]]]) -> List[float]:
        r_grid = self._grid.calculate(observations)
        n = len(observations)
        if self.mu is None:
            self.mu = [self.mu0] * n
        if len(self._occ) != n:
            self._occ, self._viol = [0] * n, [0] * n
        out = []
        for b, o in enumerate(observations):
            occupied = o.get("occupant_count", 0.0) > 0
            band = o.get("comfort_band", 2.0)
            viol = occupied and abs(o["indoor_dry_bulb_temperature"] - o["indoor_dry_bulb_temperature_cooling_set_point"]) > band
            self._occ[b] += int(occupied)
            self._viol[b] += int(viol)
            out.append(float(r_grid[b]) - self.mu[b] * float(viol))
        return out

    def reset(self):
        super().reset()
        if self.mu is not None and any(self._occ):
            rates = [v / o if o else 0.0 for v, o in zip(self._viol, self._occ)]
            self.mu = [max(0.0, m + self.lr * (r - self.threshold)) for m, r in zip(self.mu, rates)]
            self.history.append({"violation_rate": rates, "mu": list(self.mu)})
        self._occ, self._viol = [0] * len(self._occ), [0] * len(self._viol)
