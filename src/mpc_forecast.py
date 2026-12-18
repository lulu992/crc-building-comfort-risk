"""MPC with forecasts available at the decision time (second revision, reviewer 2 comment 5: "comparable information").

Subclasses of src/mpc_controller.BuildingMPC / DistrictMPC that replace the perfect forecasts of the exogenous inputs
by forecasts an operator has at the start of hour t. The prediction model (June ARX twin), the linear programme, the
penalty and the theta grid are unchanged; only the horizon values of the inputs differ.

Information rule. A forecast input x is split into the value of the current hour t and the values of hours
t + 1 .. t + 23:
  hour t       the observed value if x is an active observation of the building in CityLearn's schema (the values of
               the step-t observation are those of hour t); otherwise day-ahead persistence, x[t - 24]. The DHW demand
               always uses x[t - 24]: its observation is the DHW device's energy of the step, which is written while
               the step is simulated.
  t + k        day-ahead persistence, x[t + k - 24] (never later than hour t - 1).
Forecast inputs: outdoor temperature and direct and diffuse irradiance (ARX inputs and COP), occupant count (ARX input
and the hours in which comfort is constrained; in both datasets the count changes from day to day, so it is not a
known schedule), cooling set-point and comfort band (the comfort constraints; treated like the occupant count, so a
schedule that repeats daily is forecast exactly), PV generation, non-shiftable load and DHW demand (grid import). The cooling COP over the horizon is
computed from the forecast outdoor temperature; the conversion of the first hour's cooling plan into an action uses
the COP of hour t (the outdoor temperature of hour t must be an active observation; checked). Known in advance: the
hour of day and the electricity tariff (setting M). The MPC does not use a cooling-load forecast: its
model predicts the indoor temperature from the delivered cooling, so the ridge cooling-load estimator of the anchor is
not needed.

Beyond the end of the episode the series repeat its last day (BuildingMPC). Where t + k - 24 precedes the start of the
episode (first day only) the value used is that of hour t if it is observed, otherwise the first value of the episode;
the number of such series-hours is counted in `n_flat`. Forecast errors are recorded on the hours inside the episode.
"""
from __future__ import annotations

import numpy as np
from citylearn.energy_model import HeatPump

from mpc_controller import BuildingMPC, DistrictMPC, _arr

FORECAST_KINDS = ("perfect", "persistence")
# component -> name of the CityLearn observation that reveals its hour-t value (None: never used as observed)
OBS_NAME = {"To": "outdoor_dry_bulb_temperature", "sd": "direct_solar_irradiance", "sf": "diffuse_solar_irradiance",
            "occ": "occupant_count", "sp": "indoor_dry_bulb_temperature_cooling_set_point", "band": "comfort_band",
            "pv": "solar_generation", "nsl": "non_shiftable_load", "dhw": None}


class PersistenceBuildingMPC(BuildingMPC):
    def __init__(self, env, bi, *args, **kwargs):
        super().__init__(env, bi, *args, **kwargs)
        b = env.buildings[bi]
        es, we = b.energy_simulation, b.weather
        n = self.n
        pad = lambda x: np.concatenate([x[:n], x[n - 24:n]])              # noqa: E731 (as BuildingMPC)
        nsl = pad(_arr(es.non_shiftable_load))
        dhw = _arr(es.dhw_demand)
        if isinstance(b.dhw_device, HeatPump):
            dhw_e = dhw[:n] / np.maximum(_arr(b.dhw_device.get_cop(we.outdoor_dry_bulb_temperature,
                                                                    heating=True))[:n], 1e-6)
        else:
            dhw_e = dhw[:n] / float(b.dhw_device.efficiency)
        dhw_e = pad(dhw_e)
        pv = pad(float(b.pv.nominal_power) * _arr(es.solar_generation)[:n] / 1000.0) if b.pv is not None else \
            np.zeros(n + 24)
        if np.max(np.abs(nsl + dhw_e - pv - self.base)) > 1e-9:
            raise RuntimeError(f"{b.name}: base load components do not add up to BuildingMPC.base")
        self._act = {"To": self.To.copy(), "sd": self.sd.copy(), "sf": self.sf.copy(), "occ": self.occ.copy(),
                     "sp": self.sp.copy(), "band": self.band.copy(), "nsl": nsl, "dhw": dhw_e, "pv": pv}
        active = set(b.active_observations)
        self.k0_observed = {c: (o is not None and o in active) for c, o in OBS_NAME.items()}
        if not self.k0_observed["To"]:
            raise ValueError(f"{b.name}: outdoor temperature is not an observation, but the COP of hour t uses it")
        self._cop_fn = lambda To: np.asarray(b.cooling_device.get_cop(To, heating=False), float)
        self._to_dtype = np.asarray(we.outdoor_dry_bulb_temperature).dtype
        self.n_flat = 0
        self.fc_abs_err = {"To": [], "occ": [], "sp": [], "base": []}

    def _fill(self, c, x, t, H):
        """copy of the actual series x of component c with hours t .. t + H - 1 replaced by the information rule."""
        y = x.copy()
        k_start = 1 if self.k0_observed[c] else 0
        for k in range(k_start, H):
            src = t + k - 24
            if src < 0:
                y[t + k] = x[t] if self.k0_observed[c] else x[0]
                self.n_flat += 1
            else:
                y[t + k] = x[src]
        return y

    def plan(self, env):
        t = int(env.time_step)
        H = self.H                               # series are padded by one day at the episode end
        fc = {c: self._fill(c, v, t, H) for c, v in self._act.items()}
        base_fc = fc["nsl"] + fc["dhw"] - fc["pv"]
        saved = {k: getattr(self, k) for k in ("To", "sd", "sf", "occ", "sp", "band", "base", "cop", "qmax")}
        self.To, self.sd, self.sf, self.occ, self.base = fc["To"], fc["sd"], fc["sf"], fc["occ"], base_fc
        self.sp, self.band = fc["sp"], fc["band"]
        self.cop = saved["cop"].copy()
        # same dtype path as BuildingMPC (the dtype of CityLearn's weather array), so that a forecast equal to the
        # actual series reproduces the perfect-forecast controller bit for bit; index t keeps the COP of hour t
        self.cop[t + 1:t + H] = self._cop_fn(self.To[t + 1:t + H].astype(self._to_dtype))
        self.qmax = self.p_nom * self.cop
        inside = slice(t, min(t + H, self.n))
        for c, act, f in (("To", self._act["To"], fc["To"]), ("occ", self._act["occ"], fc["occ"]),
                          ("sp", self._act["sp"], fc["sp"]), ("base", saved["base"], base_fc)):
            self.fc_abs_err[c].append(float(np.abs(f[inside] - act[inside]).mean()))
        try:
            out = super().plan(env)
        finally:
            for k, v in saved.items():
                setattr(self, k, v)
        return out


class PersistenceDistrictMPC(DistrictMPC):
    def __init__(self, env, twin, theta: float, horizon: int = 24, rho: float = 100.0, use_price: bool = True,
                 use_battery: bool = True):
        super().__init__(env, twin, theta, horizon, rho, use_price, use_battery)
        self.ctrl = [PersistenceBuildingMPC(env, i, twin.theta[b.name], theta, horizon, rho, use_price, use_battery)
                     for i, b in enumerate(env.buildings)]

    def summary(self):
        s = super().summary()
        s["forecast"] = "persistence"
        s["n_flat_persistence_series_hours"] = int(sum(m.n_flat for m in self.ctrl))
        s["hour_t_observed"] = {c: int(sum(m.k0_observed[c] for m in self.ctrl)) for c in OBS_NAME}
        for k in ("To", "occ", "sp", "base"):
            e = [x for m in self.ctrl for x in m.fc_abs_err[k]]
            s[f"forecast_mae_{k}"] = float(np.mean(e)) if e else None
        return s


def make_mpc(kind: str):
    if kind == "perfect":
        return DistrictMPC
    if kind == "persistence":
        return PersistenceDistrictMPC
    raise ValueError(f"forecast kind {kind!r} not in {FORECAST_KINDS}")
