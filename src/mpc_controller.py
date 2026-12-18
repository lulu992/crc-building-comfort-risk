"""Per-building linear model predictive controller (MPC) for the second revision (ELL-2026-10-0563.R1, reviewer 2,
comment 5): an adaptive reference controller with comparable information and the same weekly calibration.

Model. The June-identified ARX twin of rev1_tools.ArxTwin, which is linear in the indoor temperature and in the delivered
cooling energy Q:
    T_t = T_{t-1} + w . [T_{t-1}, To_t, To_t - T_{t-1}, sd_t, sf_t, occ_t, Q_t, Q_{t-1}, sin h_t, cos h_t, 1]
        = a T_{t-1} + w_Q Q_t + w_Qp Q_{t-1} + e_t,   a = 1 + w_T - w_dT,   e_t exogenous.
CityLearn v2.5 semantics (citylearn/building.py, LSTMDynamicsBuilding.update_cooling_demand and
update_indoor_dry_bulb_temperature): the cooling action of step t makes a fraction of nominal electric power available,
the delivered cooling is Q_t = min(a_t P_nom, P_nom) COP_t, and the indoor temperature of hour t is predicted in the same
step from T_{t-1} and Q_t. Hence a_t = Q_t / (P_nom COP_t), exactly the conversion of rev1_tools.cooling_fraction.

Linear programme solved at every hour t for every building (horizon H <= 24 hours; beyond the end of the episode the
exogenous series repeat its last day, so the horizon is never truncated):
    min  sum_k price_k g_k + rho * sum_k occ_k (s+_k + s-_k) + eps * sum_k (c_k + d_k)
    s.t. T_k = a T_{k-1} + w_Q Q_k + w_Qp Q_{k-1} + e_k            (T_{-1}, Q_{-1}: measured values of hour t - 1)
         T_k - s+_k <= sp_k + band_k - theta,  T_k + s-_k >= sp_k - band_k + theta      (occupied hours only)
         g_k >= base_k + Q_k / COP_k + c_k - d_k,  g_k >= 0          (grid import; base = non-shiftable + DHW - PV)
         E_k = (1 - l) E_{k-1} + r c_k - d_k / r                     (battery, r = round-trip efficiency of CityLearn)
         0 <= Q_k <= P_nom COP_k, 0 <= c_k, d_k <= P_bat f(E_{k-1} / E_cap), E_min <= E_k <= E_cap, s+, s- >= 0,
         c_k <= E_deg - (1 - l) E_{k-1}      (CityLearn's grid-side charge headroom, E_deg the degraded capacity now)
with f evaluated on (1 - l) E_{k-1}, as CityLearn does, f the (concave, piecewise-linear) capacity-power curve of the
battery, E_cap the nominal capacity, r the
square root of the nominal efficiency and eps = 1e-4 per kWh a tie-break against simultaneous charge and discharge.
The plant's battery also has a power-dependent efficiency; the gap between planned and delivered battery energy is
recorded (DistrictMPC.summary) and the reported cost is always the plant's.
price_k is the electricity price (setting M; the evaluation cost is the clipped price-weighted import) or 1 (setting T,
whose evaluation cost is the grid import). theta >= 0 tightens the comfort band and is the parameter that the weekly
calibration selects, from aggressive (theta = 0) to conservative. DHW storage is left idle, as in the anchor.

Information. The exogenous inputs over the horizon (outdoor temperature, solar irradiance, occupancy, set-point,
non-shiftable load, DHW demand, PV generation, price) are the measured future values of the dataset: a perfect
forecast, the same optimistic assumption as the Chronos-2 load forecast of the first revision, and an upper bound on
the information an MPC would have. The cooling load of the reference simulation is not used.

Fail fast: a non-optimal LP status raises; unknown action names raise.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from citylearn.energy_model import HeatPump

KNOWN_ACTIONS = {"cooling_device", "cooling_or_heating_device", "electrical_storage", "dhw_storage"}


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


class BuildingMPC:
    """MPC of one building of an environment; call plan(env) at the start of a step."""

    def __init__(self, env, bi: int, w: np.ndarray, theta: float, horizon: int = 24, rho: float = 100.0,
                 use_price: bool = True, use_battery: bool = True):
        b = env.buildings[bi]
        self.bi, self.name = bi, b.name
        unknown = set(b.active_actions) - KNOWN_ACTIONS
        if unknown:
            raise ValueError(f"{b.name}: unsupported actions {unknown}")
        if len(w) != 11:
            raise ValueError("ARX parameter vector must have 11 entries (rev1_tools.ARX_NAMES)")
        self.w = np.asarray(w, float)
        self.theta, self.H, self.rho = float(theta), int(horizon), float(rho)
        if not 1 <= self.H <= 24:
            raise ValueError("horizon must be 1..24 h (the series are padded by one day at the episode end)")
        self.use_price = bool(use_price)
        es, we = b.energy_simulation, b.weather
        n = env.time_steps
        if n < 24:
            raise ValueError(f"episode of {n} h: the padding of the horizon needs at least one day")
        self.n = n
        # exogenous series over the whole episode (episode-relative indices, as the env's own arrays)
        self.To = _arr(we.outdoor_dry_bulb_temperature)[:n]
        self.sd, self.sf = _arr(we.direct_solar_irradiance)[:n], _arr(we.diffuse_solar_irradiance)[:n]
        self.occ = _arr(es.occupant_count)[:n]
        self.hour = _arr(es.hour)[:n]
        self.sp = _arr(es.indoor_dry_bulb_temperature_cooling_set_point)[:n]
        band = _arr(es.comfort_band).reshape(-1)
        self.band = band[:n] if band.size >= n else np.full(n, float(band[0]))
        self.cop = _arr(b.cooling_device.get_cop(we.outdoor_dry_bulb_temperature, heating=False))[:n]
        self.p_nom = float(b.cooling_device.nominal_power)
        self.qmax = self.p_nom * self.cop
        dhw = _arr(es.dhw_demand)[:n]
        if isinstance(b.dhw_device, HeatPump):
            dhw_e = dhw / np.maximum(_arr(b.dhw_device.get_cop(we.outdoor_dry_bulb_temperature, heating=True))[:n], 1e-6)
        else:
            dhw_e = dhw / float(b.dhw_device.efficiency)
        pv = float(b.pv.nominal_power) * _arr(es.solar_generation)[:n] / 1000.0 if b.pv is not None else np.zeros(n)
        self.base = _arr(es.non_shiftable_load)[:n] + dhw_e - pv
        self.price = _arr(b.pricing.electricity_pricing)[:n] if use_price else np.ones(n)
        if use_price and float(self.price.max()) <= 0:
            raise ValueError(f"{b.name}: use_price=True but the price series is zero")
        # Horizon at the episode end: the series are extended by the last 24 hours of the episode (day-ahead
        # persistence beyond the data), so every plan has the full horizon and the controller does not treat the end of
        # the episode as the end of time (no draining of the battery on the last days).
        for name in ("To", "sd", "sf", "occ", "hour", "sp", "band", "cop", "qmax", "base", "price"):
            x = getattr(self, name)
            setattr(self, name, np.concatenate([x, x[n - 24:n]]))
        bat = b.electrical_storage
        self.bat = use_battery and "electrical_storage" in b.active_actions and float(bat.capacity) > 1e-9
        if self.bat:
            # Nominal parameters, identical whenever and from whichever state the controller is built (the plant at
            # reset or a realised-state snapshot): nominal capacity (CityLearn's SoC is relative to it), nominal
            # efficiency (first entry of the efficiency history; the plant updates it with a power-dependent curve).
            if not bat.efficiency_history:
                raise ValueError(f"{b.name}: battery has no efficiency history")
            self.b_cap = float(bat.capacity)
            self.b_rte = float(bat.efficiency_history[0]) ** 0.5
            self.b_loss = float(bat.loss_coefficient)
            self.b_min = (1.0 - float(bat.depth_of_discharge)) * self.b_cap
            self.p_bat_nom = float(bat.nominal_power)
            # SoC-dependent power limit of CityLearn (capacity_power_curve, linear interpolation): concave, so it is the
            # minimum of its segments' lines and enters the LP as one linear inequality per segment.
            cx, cy = (np.asarray(v, float) for v in np.asarray(bat.capacity_power_curve))
            sl = np.diff(cy) / np.diff(cx)
            if np.any(np.diff(sl) > 1e-12):
                raise ValueError(f"{b.name}: capacity_power_curve is not concave")
            self.b_seg = [(float(cy[j]), float(sl[j]), float(cx[j])) for j in range(len(sl))]
            self.b_pow = self.p_bat_nom * float(cy.max())
        self.eps_bat = 1e-4                    # cost per kWh charged or discharged: breaks charge/discharge ties
        self.a_coef = 1.0 + self.w[0] - self.w[2]
        self.solve_seconds = 0.0
        self.n_solves = 0
        self.last_plan = None

    def _exo(self, t):
        w = self.w
        ph = 2 * np.pi * (self.hour[t] % 24) / 24
        return ((w[1] + w[2]) * self.To[t] + w[3] * self.sd[t] + w[4] * self.sf[t] + w[5] * self.occ[t]
                + w[8] * np.sin(ph) + w[9] * np.cos(ph) + w[10])

    def plan(self, env):
        """Returns (cooling_fraction, battery_action) for the current step of env."""
        b = env.buildings[self.bi]
        t = int(env.time_step)
        es = b.energy_simulation
        T_prev = float(_arr(es.indoor_dry_bulb_temperature)[t - 1 if t > 0 else 0])
        Q_prev = float(_arr(es.cooling_demand)[t - 1]) if t > 0 else 0.0
        H = self.H
        ks = np.arange(t, t + H)
        # variable blocks: Q, T, s+, s-, g [, c, d, E]
        nb = 8 if self.bat else 5
        iQ, iT, iSp, iSm, iG = (np.arange(H) + j * H for j in range(5))
        nv = nb * H
        c = np.zeros(nv)
        c[iG] = self.price[ks]
        occ = self.occ[ks] > 0
        c[iSp] = self.rho * occ
        c[iSm] = self.rho * occ
        lb, ub = np.zeros(nv), np.full(nv, np.inf)
        ub[iQ] = self.qmax[ks]
        lb[iT] = -np.inf
        # equalities: temperature dynamics (+ battery)
        rows, cols, vals, beq = [], [], [], []
        exo = np.array([self._exo(k) for k in ks])
        for k in range(H):
            r = k
            rows += [r, r]; cols += [iT[k], iQ[k]]; vals += [1.0, -self.w[6]]
            rhs = exo[k]
            if k == 0:
                rhs += self.a_coef * T_prev + self.w[7] * Q_prev
            else:
                rows += [r, r]; cols += [iT[k - 1], iQ[k - 1]]; vals += [-self.a_coef, -self.w[7]]
            beq.append(rhs)
        n_eq = H
        if self.bat:
            iC, iD, iE = (np.arange(H) + j * H for j in range(5, 8))
            ub[iC] = self.b_pow; ub[iD] = self.b_pow
            lb[iE] = self.b_min; ub[iE] = self.b_cap
            soc_prev = float(np.asarray(b.electrical_storage.soc)[t - 1]) if t > 0 else float(
                b.electrical_storage.initial_soc)
            E_prev = soc_prev * self.b_cap
            for k in range(H):
                r = n_eq + k
                rows += [r, r, r]; cols += [iE[k], iC[k], iD[k]]; vals += [1.0, -self.b_rte, 1.0 / self.b_rte]
                if k == 0:
                    beq.append((1 - self.b_loss) * E_prev)
                else:
                    rows.append(r); cols.append(iE[k - 1]); vals.append(-(1 - self.b_loss)); beq.append(0.0)
            n_eq += H
            c[iC] = self.eps_bat
            c[iD] = self.eps_bat
            if E_prev < self.b_min:          # initial state below the DoD floor: the floor binds only from E_prev
                lb[iE] = min(self.b_min, E_prev)
        A_eq = coo_matrix((vals, (rows, cols)), shape=(n_eq, nv)).tocsr()
        # inequalities: comfort (occupied hours) and grid import
        rr, cc, vv, bub = [], [], [], []
        r = 0
        hi = self.sp[ks] + self.band[ks] - self.theta
        lo = self.sp[ks] - self.band[ks] + self.theta
        for k in range(H):
            if occ[k]:
                rr += [r, r]; cc += [iT[k], iSp[k]]; vv += [1.0, -1.0]; bub.append(hi[k]); r += 1
                rr += [r, r]; cc += [iT[k], iSm[k]]; vv += [-1.0, -1.0]; bub.append(-lo[k]); r += 1
            # base + Q/COP + c - d - g <= 0
            rr += [r, r]; cc += [iQ[k], iG[k]]; vv += [1.0 / self.cop[ks[k]], -1.0]
            if self.bat:
                rr += [r, r]; cc += [iC[k], iD[k]]; vv += [1.0, -1.0]
            bub.append(-self.base[ks[k]]); r += 1
        if self.bat:
            P = self.p_bat_nom
            ret = 1.0 - self.b_loss
            # CityLearn evaluates the power curve on the energy after the standby loss, energy_init = (1 - l) E_{k-1},
            # and limits charging to capacity - energy_init on the grid side (Battery.charge)
            lim0 = min(P * (f + sl * (ret * E_prev / self.b_cap - x0)) for f, sl, x0 in self.b_seg)
            cap_deg = float(b.electrical_storage.degraded_capacity)   # known at decision time, as the plant uses it
            ub[iC[0]] = min(ub[iC[0]], max(lim0, 0.0), max(cap_deg - ret * E_prev, 0.0))
            ub[iD[0]] = min(ub[iD[0]], max(lim0, 0.0))
            for k in range(1, H):
                for f, sl, x0 in self.b_seg:
                    for iv in (iC, iD):
                        rr += [r, r]; cc += [iv[k], iE[k - 1]]; vv += [1.0, -P * sl * ret / self.b_cap]
                        bub.append(P * (f - sl * x0)); r += 1
                rr += [r, r]; cc += [iC[k], iE[k - 1]]; vv += [1.0, ret]; bub.append(cap_deg); r += 1
        A_ub = coo_matrix((vv, (rr, cc)), shape=(r, nv)).tocsr()
        t0 = time.perf_counter()
        res = linprog(c, A_ub=A_ub, b_ub=np.asarray(bub), A_eq=A_eq, b_eq=np.asarray(beq),
                      bounds=np.column_stack([lb, ub]), method="highs")
        self.solve_seconds += time.perf_counter() - t0
        self.n_solves += 1
        if res.status != 0:
            raise RuntimeError(f"{self.name} t={t}: LP status {res.status} ({res.message})")
        x = res.x
        q0 = float(np.clip(x[iQ[0]], 0.0, self.qmax[t]))
        frac = q0 / max(self.p_nom * self.cop[t], 1e-9)
        bat_a = 0.0
        if self.bat:
            bat_a = float(np.clip((x[iC[0]] - x[iD[0]]) / self.p_bat_nom, -1.0, 1.0))
        self.last_plan = {"t": t, "Q0": q0, "T0": float(x[iT[0]]),
                          "B0": bat_a * self.p_bat_nom if self.bat else None,
                          "E0": float(x[iE[0]]) if self.bat else None}
        return float(np.clip(frac, 0.0, 1.0)), bat_a


class DistrictMPC:
    """Callable policy obs -> actions for every building of env; records the open-loop check (planned vs delivered
    cooling of the previous step) and the one-step model error of the ARX prediction."""

    def __init__(self, env, twin, theta: float, horizon: int = 24, rho: float = 100.0, use_price: bool = True,
                 use_battery: bool = True):
        self.env = env
        self.ctrl = []
        for i, b in enumerate(env.buildings):
            if b.name not in twin.theta:
                raise KeyError(f"no ARX model for {b.name}")
            self.ctrl.append(BuildingMPC(env, i, twin.theta[b.name], theta, horizon, rho, use_price, use_battery))
        self.q_diff_max = 0.0          # |planned Q - delivered Q| over controlled steps
        self.n_checked = 0
        self.pred_err = []             # T_actual - T_planned for the first planned hour
        self.bat_err = []              # delivered - planned battery energy of the first planned hour (kWh)
        self.soc_err = []              # realised - planned stored energy soc[t] * capacity after the first hour (kWh)
        self.theta = float(theta)

    def _check_previous(self):
        for m in self.ctrl:
            p = m.last_plan
            if p is None:
                continue
            b = self.env.buildings[m.bi]
            if not p["sim"]:
                continue                          # LSTM warm-up at decision time: CityLearn keeps the ideal load
            t = p["t"]
            q = float(_arr(b.energy_simulation.cooling_demand)[t])
            self.q_diff_max = max(self.q_diff_max, abs(q - p["Q0"]))
            self.n_checked += 1
            self.pred_err.append(float(_arr(b.energy_simulation.indoor_dry_bulb_temperature)[t]) - p["T0"])
            if p["B0"] is not None:
                # energy_balance equals the request unless the plant clipped it (capacity, power curve, DoD); the stored
                # energy also shows the gap between the nominal and the power-dependent efficiency
                self.bat_err.append(float(np.asarray(b.electrical_storage.energy_balance)[t]) - p["B0"])
                self.soc_err.append(float(np.asarray(b.electrical_storage.soc)[t]) * m.b_cap - p["E0"])

    def __call__(self, obs):
        self._check_previous()
        out = []
        for m in self.ctrl:
            b = self.env.buildings[m.bi]
            sim = bool(b.simulate_dynamics)
            frac, bat_a = m.plan(self.env)
            m.last_plan["sim"] = sim
            a = [0.0] * len(b.active_actions)
            for j, name in enumerate(b.active_actions):
                if name == "cooling_device":
                    a[j] = frac
                elif name == "cooling_or_heating_device":
                    a[j] = -frac
                elif name == "electrical_storage":
                    a[j] = bat_a
                elif name == "dhw_storage":
                    a[j] = 0.0
            out.append(a)
        return out

    def summary(self):
        e = np.asarray(self.pred_err)
        s = sum(m.solve_seconds for m in self.ctrl); n = sum(m.n_solves for m in self.ctrl)
        return {"theta": self.theta, "horizon": self.ctrl[0].H, "rho": self.ctrl[0].rho,
                "use_price": self.ctrl[0].use_price, "battery_buildings": int(sum(m.bat for m in self.ctrl)),
                "open_loop_q_max_abs_diff": self.q_diff_max, "n_checked": self.n_checked,
                "one_step_T_err_rmse": float(np.sqrt(np.mean(e ** 2))) if e.size else None,
                "one_step_T_err_mean": float(e.mean()) if e.size else None,
                "lp_solves": n, "lp_seconds": s, "lp_ms_per_building_hour": 1000 * s / max(n, 1),
                "battery_delivered_minus_planned_kwh": (
                    {"n": len(self.bat_err), "mean_abs": float(np.mean(np.abs(self.bat_err))),
                     "max_abs": float(np.max(np.abs(self.bat_err))), "mean": float(np.mean(self.bat_err)),
                     "share_abs_gt_0.05": float(np.mean(np.abs(self.bat_err) > 0.05))} if self.bat_err else None),
                "battery_stored_energy_realised_minus_planned_kwh": (
                    {"n": len(self.soc_err), "mean_abs": float(np.mean(np.abs(self.soc_err))),
                     "max_abs": float(np.max(np.abs(self.soc_err))), "mean": float(np.mean(self.soc_err)),
                     "share_abs_gt_0.05": float(np.mean(np.abs(self.soc_err) > 0.05))} if self.soc_err else None)}
