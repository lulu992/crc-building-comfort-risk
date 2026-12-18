"""Setting adapters shared by the first-revision scripts (rev1_*.py).

Setting M: the six 2023-challenge buildings (rolling_eval.py, phase_3_1), June training, July-August evaluation.
Setting T: the 20 Travis County houses without the `month` observation (rolling_eval_tx_nm.py / nomonth_eval_tx.py).
Both are used exactly as in the submitted Letter; the adapters only give them one interface.
"""
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import rolling_eval as re_  # noqa: E402
import rolling_eval_tx as rtx  # noqa: E402
import nomonth_eval_tx as nme  # noqa: E402
import rev1_tools as rt  # noqa: E402
from comfort_fallback import demand_follow_policy  # noqa: E402

rtx.make_env = nme.make_env          # as in rolling_eval_tx_nm.py: no environment of setting T observes `month`

GRID_REWARD = re_.GRID_REWARD
LAGR_REWARD = "lagrangian_reward.LagrangianComfortReward"
COST_REWARD = "rev1_tools.PriceCostReward"
LAGR_TAUS = (0.05, 0.10, 0.20, 0.30)
ANCHOR_GAINS = (0.8, 0.9, 1.0, 1.1, 1.2)
KINDS = ("grid", "cost") + tuple(f"lagrdi{t:.2f}" for t in LAGR_TAUS)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def git_commit():
    if os.environ.get("CODE_COMMIT"):
        return os.environ["CODE_COMMIT"]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()


class Setting:
    """name, layout, train/eval envs, original anchor/blend, daily records and lead-in for one setting."""

    def __init__(self, name, days=None):
        self.name = name
        if name == "M":
            cfg = re_.SETTINGS["M"]
            self.train_period, self.eval_period = cfg["train"], cfg["eval"]["E"]
            if days:
                self.train_period = (self.train_period[0], self.train_period[1], self.train_period[1] + 24 * days)
                self.eval_period = (self.eval_period[0], self.eval_period[1], self.eval_period[1] + 24 * days)
            self.obs_template = json.load(open(os.path.join(re_.CACHE, cfg["train"][0], "schema.json")))["observations"]
            self.layout = "M"
        elif name == "T":
            self.blds = rtx.load_buildings(20)
            self.train_period, self.eval_period = rtx.JUNE, rtx.JULAUG
            if days:
                self.train_period = (rtx.JUNE[0], rtx.JUNE[0] + 24 * days)
                self.eval_period = (rtx.JULAUG[0], rtx.JULAUG[0] + 24 * days)
            self.layout = "T"
        else:
            raise ValueError(name)

    # environments ----------------------------------------------------------------------------------------------
    def train_env(self, seed, reward=None, attrs=None):
        if self.name == "M":
            schema, start, end = self.train_period
            from citylearn_env import build_env_window
            return build_env_window(schema, seed=seed, reward_function=reward, start=start, end=end,
                                    obs_template=self.obs_template, reward_attributes=attrs)
        return nme.make_env(self.blds, self.train_period, seed, reward=reward, reward_attributes=attrs)

    def eval_env(self, seed):
        if self.name == "M":
            return re_.make_env(self.eval_period, seed, obs_template=self.obs_template)
        return nme.make_eval_env(self.blds, self.eval_period, seed)

    def lead_in(self, env):
        return 0 if self.name == "M" else rtx.lead_in_hours(env)

    # controllers -----------------------------------------------------------------------------------------------
    def anchor(self, env, gain, demand=None):
        """demand=None: the original anchor of the Letter (ideal load); otherwise demand(env, bi)."""
        if demand is None:
            return demand_follow_policy(env, gain=gain) if self.name == "M" else rtx.anchor_fn(env, gain)
        return rt.anchor_policy(env, gain, demand, self.layout)

    def blend(self, agent, env, lam, gain, demand=None):
        fb = self.anchor(env, gain, demand)

        def f(obs):
            a_r = fb(obs)
            if lam >= 1.0:
                return a_r
            if isinstance(agent, rt.DemandInformedSAC):
                agent.feature_env = env
            a_s = agent.predict(obs, deterministic=True)
            return [((1.0 - lam) * np.asarray(s) + lam * np.asarray(r)).tolist() for s, r in zip(a_s, a_r)]
        return f

    def policy(self, agent, env):
        def f(obs):
            if isinstance(agent, rt.DemandInformedSAC):
                agent.feature_env = env
            return agent.predict(obs, deterministic=True)
        return f

    # records ---------------------------------------------------------------------------------------------------
    def daily(self, env, reference=False):
        return re_.daily(env, reference) if self.name == "M" else rtx.daily(env, reference)

    def record(self, env, t0):
        return re_.record(env, t0) if self.name == "M" else rtx.record(env, t0)

    def window_losses(self, env, d0, d1):
        """(B, d1 - d0) daily comfort losses on recorded days [d0, d1) of a (partial) rollout of env, computed with the
        same test as daily(): occupied hours with |T - set-point| > band, divided by occupied hours (0 if none).
        Buildings in sorted name order, as analyze_rolling.arr."""
        h0 = self.lead_in(env)
        out = []
        for b in sorted(env.buildings, key=lambda x: x.name):
            s0, s1 = h0 + 24 * d0, h0 + 24 * d1
            T = np.asarray(b.energy_simulation.indoor_dry_bulb_temperature, float)[s0:s1]
            sp = np.asarray(b.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point, float)[s0:s1]
            occ = np.asarray(b.energy_simulation.occupant_count, float)[s0:s1] > 0
            band = np.asarray(b.comfort_band, dtype=float).reshape(-1)
            band = np.full(s1 - s0, float(band[0])) if band.size < s1 else band[s0:s1]
            if len(T) != s1 - s0:
                raise ValueError(f"window [{s0},{s1}) outside the arrays of {b.name}")
            viol = (np.abs(T - sp) > band) & occ
            o = occ.reshape(-1, 24).sum(1); v = viol.reshape(-1, 24).sum(1)
            out.append(np.where(o > 0, v / np.maximum(o, 1), 0.0))
        return np.asarray(out)


def choose_gain(setting, seed, demand_factory=None):
    """Anchor gain with the lowest occupied-hour violation rate on the TRAINING month (rule of the Letter).
    demand_factory(env) -> demand source for that env, or None for the ideal load."""
    rates = {}
    for g in ANCHOR_GAINS:
        env = setting.train_env(seed)
        dem = None if demand_factory is None else demand_factory(env)
        from citylearn_env import rollout
        rollout(env, setting.anchor(env, g, dem))
        dd = setting.daily(env)
        rates[str(g)] = sum(sum(v["viol_occ"]) for v in dd.values()) / sum(sum(v["occ"]) for v in dd.values())
    return float(min(ANCHOR_GAINS, key=lambda g: rates[str(g)])), rates


def model_path(model_dir, setting, seed, kind):
    return os.path.join(model_dir, f"{setting}_seed{seed}_{kind}.pkl")


def load_model(model_dir, setting_obj, seed, kind, env):
    p = model_path(model_dir, setting_obj.name, seed, kind)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    agent = rt.load_agent(p, env)
    # second revision: a model trained with the CityLearn observation correction (src/obs_fix.py) may only be deployed
    # with the same correction enabled, and a model trained without it only without it (same key list)
    fx = sys.modules.get("obs_fix")
    active = list(fx.enabled()["keys"]) if fx is not None and fx.enabled()["enabled"] else None
    trained = agent.loaded_meta.get("obs_fix")
    if trained != active:
        raise RuntimeError(f"{p}: trained with obs_fix={trained}, process has obs_fix={active}")
    return agent, {"path": p, "mtime": time.ctime(os.path.getmtime(p)), "meta": agent.loaded_meta}
