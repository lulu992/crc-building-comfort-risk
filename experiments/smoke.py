"""Smoke test: verify the full CityLearn interaction path before scaling to Slurm.
Runs RBC (safe fallback), trains SAC 1 episode, deploys it, and runs the RBC<->SAC
interpolation that the conformal layer will calibrate. Prints KPIs + violation rates.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from citylearn.agents.rbc import RBC  # noqa: E402
from citylearn.agents.sac import SAC  # noqa: E402
from citylearn_env import (  # noqa: E402
    block_violation_rates, build_env, extract_kpis, rollout,
)

SCHEMA = "citylearn_challenge_2023_phase_1"


def interp_predict(sac, rbc, lam):
    def f(obs):
        a_s = sac.predict(obs, deterministic=True)
        a_r = rbc.predict(obs)
        return [((1.0 - lam) * np.asarray(s) + lam * np.asarray(r)).tolist()
                for s, r in zip(a_s, a_r)]
    return f


def main():
    t0 = time.time()

    # 1) RBC safe fallback
    env = build_env(SCHEMA)
    rbc = RBC(env)
    rollout(env, rbc.predict)
    bv = block_violation_rates(env)
    print(f"[RBC] KPIs: {extract_kpis(env)}")
    print(f"[RBC] block-violation-rates shape={bv.shape} mean={bv.mean():.4f}")
    print(f"[RBC] elapsed {time.time() - t0:.1f}s")

    # 2) SAC — 1-episode smoke train
    t1 = time.time()
    env_tr = build_env(SCHEMA, seed=0)
    sac = SAC(env_tr)
    sac.learn(episodes=1)
    print(f"[SAC] trained 1 episode in {time.time() - t1:.1f}s")

    env_s = build_env(SCHEMA)
    rollout(env_s, lambda o: sac.predict(o, deterministic=True))
    print(f"[SAC] KPIs: {extract_kpis(env_s)}")

    # 3) interpolation (the conformal deferral mechanism), lam=0.5
    env_i = build_env(SCHEMA)
    rbc_i = RBC(env_i)
    rollout(env_i, interp_predict(sac, rbc_i, 0.5))
    bvi = block_violation_rates(env_i)
    print(f"[INTERP lam=0.5] KPIs: {extract_kpis(env_i)}")
    print(f"[INTERP lam=0.5] block-violation-rates mean={bvi.mean():.4f}")

    print(f"TOTAL {time.time() - t0:.1f}s")
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
