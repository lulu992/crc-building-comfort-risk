"""Conformal risk control (CRC) layer for safe MARL demand response.

We calibrate a single deferral parameter lambda that interpolates each agent's RL
action toward a comfort-preserving safe fallback:

    a(lambda) = (1 - g(lambda)) * a_RL + g(lambda) * a_safe,   g monotone increasing.

Let L_i(lambda) in [0, B] be the *realized* per-episode comfort-violation rate of
calibration unit i (a (building, episode) or (building, seasonal-block) pair) under
lambda. L_i is monotone non-increasing in lambda (more deferral -> fewer violations).

Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster, 2023) picks

    lambda_hat = inf { lambda : (n/(n+1)) * Rhat_n(lambda) + B/(n+1) <= alpha }

with Rhat_n(lambda) = (1/n) sum_i L_i(lambda). This guarantees the distribution-free,
finite-sample bound  E[ L_{n+1}(lambda_hat) ] <= alpha  under exchangeability of the
n+1 units. We expose both a marginal (pooled) and a per-building (conditional) selector.

This module is deliberately backend-agnostic: it consumes a loss tensor produced by the
evaluation harness and returns lambda choices; it has no CityLearn/torch dependency.
"""
from __future__ import annotations

import numpy as np


def crc_threshold(
    lambdas: np.ndarray,
    losses: np.ndarray,
    alpha: float,
    B: float = 1.0,
) -> tuple[float, int]:
    """Select lambda_hat by conformal risk control.

    Args:
        lambdas: shape (L,), ascending grid of deferral params. Loss must be
            non-increasing along this axis.
        losses: shape (n, L), losses[i, k] = L_i(lambdas[k]) in [0, B].
        alpha: target risk level in (0, 1).
        B: upper bound on the loss.

    Returns:
        (lambda_hat, k_hat): the chosen deferral value and its grid index. If no grid
        point satisfies the bound, returns the most conservative lambda (last index).
    """
    lambdas = np.asarray(lambdas, dtype=float)
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or losses.shape[1] != lambdas.shape[0]:
        raise ValueError(f"losses {losses.shape} incompatible with lambdas {lambdas.shape}")
    n = losses.shape[0]
    Rhat = losses.mean(axis=0)                      # (L,)
    crc_bound = (n / (n + 1.0)) * Rhat + B / (n + 1.0)
    ok = crc_bound <= alpha                          # (L,) boolean
    if not ok.any():
        return float(lambdas[-1]), int(len(lambdas) - 1)
    # smallest (least conservative) lambda whose bound holds. Monotonicity makes the
    # feasible set an upper interval, so the first True index is the answer.
    k_hat = int(np.argmax(ok))
    return float(lambdas[k_hat]), k_hat


def crc_threshold_per_building(
    lambdas: np.ndarray,
    losses_by_building: np.ndarray,
    alpha: float,
    B: float = 1.0,
) -> np.ndarray:
    """Per-building (conditional) CRC.

    Args:
        losses_by_building: shape (n_cal, n_buildings, L).
    Returns:
        lambda_hat per building, shape (n_buildings,).
    """
    losses_by_building = np.asarray(losses_by_building, dtype=float)
    n_b = losses_by_building.shape[1]
    out = np.empty(n_b, dtype=float)
    for b in range(n_b):
        out[b], _ = crc_threshold(lambdas, losses_by_building[:, b, :], alpha, B)
    return out


def defer(a_rl: np.ndarray, a_safe: np.ndarray, lam: float) -> np.ndarray:
    """Interpolate RL action toward the safe fallback. g(lambda) = lambda in [0,1]."""
    lam = float(np.clip(lam, 0.0, 1.0))
    return (1.0 - lam) * np.asarray(a_rl) + lam * np.asarray(a_safe)
