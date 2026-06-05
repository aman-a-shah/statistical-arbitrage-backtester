from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class OUParams:
    theta: float
    mu: float
    sigma: float
    phi: float
    residual_std: float
    equilibrium_std: float
    half_life: float


def fit_ou_mle(spread: np.ndarray, dt: float = 1.0) -> OUParams:
    """Fit OU parameters through the exact discrete AR(1) transition."""

    x = np.asarray(spread, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 5:
        raise ValueError("spread is too short for OU fitting")

    prev = x[:-1]
    nxt = x[1:]
    design = np.column_stack((np.ones_like(prev), prev))
    intercept, phi = np.linalg.lstsq(design, nxt, rcond=None)[0]
    phi = float(np.clip(phi, 1e-6, 0.999999))
    theta = float(-math.log(phi) / dt)
    mu = float(intercept / (1.0 - phi))
    errors = nxt - (intercept + phi * prev)
    residual_std = float(np.std(errors, ddof=1))
    sigma = float(residual_std * math.sqrt((2.0 * theta) / (1.0 - phi**2)))
    equilibrium_std = float(sigma / math.sqrt(2.0 * theta)) if theta > 0 else float("inf")
    half_life = float(math.log(2.0) / theta) if theta > 0 else float("inf")
    return OUParams(
        theta=theta,
        mu=mu,
        sigma=sigma,
        phi=phi,
        residual_std=residual_std,
        equilibrium_std=equilibrium_std,
        half_life=half_life,
    )


def zscore_from_ou(spread: np.ndarray, params: OUParams) -> np.ndarray:
    if params.equilibrium_std <= 0 or not np.isfinite(params.equilibrium_std):
        raise ValueError("OU equilibrium standard deviation is invalid")
    return (np.asarray(spread, dtype=np.float64) - params.mu) / params.equilibrium_std


def optimize_thresholds(
    params: OUParams,
    execution_cost_z: float = 0.10,
    entry_grid: np.ndarray | None = None,
    exit_grid: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Choose z-score thresholds by maximizing a simple OU profit-rate proxy."""

    entry_values = np.asarray(entry_grid if entry_grid is not None else np.linspace(1.25, 3.5, 19))
    exit_values = np.asarray(exit_grid if exit_grid is not None else np.linspace(0.0, 1.0, 11))
    best_score = -np.inf
    best = (2.0, 0.25)
    for entry in entry_values:
        for exit_ in exit_values:
            if exit_ >= entry:
                continue
            target = max(exit_, 0.05)
            expected_hold = max(np.log(entry / target) / max(params.theta, 1e-9), 1.0)
            gross_z = entry - exit_
            score = (gross_z - execution_cost_z) / expected_hold
            if score > best_score:
                best_score = float(score)
                best = (float(entry), float(exit_))
    return best[0], best[1], best_score
