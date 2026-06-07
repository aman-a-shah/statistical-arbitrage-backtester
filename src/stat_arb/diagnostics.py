from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from stat_arb.ou import OUParams, fit_ou_mle
from stat_arb.statistics import adf_test


@dataclass(frozen=True)
class ParameterUncertainty:
    beta_se: float
    alpha_se: float
    theta_se: float
    mu_se: float
    sigma_se: float


@dataclass(frozen=True)
class StructuralBreakReport:
    max_chow_f: float
    max_chow_pvalue: float
    cusum_stat: float
    rolling_adf_min_pvalue: float
    rolling_adf_max_pvalue: float
    regime_break: bool


@dataclass(frozen=True)
class StabilityReport:
    theta_cv: float
    beta_cv: float
    mean_abs_mu_shift: float
    stable: bool


def ols_parameter_uncertainty(y: np.ndarray, x: np.ndarray, residuals: np.ndarray, ou: OUParams) -> ParameterUncertainty:
    design = np.column_stack((np.ones_like(x), x))
    dof = max(1, len(y) - design.shape[1])
    sigma2 = float((residuals @ residuals) / dof)
    cov = sigma2 * np.linalg.pinv(design.T @ design)
    alpha_se = float(np.sqrt(max(cov[0, 0], 0.0)))
    beta_se = float(np.sqrt(max(cov[1, 1], 0.0)))
    n = max(1, len(residuals))
    theta_se = float(max(ou.theta, 1e-12) / math.sqrt(n))
    mu_se = float(ou.equilibrium_std / math.sqrt(n)) if np.isfinite(ou.equilibrium_std) else float("inf")
    sigma_se = float(ou.sigma / math.sqrt(2.0 * n))
    return ParameterUncertainty(beta_se=beta_se, alpha_se=alpha_se, theta_se=theta_se, mu_se=mu_se, sigma_se=sigma_se)


def structural_break_report(
    spread: np.ndarray,
    rolling_window: int = 250,
    min_segment: int = 100,
    adf_lags: int = 1,
    alpha: float = 0.05,
) -> StructuralBreakReport:
    values = np.asarray(spread, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < max(rolling_window + 5, min_segment * 2):
        return StructuralBreakReport(0.0, 1.0, 0.0, 1.0, 1.0, False)

    max_f = 0.0
    max_p = 1.0
    x = np.arange(values.size, dtype=np.float64)
    full_sse = _trend_sse(values, x)
    k = 2
    for split in range(min_segment, values.size - min_segment, max(1, values.size // 20)):
        left_sse = _trend_sse(values[:split], x[:split])
        right_sse = _trend_sse(values[split:], x[split:])
        numerator = max((full_sse - (left_sse + right_sse)) / k, 0.0)
        denominator = max((left_sse + right_sse) / max(1, values.size - 2 * k), 1e-18)
        f_stat = float(numerator / denominator)
        pvalue = float(1.0 / (1.0 + f_stat))
        if f_stat > max_f:
            max_f = f_stat
            max_p = pvalue

    centered = values - np.mean(values)
    denom = max(np.std(centered, ddof=1) * math.sqrt(values.size), 1e-18)
    cusum_stat = float(np.max(np.abs(np.cumsum(centered))) / denom)

    pvalues: list[float] = []
    step = max(1, rolling_window // 4)
    for start in range(0, values.size - rolling_window + 1, step):
        try:
            pvalues.append(adf_test(values[start : start + rolling_window], max_lag=adf_lags).pvalue)
        except ValueError:
            continue
    if not pvalues:
        min_p = max_p_adf = 1.0
    else:
        min_p = float(np.min(pvalues))
        max_p_adf = float(np.max(pvalues))
    regime_break = bool(max_p < alpha or cusum_stat > 1.5 or max_p_adf > alpha)
    return StructuralBreakReport(max_f, max_p, cusum_stat, min_p, max_p_adf, regime_break)


def rolling_stability(spread: np.ndarray, betas: np.ndarray | None = None, windows: int = 4) -> StabilityReport:
    values = np.asarray(spread, dtype=np.float64)
    chunks = [chunk for chunk in np.array_split(values, windows) if chunk.size >= 20]
    if len(chunks) < 2:
        return StabilityReport(0.0, 0.0, 0.0, True)
    params = [fit_ou_mle(chunk) for chunk in chunks]
    theta = np.array([p.theta for p in params])
    mu = np.array([p.mu for p in params])
    theta_cv = float(np.std(theta) / max(abs(np.mean(theta)), 1e-12))
    mean_abs_mu_shift = float(np.mean(np.abs(np.diff(mu))))
    if betas is None or len(betas) < 2:
        beta_cv = 0.0
    else:
        beta_values = np.asarray(betas, dtype=np.float64)
        beta_cv = float(np.std(beta_values) / max(abs(np.mean(beta_values)), 1e-12))
    return StabilityReport(theta_cv=theta_cv, beta_cv=beta_cv, mean_abs_mu_shift=mean_abs_mu_shift, stable=theta_cv < 1.0 and beta_cv < 0.5)


def _trend_sse(y: np.ndarray, x: np.ndarray) -> float:
    design = np.column_stack((np.ones_like(x), x))
    params = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ params
    return float(residuals @ residuals)
