from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class OLSResult:
    alpha: float
    beta: float
    residuals: np.ndarray
    r_squared: float


@dataclass(frozen=True)
class ADFResult:
    statistic: float
    pvalue: float
    lag_count: int


@dataclass(frozen=True)
class JohansenResult:
    eigenvalues: np.ndarray
    trace_statistics: np.ndarray
    rank: int


def ols_hedge(y: np.ndarray, x: np.ndarray) -> OLSResult:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if y.shape != x.shape or y.ndim != 1:
        raise ValueError("x and y must be one-dimensional arrays with matching shape")
    design = np.column_stack((np.ones_like(x), x))
    alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - (alpha + beta * x)
    total = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1.0 - float(np.sum(residuals**2) / total) if total > 0 else 0.0
    return OLSResult(float(alpha), float(beta), residuals, r_squared)


# MacKinnon (1994, 2010) response-surface coefficients for the asymptotic
# p-value of the Dickey-Fuller statistic in the constant-only ("c") case with
# a single series (N=1). These reproduce statsmodels' `mackinnonp(stat, "c", 1)`
# without pulling in the dependency. Under the unit-root null the DF statistic
# does NOT follow Student-t, so a t-distribution p-value would badly overstate
# significance (its 5% critical value is ~-1.65 versus the true ~-2.86).
_MACKINNON_TAU_MAX_C = 2.74
_MACKINNON_TAU_MIN_C = -18.83
_MACKINNON_TAU_STAR_C = -1.61
# Coefficients are ordered lowest-degree first for numpy polynomial evaluation.
_MACKINNON_SMALL_P_C = (2.1659, 1.4412, 0.038269)
_MACKINNON_LARGE_P_C = (1.7339, 0.93202, -0.12745, -0.010368)


def mackinnon_pvalue(statistic: float) -> float:
    """Asymptotic Dickey-Fuller p-value via the MacKinnon response surface.

    Uses the constant-only regression coefficients (N=1). Statistics outside the
    tabulated support clamp to the corresponding probability bound.
    """

    if statistic > _MACKINNON_TAU_MAX_C:
        return 1.0
    if statistic < _MACKINNON_TAU_MIN_C:
        return 0.0
    coefs = _MACKINNON_SMALL_P_C if statistic <= _MACKINNON_TAU_STAR_C else _MACKINNON_LARGE_P_C
    fitted = float(np.polynomial.polynomial.polyval(statistic, coefs))
    return float(stats.norm.cdf(fitted))


def adf_test(series: np.ndarray, max_lag: int = 1) -> ADFResult:
    """Augmented Dickey-Fuller test using an explicit OLS regression.

    The regression includes a constant ("c" specification). The p-value is the
    MacKinnon (1994, 2010) asymptotic response-surface approximation of the
    Dickey-Fuller distribution -- the correct reference distribution under the
    unit-root null -- computed without external econometrics dependencies.
    """

    values = np.asarray(series, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < max(20, max_lag + 5):
        raise ValueError("series is too short for ADF test")

    dy = np.diff(values)
    y_lag = values[:-1]
    rows = dy.size - max_lag
    if rows <= 3:
        raise ValueError("max_lag leaves too few observations")

    response = dy[max_lag:]
    columns = [np.ones(rows), y_lag[max_lag:]]
    for lag in range(1, max_lag + 1):
        columns.append(dy[max_lag - lag : dy.size - lag])
    design = np.column_stack(columns)
    params, _, _, _ = np.linalg.lstsq(design, response, rcond=None)
    residuals = response - design @ params
    dof = max(1, rows - design.shape[1])
    sigma2 = float((residuals @ residuals) / dof)
    cov = sigma2 * np.linalg.pinv(design.T @ design)
    gamma_se = float(np.sqrt(max(cov[1, 1], 1e-18)))
    statistic = float(params[1] / gamma_se)
    pvalue = mackinnon_pvalue(statistic)
    return ADFResult(statistic=statistic, pvalue=pvalue, lag_count=max_lag)


def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(pvalues)
    sorted_p = pvalues[order]
    n = len(sorted_p)
    keep_sorted = np.zeros(n, dtype=bool)
    passing = np.where(sorted_p <= alpha * (np.arange(1, n + 1) / n))[0]
    if passing.size:
        keep_sorted[: passing[-1] + 1] = True
    keep = np.zeros(n, dtype=bool)
    keep[order] = keep_sorted
    return keep


def bonferroni(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    if pvalues.size == 0:
        return np.zeros(0, dtype=bool)
    return pvalues <= alpha / pvalues.size


def johansen_trace_test(values: np.ndarray, rank_threshold: float = 0.02) -> JohansenResult:
    """Small dependency-free Johansen trace diagnostic for baskets.

    This estimates canonical correlations between differenced series and lagged
    levels after demeaning. It returns trace statistics and an approximate rank
    based on eigenvalues above rank_threshold. For production-grade critical
    values, compare these statistics with MacKinnon-Haug-Michelis tables or use
    statsmodels when available.
    """

    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("values must have shape (n_observations, n_assets) with at least two assets")
    if matrix.shape[0] < matrix.shape[1] * 10:
        raise ValueError("not enough observations for Johansen diagnostic")
    delta = np.diff(matrix, axis=0)
    lagged = matrix[:-1]
    delta = delta - np.mean(delta, axis=0)
    lagged = lagged - np.mean(lagged, axis=0)
    t = delta.shape[0]
    s00 = delta.T @ delta / t
    s11 = lagged.T @ lagged / t
    s01 = delta.T @ lagged / t
    s10 = s01.T
    middle = np.linalg.pinv(s11) @ s10 @ np.linalg.pinv(s00) @ s01
    eigenvalues = np.sort(np.real(np.linalg.eigvals(middle)))[::-1]
    eigenvalues = np.clip(eigenvalues, 0.0, 0.999999)
    trace_statistics = np.empty_like(eigenvalues)
    for idx in range(eigenvalues.size):
        trace_statistics[idx] = -t * np.sum(np.log(1.0 - eigenvalues[idx:]))
    rank = int(np.sum(eigenvalues > rank_threshold))
    return JohansenResult(eigenvalues=eigenvalues, trace_statistics=trace_statistics, rank=rank)
