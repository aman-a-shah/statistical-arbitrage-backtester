from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from stat_arb.data import MarketData
from stat_arb.ou import OUParams, fit_ou_mle, optimize_thresholds
from stat_arb.statistics import ADFResult, OLSResult, adf_test, benjamini_hochberg, bonferroni, ols_hedge


@dataclass(frozen=True)
class ResearchConfig:
    adf_alpha: float = 0.05
    adf_lags: int = 1
    min_r_squared: float = 0.65
    max_half_life: float = 500.0
    correction: str = "bh"
    max_pairs: int | None = None


@dataclass(frozen=True)
class PairModel:
    x_symbol: str
    y_symbol: str
    x_index: int
    y_index: int
    ols: OLSResult
    adf: ADFResult
    ou: OUParams
    entry_z: float
    exit_z: float
    threshold_score: float
    accepted: bool

    @property
    def name(self) -> str:
        return f"{self.y_symbol}/{self.x_symbol}"


@dataclass(frozen=True)
class ResearchResult:
    pairs: tuple[PairModel, ...]
    tested_pairs: int
    accepted_pairs: int
    correction: str


def discover_pairs(data: MarketData, config: ResearchConfig | None = None) -> ResearchResult:
    config = config or ResearchConfig()
    candidates: list[PairModel] = []
    pvalues: list[float] = []

    pair_iter = list(combinations(range(data.n_symbols), 2))
    if config.max_pairs is not None:
        pair_iter = pair_iter[: config.max_pairs]

    for x_idx, y_idx in pair_iter:
        x = data.prices[:, x_idx]
        y = data.prices[:, y_idx]
        if not (_is_usable_price_series(x) and _is_usable_price_series(y)):
            continue
        try:
            ols = ols_hedge(y, x)
            if ols.r_squared < config.min_r_squared:
                continue
            adf = adf_test(ols.residuals, max_lag=config.adf_lags)
            ou = fit_ou_mle(ols.residuals)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        if not np.isfinite(ou.half_life) or ou.half_life > config.max_half_life:
            continue
        entry_z, exit_z, score = optimize_thresholds(ou)
        candidates.append(
            PairModel(
                x_symbol=data.symbols[x_idx],
                y_symbol=data.symbols[y_idx],
                x_index=x_idx,
                y_index=y_idx,
                ols=ols,
                adf=adf,
                ou=ou,
                entry_z=entry_z,
                exit_z=exit_z,
                threshold_score=score,
                accepted=False,
            )
        )
        pvalues.append(adf.pvalue)

    if not candidates:
        return ResearchResult(tuple(), tested_pairs=len(pair_iter), accepted_pairs=0, correction=config.correction)

    pvalue_array = np.array(pvalues)
    correction = config.correction.lower()
    if correction == "bonferroni":
        keep = bonferroni(pvalue_array, alpha=config.adf_alpha)
    elif correction in {"bh", "fdr", "benjamini-hochberg"}:
        keep = benjamini_hochberg(pvalue_array, alpha=config.adf_alpha)
    elif correction == "none":
        keep = pvalue_array <= config.adf_alpha
    else:
        raise ValueError("correction must be 'bh', 'bonferroni', or 'none'")

    accepted_pairs: list[PairModel] = []
    all_pairs: list[PairModel] = []
    for candidate, accepted in zip(candidates, keep, strict=True):
        updated = PairModel(
            x_symbol=candidate.x_symbol,
            y_symbol=candidate.y_symbol,
            x_index=candidate.x_index,
            y_index=candidate.y_index,
            ols=candidate.ols,
            adf=candidate.adf,
            ou=candidate.ou,
            entry_z=candidate.entry_z,
            exit_z=candidate.exit_z,
            threshold_score=candidate.threshold_score,
            accepted=bool(accepted),
        )
        all_pairs.append(updated)
        if accepted:
            accepted_pairs.append(updated)

    ranked = sorted(all_pairs, key=lambda p: (not p.accepted, p.adf.pvalue, -p.threshold_score))
    return ResearchResult(
        pairs=tuple(ranked),
        tested_pairs=len(pair_iter),
        accepted_pairs=len(accepted_pairs),
        correction=config.correction,
    )


def _is_usable_price_series(values: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(values)) and np.all(values > 0) and np.std(values) > 1e-9)
