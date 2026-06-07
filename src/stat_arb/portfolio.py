from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stat_arb.data import MarketData
from stat_arb.research import PairModel


@dataclass(frozen=True)
class PortfolioConfig:
    max_gross_leverage: float = 1.5
    max_pair_weight: float = 0.35
    max_sector_weight: float = 0.50
    max_pair_correlation: float = 0.80
    volatility_target: float = 0.10


@dataclass(frozen=True)
class PairAllocation:
    pair: PairModel
    capital: float
    leg_notional: float
    weight: float
    expected_score: float


@dataclass(frozen=True)
class PortfolioAllocation:
    allocations: tuple[PairAllocation, ...]
    gross_exposure: float
    net_beta_proxy: float
    rejected_pairs: tuple[str, ...]


def allocate_pairs(
    data: MarketData,
    pairs: tuple[PairModel, ...],
    capital: float,
    config: PortfolioConfig | None = None,
) -> PortfolioAllocation:
    config = config or PortfolioConfig()
    if not pairs or capital <= 0:
        return PortfolioAllocation(tuple(), 0.0, 0.0, tuple(pair.name for pair in pairs))

    selected: list[PairModel] = []
    rejected: list[str] = []
    selected_spreads: list[np.ndarray] = []
    for pair in pairs:
        spread = data.prices[:, pair.y_index] - (pair.ols.alpha + pair.ols.beta * data.prices[:, pair.x_index])
        if _is_too_correlated(spread, selected_spreads, config.max_pair_correlation):
            rejected.append(pair.name)
            continue
        selected.append(pair)
        selected_spreads.append(spread)

    if not selected:
        return PortfolioAllocation(tuple(), 0.0, 0.0, tuple(rejected))

    scores = np.array([_pair_score(pair) for pair in selected], dtype=np.float64)
    scores = np.maximum(scores, 1e-12)
    weights = scores / np.sum(scores)
    weights = _cap_weights(weights, config.max_pair_weight)
    weights = _cap_sector_weights(weights, selected, config.max_sector_weight)

    gross_budget = capital * config.max_gross_leverage
    allocations: list[PairAllocation] = []
    gross = 0.0
    net_beta = 0.0
    for pair, weight, score in zip(selected, weights, scores, strict=True):
        pair_capital = capital * float(weight)
        leg_notional = min(pair_capital * 0.5, gross_budget * float(weight) / 2.0)
        gross += 2.0 * leg_notional
        net_beta += float(weight) * (1.0 - abs(pair.ols.beta))
        allocations.append(
            PairAllocation(
                pair=pair,
                capital=pair_capital,
                leg_notional=leg_notional,
                weight=float(weight),
                expected_score=float(score),
            )
        )
    return PortfolioAllocation(tuple(allocations), gross_exposure=gross, net_beta_proxy=float(net_beta), rejected_pairs=tuple(rejected))


def _pair_score(pair: PairModel) -> float:
    p_penalty = -np.log10(max(pair.adf.pvalue, 1e-16))
    half_life_penalty = 1.0 / max(pair.ou.half_life, 1.0)
    stability_bonus = 1.0
    if pair.stability is not None:
        stability_bonus = 1.0 / (1.0 + pair.stability.theta_cv + pair.stability.beta_cv)
    uncertainty_penalty = 1.0
    if pair.uncertainty is not None:
        uncertainty_penalty = 1.0 / (1.0 + abs(pair.uncertainty.beta_se))
    return max(pair.threshold_score, 0.0) * p_penalty * half_life_penalty * stability_bonus * uncertainty_penalty


def _is_too_correlated(candidate: np.ndarray, selected: list[np.ndarray], threshold: float) -> bool:
    candidate_std = np.std(candidate)
    if candidate_std <= 1e-12:
        return True
    for spread in selected:
        if np.std(spread) <= 1e-12:
            continue
        corr = float(np.corrcoef(candidate, spread)[0, 1])
        if np.isfinite(corr) and abs(corr) >= threshold:
            return True
    return False


def _cap_weights(weights: np.ndarray, cap: float) -> np.ndarray:
    capped = np.minimum(weights, cap)
    leftover = 1.0 - float(np.sum(capped))
    while leftover > 1e-12:
        room = capped < cap - 1e-12
        if not np.any(room):
            break
        add = leftover / int(np.sum(room))
        capped[room] = np.minimum(capped[room] + add, cap)
        new_leftover = 1.0 - float(np.sum(capped))
        if abs(new_leftover - leftover) < 1e-12:
            break
        leftover = new_leftover
    total = float(np.sum(capped))
    return capped / total if total > 0 else weights


def _cap_sector_weights(weights: np.ndarray, pairs: list[PairModel], cap: float) -> np.ndarray:
    adjusted = weights.copy()
    sectors = [pair.sector_y if pair.sector_y != "UNKNOWN" else pair.sector_x for pair in pairs]
    for sector in sorted(set(sectors)):
        idx = np.array([s == sector for s in sectors])
        sector_weight = float(np.sum(adjusted[idx]))
        if sector_weight > cap:
            adjusted[idx] *= cap / sector_weight
    total = float(np.sum(adjusted))
    return adjusted / total if total > 0 else weights
