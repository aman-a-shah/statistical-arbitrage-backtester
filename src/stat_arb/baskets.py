from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from stat_arb.data import MarketData
from stat_arb.statistics import JohansenResult, johansen_trace_test


@dataclass(frozen=True)
class BasketModel:
    symbols: tuple[str, ...]
    indices: tuple[int, ...]
    johansen: JohansenResult


def discover_baskets(data: MarketData, basket_size: int = 3, max_baskets: int | None = None) -> tuple[BasketModel, ...]:
    if basket_size < 3:
        raise ValueError("basket_size must be at least 3")
    baskets: list[BasketModel] = []
    combos = list(combinations(range(data.n_symbols), basket_size))
    if max_baskets is not None:
        combos = combos[:max_baskets]
    for indices in combos:
        values = data.prices[:, indices]
        if not np.all(np.isfinite(values)):
            continue
        try:
            result = johansen_trace_test(values)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if result.rank > 0:
            baskets.append(BasketModel(tuple(data.symbols[i] for i in indices), tuple(indices), result))
    return tuple(sorted(baskets, key=lambda b: b.johansen.trace_statistics[0], reverse=True))
