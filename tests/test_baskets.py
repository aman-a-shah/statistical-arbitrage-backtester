import numpy as np

from stat_arb.baskets import discover_baskets
from stat_arb.data import MarketData
from stat_arb.statistics import johansen_trace_test


def test_johansen_trace_test_detects_rank_signal():
    rng = np.random.default_rng(61)
    base = np.cumsum(rng.normal(0, 1, 500))
    x = base + rng.normal(0, 0.05, 500)
    y = 1.2 * base + rng.normal(0, 0.05, 500)
    z = -0.8 * base + rng.normal(0, 0.05, 500)

    result = johansen_trace_test(np.column_stack([x, y, z]))

    assert result.eigenvalues.size == 3
    assert result.trace_statistics[0] > 0
    assert result.rank >= 1


def test_discover_baskets_returns_candidates():
    rng = np.random.default_rng(71)
    timestamps = np.arange(600, dtype="timedelta64[s]") + np.datetime64("2025-01-02T09:30:00")
    base = np.cumsum(rng.normal(0, 1, 600)) + 100.0
    prices = np.column_stack(
        [
            base + rng.normal(0, 0.03, 600),
            1.1 * base + rng.normal(0, 0.03, 600),
            0.9 * base + rng.normal(0, 0.03, 600),
        ]
    )
    data = MarketData(timestamps=timestamps, symbols=("A", "B", "C"), prices=prices)

    baskets = discover_baskets(data, basket_size=3, max_baskets=1)

    assert baskets
