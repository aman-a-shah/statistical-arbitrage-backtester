from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MarketData:
    """Aligned intraday data matrix.

    prices has shape (n_events, n_symbols). Missing ticks are forward-filled so
    downstream research and execution receive one synchronized event stream.
    """

    timestamps: np.ndarray
    symbols: tuple[str, ...]
    prices: np.ndarray
    volumes: np.ndarray | None = None

    def window(self, start: int, stop: int) -> "MarketData":
        volumes = None if self.volumes is None else self.volumes[start:stop].copy()
        return MarketData(
            timestamps=self.timestamps[start:stop].copy(),
            symbols=self.symbols,
            prices=self.prices[start:stop].copy(),
            volumes=volumes,
        )

    @property
    def n_events(self) -> int:
        return int(self.prices.shape[0])

    @property
    def n_symbols(self) -> int:
        return int(self.prices.shape[1])


def load_tick_csv(path: str | Path) -> MarketData:
    """Load raw ticks from CSV and align them into a price matrix.

    Expected columns: timestamp, symbol, price. An optional volume column is
    supported. Timestamps are sorted lexicographically, which works for ISO-8601.
    """

    rows: list[tuple[str, str, float, float]] = []
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "symbol", "price"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {sorted(missing)}")
        for row in reader:
            rows.append(
                (
                    row["timestamp"],
                    row["symbol"],
                    float(row["price"]),
                    float(row.get("volume") or 0.0),
                )
            )

    if not rows:
        raise ValueError("CSV has no tick rows")

    timestamps = np.array(sorted({r[0] for r in rows}), dtype="datetime64[ns]")
    symbols = tuple(sorted({r[1] for r in rows}))
    ts_index = {str(ts): i for i, ts in enumerate(timestamps.astype("datetime64[ns]"))}
    sym_index = {symbol: i for i, symbol in enumerate(symbols)}

    prices = np.full((len(timestamps), len(symbols)), np.nan, dtype=np.float64)
    volumes = np.zeros_like(prices)
    for timestamp, symbol, price, volume in rows:
        i = ts_index[str(np.datetime64(timestamp, "ns"))]
        j = sym_index[symbol]
        prices[i, j] = price
        volumes[i, j] += volume

    _forward_fill_inplace(prices)
    if np.isnan(prices).any():
        raise ValueError("at least one symbol has no initial price before forward fill")

    return MarketData(timestamps=timestamps, symbols=symbols, prices=prices, volumes=volumes)


def _forward_fill_inplace(values: np.ndarray) -> None:
    for col in range(values.shape[1]):
        last = np.nan
        for row in range(values.shape[0]):
            if np.isnan(values[row, col]):
                values[row, col] = last
            else:
                last = values[row, col]


def generate_synthetic_market_data(
    n_events: int = 20_000,
    n_pairs: int = 4,
    n_noise_assets: int = 4,
    seed: int = 7,
) -> MarketData:
    """Create a realistic synthetic intraday universe with known cointegrated pairs."""

    if n_events < 100:
        raise ValueError("n_events must be at least 100")
    rng = np.random.default_rng(seed)
    timestamps = np.arange(n_events, dtype="timedelta64[s]") + np.datetime64("2025-01-02T09:30:00")

    prices: list[np.ndarray] = []
    symbols: list[str] = []
    for idx in range(n_pairs):
        base_returns = rng.normal(0.00001, 0.0015, size=n_events)
        base = 80.0 + idx * 11.0 + np.cumsum(base_returns)
        base = np.exp(np.log(base[0]) + np.cumsum(base_returns))

        theta = rng.uniform(0.03, 0.09)
        mu = rng.normal(0.0, 0.03)
        sigma = rng.uniform(0.015, 0.045)
        spread = np.empty(n_events, dtype=np.float64)
        spread[0] = mu
        for t in range(1, n_events):
            spread[t] = spread[t - 1] + theta * (mu - spread[t - 1]) + sigma * rng.normal()

        beta = rng.uniform(0.75, 1.25)
        alpha = rng.normal(0.0, 0.4)
        hedge = beta * base + alpha + spread
        prices.extend([base, hedge])
        symbols.extend([f"PAIR{idx}_X", f"PAIR{idx}_Y"])

    for idx in range(n_noise_assets):
        returns = rng.normal(0.00002, 0.0025, size=n_events)
        price = np.exp(np.log(50 + 7 * idx) + np.cumsum(returns))
        prices.append(price)
        symbols.append(f"NOISE{idx}")

    matrix = np.column_stack(prices)
    volumes = rng.integers(10_000, 250_000, size=matrix.shape).astype(np.float64)
    return MarketData(timestamps=timestamps, symbols=tuple(symbols), prices=matrix, volumes=volumes)
