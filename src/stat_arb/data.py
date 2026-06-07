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
    bids: np.ndarray | None = None
    asks: np.ndarray | None = None
    sectors: tuple[str, ...] | None = None

    def window(self, start: int, stop: int) -> "MarketData":
        volumes = None if self.volumes is None else self.volumes[start:stop].copy()
        bids = None if self.bids is None else self.bids[start:stop].copy()
        asks = None if self.asks is None else self.asks[start:stop].copy()
        return MarketData(
            timestamps=self.timestamps[start:stop].copy(),
            symbols=self.symbols,
            prices=self.prices[start:stop].copy(),
            volumes=volumes,
            bids=bids,
            asks=asks,
            sectors=self.sectors,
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


def load_quote_csv(path: str | Path) -> MarketData:
    """Load aligned quote data from CSV.

    Expected columns: timestamp, symbol, bid, ask. Optional columns: volume,
    sector. The mid price is used for research while bid/ask arrays are passed
    to the execution simulator for adverse-side fills.
    """

    rows: list[tuple[str, str, float, float, float, str]] = []
    sector_map: dict[str, str] = {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "symbol", "bid", "ask"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {sorted(missing)}")
        for row in reader:
            symbol = row["symbol"]
            bid = float(row["bid"])
            ask = float(row["ask"])
            if bid <= 0 or ask <= 0 or bid > ask:
                raise ValueError(f"invalid quote for {symbol}: bid={bid} ask={ask}")
            sector = row.get("sector") or "UNKNOWN"
            rows.append((row["timestamp"], symbol, bid, ask, float(row.get("volume") or 0.0), sector))
            sector_map.setdefault(symbol, sector)

    if not rows:
        raise ValueError("CSV has no quote rows")

    timestamps = np.array(sorted({r[0] for r in rows}), dtype="datetime64[ns]")
    symbols = tuple(sorted({r[1] for r in rows}))
    ts_index = {str(ts): i for i, ts in enumerate(timestamps.astype("datetime64[ns]"))}
    sym_index = {symbol: i for i, symbol in enumerate(symbols)}
    bids = np.full((len(timestamps), len(symbols)), np.nan, dtype=np.float64)
    asks = np.full_like(bids, np.nan)
    volumes = np.zeros_like(bids)
    for timestamp, symbol, bid, ask, volume, _sector in rows:
        i = ts_index[str(np.datetime64(timestamp, "ns"))]
        j = sym_index[symbol]
        bids[i, j] = bid
        asks[i, j] = ask
        volumes[i, j] += volume

    _forward_fill_inplace(bids)
    _forward_fill_inplace(asks)
    if np.isnan(bids).any() or np.isnan(asks).any():
        raise ValueError("at least one symbol has no initial quote before forward fill")
    prices = (bids + asks) / 2.0
    sectors = tuple(sector_map.get(symbol, "UNKNOWN") for symbol in symbols)
    return MarketData(timestamps=timestamps, symbols=symbols, prices=prices, volumes=volumes, bids=bids, asks=asks, sectors=sectors)


def load_polygon_aggregate_csv(path: str | Path) -> MarketData:
    """Load a Polygon-style aggregate export.

    Accepted columns are timestamp, symbol, close, and optional volume. This is
    deliberately a file adapter instead of a downloader so research runs remain
    reproducible and do not depend on live credentials.
    """

    rows: list[tuple[str, str, float, float]] = []
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "symbol", "close"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {sorted(missing)}")
        for row in reader:
            rows.append((row["timestamp"], row["symbol"], float(row["close"]), float(row.get("volume") or 0.0)))
    return _matrix_from_rows(rows)


def _matrix_from_rows(rows: list[tuple[str, str, float, float]]) -> MarketData:
    if not rows:
        raise ValueError("CSV has no rows")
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
    half_spread = np.maximum(matrix * 0.00008, 0.005)
    bids = matrix - half_spread
    asks = matrix + half_spread
    volumes = rng.integers(10_000, 250_000, size=matrix.shape).astype(np.float64)
    sectors = tuple("PAIR_SECTOR" if symbol.startswith("PAIR") else "NOISE_SECTOR" for symbol in symbols)
    return MarketData(timestamps=timestamps, symbols=tuple(symbols), prices=matrix, volumes=volumes, bids=bids, asks=asks, sectors=sectors)
