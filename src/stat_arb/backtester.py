from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from stat_arb.analytics import PerformanceReport, compute_performance
from stat_arb.data import MarketData
from stat_arb.ou import zscore_from_ou
from stat_arb.research import PairModel


@dataclass(frozen=True)
class BacktestSettings:
    initial_cash: float = 1_000_000.0
    leg_notional: float = 100_000.0
    commission_per_share: float = 0.005
    half_spread_bps: float = 1.0
    slippage_bps: float = 0.5
    borrow_rate_annual: float = 0.03
    stop_z: float = 5.0
    rebalance_beta_drift: float = 0.20
    min_holding_events: int = 2
    periods_per_year: float = 252 * 6.5 * 60 * 60


@dataclass(frozen=True)
class BacktestResult:
    pair: PairModel
    equity: np.ndarray
    positions_y: np.ndarray
    positions_x: np.ndarray
    trade_pnls: np.ndarray
    events: np.ndarray
    report: PerformanceReport
    turnover: float


def run_pair_backtest(data: MarketData, pair: PairModel, settings: BacktestSettings | None = None) -> BacktestResult:
    settings = settings or BacktestSettings()
    price_x = data.prices[:, pair.x_index].astype(np.float64)
    price_y = data.prices[:, pair.y_index].astype(np.float64)
    spread = price_y - (pair.ols.alpha + pair.ols.beta * price_x)
    zscores = zscore_from_ou(spread, pair.ou).astype(np.float64)
    event_dt_years = np.full(data.n_events, 1.0 / settings.periods_per_year, dtype=np.float64)

    equity, pos_y, pos_x, trade_pnls, events, turnover = _run_loop(
        price_y,
        price_x,
        zscores,
        pair.ols.beta,
        settings.initial_cash,
        settings.leg_notional,
        pair.entry_z,
        pair.exit_z,
        settings.stop_z,
        settings.commission_per_share,
        settings.half_spread_bps / 10_000.0,
        settings.slippage_bps / 10_000.0,
        settings.borrow_rate_annual,
        event_dt_years,
        settings.min_holding_events,
    )
    trade_pnls = trade_pnls[np.isfinite(trade_pnls)]
    events = events[events >= 0]
    report = compute_performance(
        equity,
        trade_pnls=trade_pnls,
        turnover=turnover,
        periods_per_year=settings.periods_per_year,
    )
    return BacktestResult(
        pair=pair,
        equity=equity,
        positions_y=pos_y,
        positions_x=pos_x,
        trade_pnls=trade_pnls,
        events=events,
        report=report,
        turnover=turnover,
    )


@njit(cache=True)
def _exec_buy(price: float, shares: float, half_spread: float, slippage: float, commission: float) -> float:
    return shares * price * (1.0 + half_spread + slippage) + abs(shares) * commission


@njit(cache=True)
def _exec_sell(price: float, shares: float, half_spread: float, slippage: float, commission: float) -> float:
    return shares * price * (1.0 - half_spread - slippage) - abs(shares) * commission


@njit(cache=True)
def _run_loop(
    price_y: np.ndarray,
    price_x: np.ndarray,
    z: np.ndarray,
    beta: float,
    initial_cash: float,
    leg_notional: float,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    commission_per_share: float,
    half_spread: float,
    slippage: float,
    borrow_rate_annual: float,
    event_dt_years: np.ndarray,
    min_holding_events: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    n = price_y.size
    equity = np.empty(n, dtype=np.float64)
    pos_y_arr = np.empty(n, dtype=np.float64)
    pos_x_arr = np.empty(n, dtype=np.float64)
    trade_pnls = np.full(n, np.nan, dtype=np.float64)
    events = np.full(n, -1, dtype=np.int64)

    cash = initial_cash
    pos_y = 0.0
    pos_x = 0.0
    direction = 0
    entry_equity = initial_cash
    entry_i = -1
    trade_count = 0
    turnover = 0.0

    for i in range(n):
        short_notional = 0.0
        if pos_y < 0.0:
            short_notional += -pos_y * price_y[i]
        if pos_x < 0.0:
            short_notional += -pos_x * price_x[i]
        cash -= short_notional * borrow_rate_annual * event_dt_years[i]

        marked = cash + pos_y * price_y[i] + pos_x * price_x[i]
        should_exit = False
        if direction != 0 and i - entry_i >= min_holding_events:
            should_exit = abs(z[i]) <= exit_z or abs(z[i]) >= stop_z

        if should_exit:
            if pos_y > 0.0:
                cash += _exec_sell(price_y[i], pos_y, half_spread, slippage, commission_per_share)
            elif pos_y < 0.0:
                cash -= _exec_buy(price_y[i], -pos_y, half_spread, slippage, commission_per_share)
            if pos_x > 0.0:
                cash += _exec_sell(price_x[i], pos_x, half_spread, slippage, commission_per_share)
            elif pos_x < 0.0:
                cash -= _exec_buy(price_x[i], -pos_x, half_spread, slippage, commission_per_share)
            turnover += abs(pos_y) * price_y[i] + abs(pos_x) * price_x[i]
            exit_equity = cash
            trade_pnls[trade_count] = exit_equity - entry_equity
            events[trade_count] = i
            trade_count += 1
            pos_y = 0.0
            pos_x = 0.0
            direction = 0
            entry_i = -1
            marked = cash

        if direction == 0 and abs(z[i]) >= entry_z and abs(z[i]) < stop_z:
            direction = 1 if z[i] < 0.0 else -1
            y_shares = leg_notional / price_y[i]
            x_shares = abs(beta) * leg_notional / price_x[i]
            if direction == 1:
                cash -= _exec_buy(price_y[i], y_shares, half_spread, slippage, commission_per_share)
                cash += _exec_sell(price_x[i], x_shares, half_spread, slippage, commission_per_share)
                pos_y = y_shares
                pos_x = -x_shares
            else:
                cash += _exec_sell(price_y[i], y_shares, half_spread, slippage, commission_per_share)
                cash -= _exec_buy(price_x[i], x_shares, half_spread, slippage, commission_per_share)
                pos_y = -y_shares
                pos_x = x_shares
            turnover += y_shares * price_y[i] + x_shares * price_x[i]
            entry_equity = cash + pos_y * price_y[i] + pos_x * price_x[i]
            entry_i = i
            marked = entry_equity

        equity[i] = marked
        pos_y_arr[i] = pos_y
        pos_x_arr[i] = pos_x

    if direction != 0:
        i = n - 1
        if pos_y > 0.0:
            cash += _exec_sell(price_y[i], pos_y, half_spread, slippage, commission_per_share)
        elif pos_y < 0.0:
            cash -= _exec_buy(price_y[i], -pos_y, half_spread, slippage, commission_per_share)
        if pos_x > 0.0:
            cash += _exec_sell(price_x[i], pos_x, half_spread, slippage, commission_per_share)
        elif pos_x < 0.0:
            cash -= _exec_buy(price_x[i], -pos_x, half_spread, slippage, commission_per_share)
        turnover += abs(pos_y) * price_y[i] + abs(pos_x) * price_x[i]
        trade_pnls[trade_count] = cash - entry_equity
        events[trade_count] = i
        equity[i] = cash
        pos_y_arr[i] = 0.0
        pos_x_arr[i] = 0.0

    return equity, pos_y_arr, pos_x_arr, trade_pnls, events, turnover
