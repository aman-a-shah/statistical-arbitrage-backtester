from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stat_arb.analytics import PerformanceReport, compute_performance
from stat_arb.backtester import BacktestResult, BacktestSettings, run_pair_backtest
from stat_arb.data import MarketData
from stat_arb.portfolio import PortfolioAllocation, PortfolioConfig, allocate_pairs
from stat_arb.research import PairModel, ResearchConfig, ResearchResult, discover_pairs


@dataclass(frozen=True)
class WalkForwardConfig:
    train_events: int = 8_000
    test_events: int = 2_000
    step_events: int = 2_000
    max_pairs_per_window: int = 3
    research: ResearchConfig = ResearchConfig()
    backtest: BacktestSettings = BacktestSettings()
    portfolio: PortfolioConfig = PortfolioConfig()
    portfolio_drawdown_stop: float = 0.12


@dataclass(frozen=True)
class WalkForwardSlice:
    train_start: int
    train_stop: int
    test_start: int
    test_stop: int
    research: ResearchResult
    selected_pairs: tuple[PairModel, ...]
    allocation: PortfolioAllocation
    backtests: tuple[BacktestResult, ...]


@dataclass(frozen=True)
class WalkForwardResult:
    slices: tuple[WalkForwardSlice, ...]
    equity: np.ndarray
    report: PerformanceReport


def run_walk_forward(data: MarketData, config: WalkForwardConfig | None = None) -> WalkForwardResult:
    config = config or WalkForwardConfig()
    slices: list[WalkForwardSlice] = []
    combined_equity: list[float] = [config.backtest.initial_cash]
    trade_pnls: list[float] = []
    total_turnover = 0.0

    start = 0
    while start + config.train_events + config.test_events <= data.n_events:
        train_start = start
        train_stop = start + config.train_events
        test_start = train_stop
        test_stop = test_start + config.test_events

        train_data = data.window(train_start, train_stop)
        test_data = data.window(test_start, test_stop)
        research = discover_pairs(train_data, config.research)
        selected = tuple(p for p in research.pairs if p.accepted)[: config.max_pairs_per_window]
        allocation = allocate_pairs(train_data, selected, combined_equity[-1], config.portfolio)
        backtests: list[BacktestResult] = []
        if allocation.allocations:
            for pair_allocation in allocation.allocations:
                pair = pair_allocation.pair
                pair_settings = BacktestSettings(
                    initial_cash=pair_allocation.capital,
                    leg_notional=min(config.backtest.leg_notional, pair_allocation.leg_notional),
                    commission_per_share=config.backtest.commission_per_share,
                    half_spread_bps=config.backtest.half_spread_bps,
                    slippage_bps=config.backtest.slippage_bps,
                    borrow_rate_annual=config.backtest.borrow_rate_annual,
                    stop_z=config.backtest.stop_z,
                    max_pair_drawdown=config.backtest.max_pair_drawdown,
                    borrow_recall_z=config.backtest.borrow_recall_z,
                    rebalance_beta_drift=config.backtest.rebalance_beta_drift,
                    min_holding_events=config.backtest.min_holding_events,
                    latency_events=config.backtest.latency_events,
                    impact_bps_per_adv=config.backtest.impact_bps_per_adv,
                    max_volume_participation=config.backtest.max_volume_participation,
                    periods_per_year=config.backtest.periods_per_year,
                )
                backtest = run_pair_backtest(test_data, pair, pair_settings)
                backtests.append(backtest)
                trade_pnls.extend(float(x) for x in backtest.trade_pnls)
                total_turnover += backtest.turnover
            slice_equity = np.sum([bt.equity for bt in backtests], axis=0)
        else:
            slice_equity = np.full(test_data.n_events, combined_equity[-1], dtype=np.float64)

        slice_equity = _apply_portfolio_drawdown_stop(slice_equity, config.portfolio_drawdown_stop)

        offset = combined_equity[-1] - slice_equity[0]
        adjusted = slice_equity + offset
        combined_equity.extend(float(x) for x in adjusted[1:])
        slices.append(
            WalkForwardSlice(
                train_start=train_start,
                train_stop=train_stop,
                test_start=test_start,
                test_stop=test_stop,
                research=research,
                selected_pairs=selected,
                allocation=allocation,
                backtests=tuple(backtests),
            )
        )
        start += config.step_events

    equity = np.asarray(combined_equity, dtype=np.float64)
    report = compute_performance(
        equity,
        trade_pnls=np.asarray(trade_pnls, dtype=np.float64),
        turnover=total_turnover,
        periods_per_year=config.backtest.periods_per_year,
    )
    return WalkForwardResult(slices=tuple(slices), equity=equity, report=report)


def _apply_portfolio_drawdown_stop(equity: np.ndarray, drawdown_stop: float) -> np.ndarray:
    if equity.size == 0:
        return equity
    adjusted = equity.copy()
    peak = float(adjusted[0])
    for idx in range(adjusted.size):
        peak = max(peak, float(adjusted[idx]))
        if adjusted[idx] / max(peak, 1e-12) - 1.0 <= -drawdown_stop:
            adjusted[idx:] = adjusted[idx]
            break
    return adjusted
