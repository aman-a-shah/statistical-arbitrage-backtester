"""Research-grade statistical arbitrage backtesting package."""

from stat_arb.analytics import PerformanceReport, compute_performance
from stat_arb.backtester import BacktestResult, BacktestSettings, run_pair_backtest
from stat_arb.data import MarketData, generate_synthetic_market_data, load_tick_csv
from stat_arb.research import ResearchConfig, ResearchResult, discover_pairs
from stat_arb.walkforward import WalkForwardConfig, WalkForwardResult, run_walk_forward

__all__ = [
    "BacktestResult",
    "BacktestSettings",
    "MarketData",
    "PerformanceReport",
    "ResearchConfig",
    "ResearchResult",
    "WalkForwardConfig",
    "WalkForwardResult",
    "compute_performance",
    "discover_pairs",
    "generate_synthetic_market_data",
    "load_tick_csv",
    "run_pair_backtest",
    "run_walk_forward",
]
