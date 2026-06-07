"""Research-grade statistical arbitrage backtesting package."""

from stat_arb.analytics import PerformanceReport, compute_performance
from stat_arb.backtester import BacktestResult, BacktestSettings, run_pair_backtest
from stat_arb.benchmark import BenchmarkResult, benchmark_event_loop
from stat_arb.baskets import BasketModel, discover_baskets
from stat_arb.data import MarketData, generate_synthetic_market_data, load_polygon_aggregate_csv, load_quote_csv, load_tick_csv
from stat_arb.diagnostics import ParameterUncertainty, StabilityReport, StructuralBreakReport
from stat_arb.portfolio import PairAllocation, PortfolioAllocation, PortfolioConfig, allocate_pairs
from stat_arb.research import ResearchConfig, ResearchResult, discover_pairs
from stat_arb.reporting import write_experiment_report
from stat_arb.walkforward import WalkForwardConfig, WalkForwardResult, run_walk_forward

__all__ = [
    "BacktestResult",
    "BacktestSettings",
    "BasketModel",
    "BenchmarkResult",
    "MarketData",
    "PairAllocation",
    "PerformanceReport",
    "PortfolioAllocation",
    "PortfolioConfig",
    "ParameterUncertainty",
    "ResearchConfig",
    "ResearchResult",
    "StabilityReport",
    "StructuralBreakReport",
    "WalkForwardConfig",
    "WalkForwardResult",
    "allocate_pairs",
    "benchmark_event_loop",
    "compute_performance",
    "discover_baskets",
    "discover_pairs",
    "generate_synthetic_market_data",
    "load_polygon_aggregate_csv",
    "load_quote_csv",
    "load_tick_csv",
    "run_pair_backtest",
    "run_walk_forward",
    "write_experiment_report",
]
