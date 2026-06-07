from __future__ import annotations

from dataclasses import dataclass
import time

from stat_arb.backtester import BacktestSettings, run_pair_backtest
from stat_arb.data import generate_synthetic_market_data
from stat_arb.research import ResearchConfig, discover_pairs


@dataclass(frozen=True)
class BenchmarkResult:
    events: int
    elapsed_seconds: float
    events_per_second: float
    trades: int


def benchmark_event_loop(events: int = 1_000_000, warmup_events: int = 5_000) -> BenchmarkResult:
    warmup = generate_synthetic_market_data(n_events=warmup_events, n_pairs=1, n_noise_assets=0, seed=101)
    warmup_research = discover_pairs(warmup.window(0, warmup_events // 2), ResearchConfig(correction="none", min_r_squared=0.3, reject_regime_breaks=False))
    warmup_pair = next(pair for pair in warmup_research.pairs if pair.accepted)
    run_pair_backtest(warmup.window(warmup_events // 2, warmup_events), warmup_pair, BacktestSettings())

    data = generate_synthetic_market_data(n_events=events, n_pairs=1, n_noise_assets=0, seed=202)
    research = discover_pairs(data.window(0, max(1_000, events // 5)), ResearchConfig(correction="none", min_r_squared=0.3, reject_regime_breaks=False))
    pair = next(pair for pair in research.pairs if pair.accepted)
    test_data = data.window(max(1_000, events // 5), events)
    started = time.perf_counter()
    result = run_pair_backtest(test_data, pair, BacktestSettings())
    elapsed = time.perf_counter() - started
    processed = test_data.n_events
    return BenchmarkResult(
        events=processed,
        elapsed_seconds=float(elapsed),
        events_per_second=float(processed / max(elapsed, 1e-12)),
        trades=result.report.trades,
    )
