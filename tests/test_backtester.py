from dataclasses import replace

from stat_arb.backtester import BacktestSettings, run_pair_backtest
from stat_arb.data import generate_synthetic_market_data
from stat_arb.research import ResearchConfig, discover_pairs


def test_backtester_runs_with_costs_and_closes_positions():
    data = generate_synthetic_market_data(n_events=4_000, n_pairs=1, n_noise_assets=1, seed=21)
    research = discover_pairs(data.window(0, 2_000), ResearchConfig(correction="none", min_r_squared=0.4))
    pair = replace(next(pair for pair in research.pairs if pair.accepted), entry_z=2.0, exit_z=0.5)

    result = run_pair_backtest(
        data.window(2_000, 4_000),
        pair,
        BacktestSettings(leg_notional=50_000, commission_per_share=0.005, half_spread_bps=1.0),
    )

    assert result.equity.size == 2_000
    assert result.report.trades >= 1
    assert result.positions_y[-1] == 0.0
    assert result.positions_x[-1] == 0.0
