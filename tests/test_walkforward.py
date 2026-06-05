from stat_arb.data import generate_synthetic_market_data
from stat_arb.research import ResearchConfig
from stat_arb.walkforward import WalkForwardConfig, run_walk_forward


def test_walk_forward_produces_slices_and_report():
    data = generate_synthetic_market_data(n_events=6_000, n_pairs=2, n_noise_assets=1, seed=31)

    result = run_walk_forward(
        data,
        WalkForwardConfig(
            train_events=2_000,
            test_events=1_000,
            step_events=1_000,
            max_pairs_per_window=2,
            research=ResearchConfig(correction="none", min_r_squared=0.4),
        ),
    )

    assert len(result.slices) == 4
    assert result.equity.size > 1
    assert result.report.turnover >= 0
