from pathlib import Path

from stat_arb.data import generate_synthetic_market_data
from stat_arb.portfolio import PortfolioConfig, allocate_pairs
from stat_arb.reporting import write_experiment_report
from stat_arb.research import ResearchConfig, discover_pairs
from stat_arb.walkforward import WalkForwardConfig, run_walk_forward


def test_portfolio_allocator_caps_pair_weights():
    data = generate_synthetic_market_data(n_events=3_000, n_pairs=2, n_noise_assets=1, seed=41)
    research = discover_pairs(data, ResearchConfig(correction="none", min_r_squared=0.4))
    pairs = tuple(pair for pair in research.pairs if pair.accepted)[:3]

    allocation = allocate_pairs(data, pairs, 1_000_000, PortfolioConfig(max_pair_weight=0.50))

    assert allocation.allocations
    assert max(item.weight for item in allocation.allocations) <= 0.500001
    assert allocation.gross_exposure > 0


def test_experiment_report_writes_json_and_markdown(tmp_path: Path):
    data = generate_synthetic_market_data(n_events=4_000, n_pairs=2, n_noise_assets=1, seed=51)
    result = run_walk_forward(
        data,
        WalkForwardConfig(
            train_events=1_500,
            test_events=500,
            step_events=500,
            max_pairs_per_window=2,
            research=ResearchConfig(correction="none", min_r_squared=0.4),
        ),
    )

    json_path, md_path = write_experiment_report(result, tmp_path)

    assert json_path.exists()
    assert md_path.exists()
    assert "Statistical Arbitrage Experiment Report" in md_path.read_text()
