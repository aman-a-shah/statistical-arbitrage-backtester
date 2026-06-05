import numpy as np

from stat_arb.data import generate_synthetic_market_data
from stat_arb.ou import fit_ou_mle
from stat_arb.research import ResearchConfig, discover_pairs


def test_ou_fit_recovers_mean_reverting_process():
    rng = np.random.default_rng(3)
    x = np.empty(5_000)
    x[0] = 0.0
    theta = 0.08
    mu = 0.4
    sigma = 0.1
    for i in range(1, x.size):
        x[i] = x[i - 1] + theta * (mu - x[i - 1]) + sigma * rng.normal()

    params = fit_ou_mle(x)

    assert 0.04 < params.theta < 0.13
    assert 0.2 < params.mu < 0.6
    assert params.half_life > 0


def test_discover_pairs_finds_synthetic_cointegrated_pair():
    data = generate_synthetic_market_data(n_events=3_000, n_pairs=1, n_noise_assets=2, seed=11)

    result = discover_pairs(
        data,
        ResearchConfig(correction="none", min_r_squared=0.4, max_half_life=300.0),
    )

    assert result.tested_pairs > 0
    accepted = [pair.name for pair in result.pairs if pair.accepted]
    assert any("PAIR0" in name for name in accepted)
