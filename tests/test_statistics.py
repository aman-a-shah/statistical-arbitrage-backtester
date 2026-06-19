import numpy as np

from stat_arb.statistics import adf_test, mackinnon_pvalue


def test_mackinnon_pvalue_matches_known_critical_values():
    # Canonical ADF (constant) critical values map to standard significance levels.
    assert abs(mackinnon_pvalue(-3.43) - 0.01) < 0.005
    assert abs(mackinnon_pvalue(-2.86) - 0.05) < 0.005
    assert abs(mackinnon_pvalue(-2.57) - 0.10) < 0.005


def test_mackinnon_pvalue_is_monotonic_and_bounded():
    grid = np.linspace(-10.0, 3.0, 200)
    pvals = np.array([mackinnon_pvalue(s) for s in grid])
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))
    assert np.all(np.diff(pvals) >= -1e-9)  # non-decreasing in the statistic


def test_adf_rejects_stationary_but_not_random_walk():
    rng = np.random.default_rng(0)
    random_walk = np.cumsum(rng.normal(size=2_000))
    white_noise = rng.normal(size=2_000)

    rw = adf_test(random_walk)
    wn = adf_test(white_noise)

    # Unit-root series should not be flagged stationary; white noise should be.
    assert rw.pvalue > 0.10
    assert wn.pvalue < 0.01
    assert wn.statistic < rw.statistic
