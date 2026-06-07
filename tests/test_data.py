from pathlib import Path

import numpy as np

from stat_arb.data import generate_synthetic_market_data, load_quote_csv, load_tick_csv


def test_synthetic_data_shape_and_positive_prices():
    data = generate_synthetic_market_data(n_events=500, n_pairs=2, n_noise_assets=1, seed=1)

    assert data.prices.shape == (500, 5)
    assert data.volumes is not None
    assert np.all(data.prices > 0)


def test_load_tick_csv_aligns_and_forward_fills(tmp_path: Path):
    csv_path = tmp_path / "ticks.csv"
    csv_path.write_text(
        "timestamp,symbol,price,volume\n"
        "2025-01-01T09:30:00,A,10,100\n"
        "2025-01-01T09:30:00,B,20,100\n"
        "2025-01-01T09:30:01,A,11,50\n"
        "2025-01-01T09:30:02,B,22,80\n"
    )

    data = load_tick_csv(csv_path)

    assert data.symbols == ("A", "B")
    assert data.prices.tolist() == [[10.0, 20.0], [11.0, 20.0], [11.0, 22.0]]


def test_load_quote_csv_preserves_bid_ask_and_sector(tmp_path: Path):
    csv_path = tmp_path / "quotes.csv"
    csv_path.write_text(
        "timestamp,symbol,bid,ask,volume,sector\n"
        "2025-01-01T09:30:00,A,9.99,10.01,100,TECH\n"
        "2025-01-01T09:30:00,B,19.98,20.02,100,TECH\n"
        "2025-01-01T09:30:01,A,10.99,11.01,50,TECH\n"
        "2025-01-01T09:30:02,B,21.98,22.02,80,TECH\n"
    )

    data = load_quote_csv(csv_path)

    assert data.bids is not None
    assert data.asks is not None
    assert data.sectors == ("TECH", "TECH")
    assert data.prices.tolist() == [[10.0, 20.0], [11.0, 20.0], [11.0, 22.0]]
