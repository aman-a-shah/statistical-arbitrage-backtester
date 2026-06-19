"""Generate site/data.json from a real run of the stat-arb engine.

Everything the showcase site renders comes from this script. No numbers are
invented: we run the same public API the CLI uses, then serialize the curves,
parameters, and diagnostics the figures need.

Usage:
    PYTHONPATH=src python3 site/export_data.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from stat_arb.backtester import BacktestSettings, run_pair_backtest
from stat_arb.benchmark import benchmark_event_loop
from stat_arb.data import MarketData, generate_synthetic_market_data
from stat_arb.ou import zscore_from_ou
from stat_arb.research import PairModel, ResearchConfig, discover_pairs
from stat_arb.statistics import benjamini_hochberg, bonferroni, mackinnon_pvalue
from stat_arb.walkforward import WalkForwardConfig, run_walk_forward

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data.json"

# Universe + windowing match the CLI demo so the story is the canonical one.
EVENTS = 20_000
TRAIN = 8_000
TEST = 2_000
STEP = 2_000
STOP_Z = 5.0


def downsample(values: np.ndarray, target: int) -> list[float]:
    """Evenly subsample a curve for the browser while preserving endpoints."""
    values = np.asarray(values, dtype=np.float64)
    if values.size <= target:
        return [round(float(v), 6) for v in values]
    idx = np.linspace(0, values.size - 1, target).round().astype(int)
    return [round(float(values[i]), 6) for i in idx]


def main() -> None:
    data = generate_synthetic_market_data(n_events=EVENTS)

    wf_config = WalkForwardConfig(
        train_events=TRAIN,
        test_events=TEST,
        step_events=STEP,
        max_pairs_per_window=3,
        research=ResearchConfig(correction="bh", min_r_squared=0.55, max_half_life=500.0),
    )
    wf = run_walk_forward(data, wf_config)
    report = wf.report

    # ---- Equity + drawdown (portfolio, walk-forward) ----------------------
    equity = wf.equity
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / np.maximum(running_max, 1e-12) - 1.0
    returns = np.diff(equity) / np.maximum(equity[:-1], 1e-12)

    # ---- Return distribution for VaR / CVaR -------------------------------
    hist_counts, hist_edges = np.histogram(returns, bins=41)

    # ---- Discovery on the first training window ---------------------------
    train_data = data.window(0, TRAIN)
    discovery = discover_pairs(train_data, ResearchConfig(correction="none", min_r_squared=0.4, max_half_life=600.0))
    pvalues = np.array([p.adf.pvalue for p in discovery.pairs], dtype=np.float64)
    bh_keep = benjamini_hochberg(pvalues, alpha=0.05)
    bonf_keep = bonferroni(pvalues, alpha=0.05)

    candidates = [
        {
            "name": p.name,
            "pvalue": float(p.adf.pvalue),
            "statistic": float(p.adf.statistic),
            "r_squared": float(p.ols.r_squared),
            "half_life": float(p.ou.half_life),
            "theta": float(p.ou.theta),
            "threshold_score": float(p.threshold_score),
            "is_pair": _is_genuine_pair(p.x_symbol, p.y_symbol),
            "bh_pass": bool(k_bh),
            "bonferroni_pass": bool(k_bf),
        }
        for p, k_bh, k_bf in zip(discovery.pairs, bh_keep, bonf_keep, strict=True)
    ]

    # Sorted p-values with the two correction frontiers (for the BH figure).
    order = np.argsort(pvalues)
    sorted_p = pvalues[order]
    n = sorted_p.size
    ranks = np.arange(1, n + 1)
    bh_line = 0.05 * ranks / n
    bonf_line = np.full(n, 0.05 / n)

    # ---- Representative pair (best genuine cointegrated pair) --------------
    rep = _pick_representative(discovery.pairs)
    rep_payload = _representative_payload(data, rep)

    # ---- MacKinnon Dickey-Fuller p-value surface --------------------------
    stat_grid = np.linspace(-6.0, 1.0, 200)
    mac_curve = [{"stat": round(float(s), 4), "p": round(float(mackinnon_pvalue(s)), 6)} for s in stat_grid]

    # ---- Throughput benchmark (real, JIT warmed) --------------------------
    bench = benchmark_event_loop(events=2_000_000)

    payload = {
        "meta": {
            "events": data.n_events,
            "symbols": data.n_symbols,
            "true_pairs": 4,
            "noise_assets": 4,
            "slices": len(wf.slices),
            "train_events": TRAIN,
            "test_events": TEST,
            "step_events": STEP,
            "correction": "Benjamini-Hochberg",
        },
        "performance": _jsonable(report),
        "equity": {
            "values": downsample(equity, 700),
            "drawdown": downsample(drawdown, 700),
            "start": float(equity[0]),
            "final": float(equity[-1]),
        },
        "returns_hist": {
            "counts": [int(c) for c in hist_counts],
            "edges": [round(float(e), 8) for e in hist_edges],
            "var95": float(report.value_at_risk_95),
            "cvar95": float(report.conditional_value_at_risk_95),
        },
        "slices": [
            {
                "index": i + 1,
                "train": [s.train_start, s.train_stop],
                "test": [s.test_start, s.test_stop],
                "tested": s.research.tested_pairs,
                "accepted": s.research.accepted_pairs,
                "selected": [p.name for p in s.selected_pairs],
                "gross_exposure": float(s.allocation.gross_exposure),
                "net_beta_proxy": float(s.allocation.net_beta_proxy),
            }
            for i, s in enumerate(wf.slices)
        ],
        "discovery": {
            "tested": discovery.tested_pairs,
            "candidates": candidates,
            "bh": {
                "sorted_p": [round(float(v), 6) for v in sorted_p],
                "bh_line": [round(float(v), 6) for v in bh_line],
                "bonferroni_line": [round(float(v), 6) for v in bonf_line],
                "bh_count": int(np.sum(bh_keep)),
                "bonferroni_count": int(np.sum(bonf_keep)),
                "uncorrected_count": int(np.sum(pvalues <= 0.05)),
            },
        },
        "representative": rep_payload,
        "mackinnon": {
            "curve": mac_curve,
            "crit_5pct": -2.86,
            "crit_1pct": -3.43,
            "pair_stat": rep_payload["adf"]["statistic"],
            "pair_p": rep_payload["adf"]["pvalue"],
        },
        "benchmark": {
            "events": bench.events,
            "elapsed_seconds": round(bench.elapsed_seconds, 4),
            "events_per_second": round(bench.events_per_second, 0),
            "projected_10m_seconds": round(10_000_000 / bench.events_per_second, 3),
        },
    }

    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")
    print(f"representative pair: {rep.name}  ADF p={rep_payload['adf']['pvalue']:.4g}  half-life={rep.ou.half_life:.1f}")
    print(f"throughput: {bench.events_per_second:,.0f} events/s  (10M -> {payload['benchmark']['projected_10m_seconds']}s)")


def _is_genuine_pair(x_symbol: str, y_symbol: str) -> bool:
    """True only when both legs are the two sides of the same planted pair."""
    px, py = x_symbol.split("_")[0], y_symbol.split("_")[0]
    return px == py and px.startswith("PAIR")


def _pick_representative(pairs: tuple[PairModel, ...]) -> PairModel:
    genuine = [p for p in pairs if p.accepted and _is_genuine_pair(p.x_symbol, p.y_symbol)]
    pool = genuine or [p for p in pairs if p.accepted] or list(pairs)
    return min(pool, key=lambda p: p.adf.pvalue)


def _representative_payload(data: MarketData, pair: PairModel) -> dict:
    price_x = data.prices[:, pair.x_index]
    price_y = data.prices[:, pair.y_index]
    spread = price_y - (pair.ols.alpha + pair.ols.beta * price_x)
    zscore = zscore_from_ou(spread, pair.ou)

    # Show the spread/z over train + first test window with the boundary marked.
    view_stop = min(data.n_events, TRAIN + TEST * 2)

    # OLS scatter (in-sample) with the fitted hedge line.
    n_scatter = 320
    sx = data.window(0, TRAIN).prices[:, pair.x_index]
    sy = data.window(0, TRAIN).prices[:, pair.y_index]
    sidx = np.linspace(0, sx.size - 1, min(n_scatter, sx.size)).round().astype(int)
    scatter = [[round(float(sx[i]), 4), round(float(sy[i]), 4)] for i in sidx]
    xline = [float(np.min(sx)), float(np.max(sx))]
    yline = [pair.ols.alpha + pair.ols.beta * xline[0], pair.ols.alpha + pair.ols.beta * xline[1]]

    # Out-of-sample single-pair backtest over the FULL remaining series:
    # realistic vs frictionless, to accumulate enough trades for the
    # "phantom alpha" comparison to be meaningful.
    test_data = data.window(TRAIN, data.n_events)
    realistic = run_pair_backtest(test_data, pair, BacktestSettings(stop_z=STOP_Z))
    frictionless_data = MarketData(
        timestamps=test_data.timestamps,
        symbols=test_data.symbols,
        prices=test_data.prices,
        volumes=test_data.volumes,
        bids=test_data.prices,  # no bid/ask spread
        asks=test_data.prices,
        sectors=test_data.sectors,
    )
    frictionless = run_pair_backtest(
        frictionless_data,
        pair,
        BacktestSettings(
            stop_z=STOP_Z,
            commission_per_share=0.0,
            half_spread_bps=0.0,
            slippage_bps=0.0,
            borrow_rate_annual=0.0,
            impact_bps_per_adv=0.0,
        ),
    )

    sb = pair.structural_break
    st = pair.stability
    unc = pair.uncertainty
    return {
        "x_symbol": pair.x_symbol,
        "y_symbol": pair.y_symbol,
        "ols": {
            "alpha": float(pair.ols.alpha),
            "beta": float(pair.ols.beta),
            "r_squared": float(pair.ols.r_squared),
        },
        "adf": {
            "statistic": round(float(pair.adf.statistic), 4),
            "pvalue": float(pair.adf.pvalue),
            "lag_count": int(pair.adf.lag_count),
        },
        "ou": {
            "theta": float(pair.ou.theta),
            "mu": float(pair.ou.mu),
            "sigma": float(pair.ou.sigma),
            "phi": float(pair.ou.phi),
            "half_life": float(pair.ou.half_life),
            "equilibrium_std": float(pair.ou.equilibrium_std),
        },
        "thresholds": {
            "entry_z": float(pair.entry_z),
            "exit_z": float(pair.exit_z),
            "stop_z": STOP_Z,
            "score": float(pair.threshold_score),
        },
        "uncertainty": (None if unc is None else {k: float(v) for k, v in asdict(unc).items()}),
        "stability": (None if st is None else {"theta_cv": float(st.theta_cv), "beta_cv": float(st.beta_cv), "stable": bool(st.stable)}),
        "structural_break": (
            None
            if sb is None
            else {
                "max_chow_f": float(sb.max_chow_f),
                "cusum_stat": float(sb.cusum_stat),
                "regime_break": bool(sb.regime_break),
            }
        ),
        "series": {
            "train_stop_frac": TRAIN / view_stop,
            "price_x": downsample(price_x[:view_stop], 600),
            "price_y": downsample(price_y[:view_stop], 600),
            "spread": downsample(spread[:view_stop], 600),
            "zscore": downsample(zscore[:view_stop], 600),
        },
        "scatter": {"points": scatter, "fit_x": xline, "fit_y": [round(float(v), 4) for v in yline]},
        "oos": {
            "realistic": downsample(realistic.equity / realistic.equity[0], 400),
            "frictionless": downsample(frictionless.equity / frictionless.equity[0], 400),
            "realistic_return": float(realistic.equity[-1] / realistic.equity[0] - 1.0),
            "frictionless_return": float(frictionless.equity[-1] / frictionless.equity[0] - 1.0),
            "trades": int(realistic.report.trades),
        },
    }


def _jsonable(report) -> dict:
    return {k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v) for k, v in asdict(report).items()}


if __name__ == "__main__":
    main()
