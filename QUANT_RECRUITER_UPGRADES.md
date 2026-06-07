# Quant Recruiter-Facing Upgrade Summary

This project now presents as a compact stat-arb research platform instead of a single backtest script.

## Research Depth

- Engle-Granger pair discovery.
- ADF residual stationarity testing.
- OU mean-reversion fitting through AR(1) dynamics.
- Cost-aware entry/exit threshold selection.
- Bonferroni and Benjamini-Hochberg multiple-testing controls.
- Johansen-style diagnostics for multi-asset basket research.
- Parameter uncertainty estimates.
- Structural-break and rolling-stability diagnostics.

## Market Realism

- Tick CSV, quote CSV, and Polygon-style aggregate CSV ingestion.
- Synthetic data with known cointegrated pairs for reproducible demos.
- Bid/ask adverse-side execution.
- Commission, slippage, borrow fee, latency, and volume-based market impact.
- Borrow-recall, stop-loss, and drawdown liquidation logic.

## Portfolio Construction

- Pair scoring based on statistical evidence, OU quality, half-life, and stability.
- Correlation pruning to avoid duplicated spread bets.
- Per-pair and sector concentration caps.
- Gross exposure limits and beta-neutrality proxy reporting.
- Walk-forward allocation, not just equal-weight trading.

## Engineering

- Separated modules for data, statistics, OU modeling, diagnostics, research, portfolio allocation, execution, analytics, reporting, benchmarking, and CLI.
- Numba-compiled path-dependent event loop.
- Reproducible JSON and Markdown experiment reports.
- Event-loop benchmark command.
- Unit tests covering data, research, execution, portfolio allocation, reporting, benchmarking, and walk-forward validation.

## Demo Commands

```bash
python3 -m pytest
PYTHONPATH=src python3 -m stat_arb.cli --demo --report-dir reports/demo
PYTHONPATH=src python3 -m stat_arb.cli --benchmark-events 1000000
```

## How To Explain It In An Interview

The strongest framing is:

"I built a walk-forward statistical arbitrage research platform for pairs trading. The research layer discovers cointegrated pairs and estimates OU dynamics only on the training window. The execution layer receives frozen parameters and simulates out-of-sample trading with bid/ask fills, latency, borrow, impact, and commissions. I added multiple-testing correction, structural-break diagnostics, portfolio allocation constraints, reproducible reports, and a Numba event loop so the project addresses both the statistical and systems problems that usually make backtests misleading."
