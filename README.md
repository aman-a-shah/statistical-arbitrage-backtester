# Statistical Arbitrage Backtester

A Python research and execution sandbox for intraday pairs trading. It implements:

- Engle-Granger cointegration screening with a direct ADF implementation.
- Ornstein-Uhlenbeck parameter fitting from the spread's discrete AR(1) dynamics.
- Multiple-testing controls with Bonferroni and Benjamini-Hochberg procedures.
- Walk-forward train/test validation with no look-ahead normalization.
- A NumPy/Numba event-driven simulator with commissions, adverse spread execution, slippage, borrow fees, stop-outs, and regime-break liquidation.
- Post-friction risk analytics: Sharpe, Sortino, drawdown, turnover, win rate, and trade-level PnL.

Run a full synthetic demo:

```bash
PYTHONPATH=src python3 -m stat_arb.cli --demo
```

Run tests:

```bash
python3 -m pytest
```

The implementation avoids pandas/statsmodels so it can run in lean environments while keeping the math explicit.
