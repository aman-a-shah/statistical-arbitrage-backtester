# How This Statistical Arbitrage Backtester Works

This project is split into two systems: a research pipeline that learns pair parameters from in-sample data, and an execution sandbox that trades only the later out-of-sample window using those frozen parameters.

## End-to-End Flow

1. `MarketData` stores one synchronized intraday event stream: timestamps, symbols, prices, and optional volumes.
2. The research pipeline tests every asset pair with an Engle-Granger workflow.
3. For each candidate, it regresses `Y_t = alpha + beta X_t + epsilon_t`.
4. It runs an Augmented Dickey-Fuller test on `epsilon_t` to check whether the residual spread is stationary.
5. It fits an Ornstein-Uhlenbeck process to the residual spread through the exact AR(1) transition.
6. It selects entry and exit z-score thresholds from the OU speed, equilibrium variance, and a cost-aware profit-rate proxy.
7. It calculates parameter uncertainty, rolling stability, and structural-break diagnostics.
8. It applies multiple-testing correction so a large universe does not create false discoveries by chance.
9. The portfolio allocator scores accepted pairs, prunes highly correlated spreads, caps sector exposure, and sizes trades under gross-exposure limits.
10. The walk-forward engine trains on one window, trades the next window, then rolls forward.
11. The event-driven simulator precomputes spread z-scores, then uses a Numba-compiled loop for path-dependent entries, exits, costs, shorts, borrow recalls, impact, latency, and stop-outs.
12. The analytics layer reports post-friction return, Sharpe, Sortino, drawdown, Calmar, VaR, CVaR, trade count, win rate, and turnover.
13. The reporting layer writes JSON and Markdown experiment artifacts so a run is reproducible and easy to discuss.

## Key Files

- `src/stat_arb/data.py`: CSV ingestion, forward-filled alignment, and synthetic intraday data generation.
- `src/stat_arb/statistics.py`: OLS hedge regression, ADF stationarity testing, Bonferroni correction, and Benjamini-Hochberg FDR.
- `src/stat_arb/baskets.py`: Johansen-style diagnostics for multi-asset basket research.
- `src/stat_arb/diagnostics.py`: parameter uncertainty, structural-break checks, CUSUM-style diagnostics, and rolling OU stability.
- `src/stat_arb/ou.py`: OU maximum-likelihood-style fitting through the discrete AR(1) model and threshold optimization.
- `src/stat_arb/research.py`: pair discovery and model selection.
- `src/stat_arb/backtester.py`: Numba event loop with slippage, adverse spread, commissions, borrow fees, stop-losses, and position accounting.
- `src/stat_arb/portfolio.py`: pair allocation, correlation pruning, sector caps, gross exposure limits, and beta-neutrality diagnostics.
- `src/stat_arb/walkforward.py`: train/test rolling validation.
- `src/stat_arb/analytics.py`: institutional performance metrics.
- `src/stat_arb/reporting.py`: reproducible experiment reports.
- `src/stat_arb/benchmark.py`: event-loop throughput benchmarks.
- `src/stat_arb/cli.py`: runnable demo and CSV entry point.

## Math You Need To Know

- Linear regression: least squares, residuals, beta hedge ratios, intercepts, and R-squared.
- Stationarity: unit roots, why random walks are dangerous, and what the ADF test is trying to reject.
- Cointegration: two non-stationary price series can have a stationary linear combination.
- Stochastic calculus basics: Brownian motion and the Ornstein-Uhlenbeck SDE `dX_t = theta(mu - X_t)dt + sigma dW_t`.
- Time-series models: AR(1), autocorrelation, residual variance, and mapping `phi` to OU mean-reversion speed with `theta = -ln(phi) / dt`.
- Half-life: `ln(2) / theta`, used to reason about expected holding periods.
- Hypothesis testing: p-values, family-wise error, Bonferroni correction, and false discovery rate.
- Structural breaks: why cointegration can fail during regime shifts, and how rolling tests/CUSUM-style diagnostics detect instability.
- Portfolio construction: correlation pruning, gross and net exposure, sector caps, volatility targeting, and capital allocation.
- Microstructure: bid/ask spread, adverse selection, latency, market impact, partial-fill assumptions, and short borrow.
- Portfolio accounting: long/short positions, mark-to-market equity, borrow fees, transaction costs, and turnover.
- Risk metrics: Sharpe, Sortino, maximum drawdown, Calmar ratio, VaR, CVaR, tail ratio, and trade-level PnL distribution.

## Programming And Frameworks To Know

- Python: dataclasses, modules, package structure, command-line interfaces, tests, and type hints.
- NumPy: vectorized arrays, matrix regression with `lstsq`, boolean filtering, and numerical stability.
- SciPy: statistical distributions for test approximations.
- Numba: compiling tight loops where path-dependent simulation would otherwise be too slow in pure Python.
- pytest: writing fast unit tests for math, data handling, and end-to-end workflows.
- CSV/data engineering basics: schema validation, sorted timestamps, missing tick handling, and forward filling.
- JSON/Markdown reporting: storing exact run artifacts for reproducibility and portfolio presentation.
- Performance benchmarking: separating cold JIT compilation from warmed event-loop throughput.

## How You Would Build It From Scratch

1. Start with a `MarketData` object that represents all symbols on one aligned timeline.
2. Add a synthetic data generator with known cointegrated pairs so you can test the research pipeline before using real data.
3. Implement OLS for each pair and verify that residuals are computed as `Y - alpha - beta X`.
4. Implement ADF on residuals and write tests against obviously stationary and non-stationary series.
5. Fit OU parameters from the residual spread using `X_t = a + phi X_{t-1} + error_t`.
6. Convert `phi` into `theta`, `a` into `mu`, residual volatility into `sigma`, and compute half-life.
7. Add threshold selection using only training-window parameters.
8. Add Bonferroni and Benjamini-Hochberg correction across all tested pairs or parameter sweeps.
9. Add structural-break diagnostics and parameter-stability checks.
10. Build portfolio allocation that sizes pairs by expected quality while limiting correlation, sector concentration, and gross exposure.
11. Build the backtester with arrays first, then move only the path-dependent loop into Numba.
12. Make executions realistic: buy at adverse ask, sell at adverse bid, subtract commissions, accrue borrow fees on shorts, model latency/impact, and force liquidation on stop/regime breaks.
13. Add walk-forward validation so every test slice uses only the previous training slice's model.
14. Report performance after costs, not before costs.
15. Add benchmark tooling and save reproducible experiment reports.
16. Write tests for every layer and a CLI demo that runs without external data.

## Interview Talking Points

- The z-score normalization is ex-ante because OU `mu` and equilibrium volatility are fitted on the previous training window, not on the test window.
- Pair selection is corrected for multiple comparisons, reducing the chance that a statistically meaningless pair survives because many candidates were tested.
- The simulator is event-driven, not a pure vectorized look-ahead approximation, because positions, stops, borrow, and transaction costs are path-dependent.
- The code separates research from execution so model fitting cannot accidentally leak into out-of-sample trading.
- Costs are modeled directly, which makes the reported performance post-friction.
- Portfolio allocation is constrained by correlation, sector exposure, and gross exposure, which prevents a backtest from accidentally becoming one hidden crowded bet.
- Quote-aware fills and latency assumptions make execution worse than the raw signal, which is the right direction for a credible backtest.
- Experiment reports make the research reproducible: every selected pair, allocation, window, and metric can be inspected after a run.
