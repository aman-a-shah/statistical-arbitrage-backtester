# Statistical Arbitrage Backtester

A research-grade **statistical-arbitrage (pairs-trading) backtester** for intraday data — pure
Python on NumPy with a single Numba-compiled execution kernel (no pandas, no statsmodels, so the
math stays explicit and auditable).

It discovers pairs of assets whose prices are individually non-stationary but whose linear
combination (the *spread*) is mean-reverting, models that mean reversion with an Ornstein–Uhlenbeck
process, trades it out-of-sample under a realistic friction model, and reports institutional
risk-adjusted performance over rolling walk-forward windows.

> **The thesis.** Most pairs-trading backtests look profitable for illegitimate reasons. This
> system is architected to eliminate the three that make backtests lie:
> **look-ahead bias**, **phantom alpha** (ignoring trading costs), and **data-snooping** (testing
> many pairs until one looks significant by chance).

A full write-up lives in [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md); the design spec for the
showcase PDF is in [`QUANT_SHOWCASE_STYLE.md`](QUANT_SHOWCASE_STYLE.md).

---

## How it works: two strictly separated halves

```
[ aligned intraday data ]
          │
          ▼
┌──────────────────────────────────────────────┐  sees ONLY the training window
│  RESEARCH PIPELINE (in-sample)
│   • Engle–Granger cointegration screen (OLS hedge + ADF/MacKinnon)
│   • Ornstein–Uhlenbeck fit (AR(1)) → half-life, σ_eq
│   • cost-aware z-score threshold selection
│   • multiple-testing correction (Benjamini–Hochberg / Bonferroni)
│   • structural-break + stability + parameter-uncertainty diagnostics
└──────────────────────────────────────────────┘
          │  outputs FROZEN pairs + hedge ratios + thresholds (μ, σ_eq locked)
          ▼
┌──────────────────────────────────────────────┐  sees ONLY the subsequent test window
│  EXECUTION SANDBOX (out-of-sample)
│   • Numba event loop, path-dependent state
│   • bid/ask fills, commission, slippage, volume impact, borrow, latency
│   • stop-loss, borrow-recall, drawdown liquidation
└──────────────────────────────────────────────┘
          │
          ├──► portfolio allocation (score-weighted, capped, correlation-pruned)
          └──► risk analytics (Sharpe, Sortino, drawdown, Calmar, VaR/CVaR, turnover …)
```

Every parameter — the hedge ratio β, the spread mean μ, the equilibrium standard deviation σ_eq,
the entry/exit thresholds — is estimated **only** on the training window and **frozen** before the
test window is touched. The z-score at time *t* is therefore never normalized with information from
*t*'s own future. That is the core defense against look-ahead bias.

---

## The mathematics & functionality

**1. Cointegration & the hedge (Engle–Granger step 1).** OLS-regress one leg on the other to find
the long-run equilibrium and define the tradeable spread:

```
Y_t = β·X_t + α + ε_t           ⇒        spread  ε_t = Y_t − β·X_t − α
```

**2. Stationarity test — ADF scored against MacKinnon (step 2).** An Augmented Dickey–Fuller
regression with a constant tests whether the spread mean-reverts:

```
Δε_t = γ·ε_{t-1} + Σ_i δ_i·Δε_{t-i} + c + u_t      (reject unit root when γ̂/se(γ̂) is very negative)
```

The p-value comes from the **MacKinnon (1994, 2010) Dickey–Fuller response surface**, *not* a
Student-t distribution. Under the unit-root null the statistic follows the non-standard DF
distribution (5% critical value ≈ −2.86 with a constant, not ≈ −1.65); using Student-t makes the
test ~10× too eager to declare cointegration. The implementation reproduces the canonical critical
values (p≈0.01 at −3.43, 0.05 at −2.86, 0.10 at −2.57).

**3. Spread dynamics — Ornstein–Uhlenbeck.** Model the stationary spread as a mean-reverting SDE
and fit it via the exact discrete AR(1) equivalent (closed-form, no MLE solver):

```
dX_t = θ·(μ − X_t)·dt + σ·dW_t
θ = −ln(φ)/dt,   μ = c/(1−φ),   σ_eq = σ/√(2θ),   half-life  t½ = ln(2)/θ
```

θ is the reversion speed; the **half-life** sets the natural holding period and screens out spreads
that drift too slowly.

**4. Trading signal & cost-aware thresholds.** Deviation is normalized by the frozen equilibrium
distribution, `z_t = (ε_t − μ)/σ_eq`. Enter when |z| ≥ entry, take profit when |z| ≤ exit, stop out
at the stop level. Thresholds are chosen analytically by maximizing an OU profit-rate proxy
`(entry − exit − cost) / expected_hold` rather than guessing ±2σ.

**5. Anti data-snooping — multiple-testing correction.** Across N tested pairs, gate acceptance with
**Benjamini–Hochberg** (FDR, default: keep `p_(k) ≤ (k/N)·α`) or the stricter **Bonferroni**
(`p ≤ α/N`). In the demo this prunes 66 tested pairs → 6 uncorrected → **4** under BH (exactly the
4 genuinely planted pairs).

**6. Robustness diagnostics (per pair).** A Chow structural-break test, a CUSUM statistic, rolling
ADF over sub-windows, rolling OU-parameter stability (CV of θ and β), and OLS parameter-uncertainty
standard errors — so each accepted pair carries evidence of *why* it was selected and whether it is
likely to survive a regime shift.

**7. Multi-asset baskets — Johansen.** A dependency-free Johansen trace diagnostic generalizes the
two-asset case to ≥3-asset baskets (eigenvalues, trace statistics, approximate cointegration rank).

**8. Execution realism.** The Numba event loop fills at the **adverse side of the bid/ask**, and
charges commission (per share), slippage, volume-based market impact, daily borrow fees on the short
leg, and latency; it enforces stop-outs, borrow recalls, a minimum holding time, and per-pair
drawdown liquidation.

**9. Portfolio construction.** Pairs are scored on
`threshold_score · (−log₁₀ p_ADF) · 1/half-life · stability · 1/uncertainty`, correlation-pruned to
avoid duplicate bets, weighted with per-pair / per-sector caps and a gross-leverage limit, and
reported with a net-beta-neutrality proxy.

**10. Walk-forward validation & analytics.** Train → freeze → test → step forward, repeated over
rolling slices; equity is stitched across slices with a portfolio-level drawdown stop. Performance is
reported **post-friction**: total/annualized return, Sharpe, Sortino, max drawdown, Calmar,
annualized volatility, VaR₉₅, CVaR₉₅, turnover, win rate, and trade-level P&L.

---

## Results (default synthetic demo — `--demo`, 20,000 events, 12 symbols)

| Metric | Value | | Metric | Value |
|---|---|---|---|---|
| Out-of-sample Sharpe | **12.16** | | Annualized return | 10.93% |
| Sortino | 2.11 | | Max drawdown | −0.046% |
| Calmar | 235 | | Annualized volatility | 0.85% |
| Trades | 8 | | Win rate | 87.5% |
| Pairs tested → kept (BH) | **66 → 4** | | Event-loop throughput | **~13M events/s** |

A full 10,000,000-tick replay projects to **~0.75 s** (the original target was < 4 s). Absolute
returns are deliberately small — the strategy trades a clean synthetic universe conservatively — so
the meaningful read is risk-adjusted; on a single pair, realistic net return is roughly **¼** of the
frictionless "phantom" return once costs are applied.

---

## Showcase PDF

`site/` renders an editorial, research-paper-style **PDF**
([`site/statistical-arbitrage.pdf`](site/statistical-arbitrage.pdf)) that explains the platform end
to end — typeset math (KaTeX), seven hand-rolled SVG figures, and the full performance report. Every
number and chart is generated from a **real engine run** via `site/export_data.py → data.json`, then
printed with headless Chrome. The reusable look is specified in
[`QUANT_SHOWCASE_STYLE.md`](QUANT_SHOWCASE_STYLE.md).

<table>
  <tr>
    <td width="50%"><a href="docs/pages/page-1.png"><img src="docs/pages/page-1.png" width="100%" alt="Masthead, headline metrics, equity curve, pipeline"></a></td>
    <td width="50%"><a href="docs/pages/page-2.png"><img src="docs/pages/page-2.png" width="100%" alt="Discovering pairs — hedge regression, candidate table"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/pages/page-3.png"><img src="docs/pages/page-3.png" width="100%" alt="Modeling the spread — Ornstein–Uhlenbeck"></a></td>
    <td width="50%"><a href="docs/pages/page-4.png"><img src="docs/pages/page-4.png" width="100%" alt="z-score signal and guarding against false discovery"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/pages/page-5.png"><img src="docs/pages/page-5.png" width="100%" alt="MacKinnon curve, BH vs Bonferroni, diagnostics"></a></td>
    <td width="50%"><a href="docs/pages/page-6.png"><img src="docs/pages/page-6.png" width="100%" alt="Execution realism — frictions and phantom-alpha"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/pages/page-7.png"><img src="docs/pages/page-7.png" width="100%" alt="Walk-forward results — equity, drawdown, per-window table"></a></td>
    <td width="50%"><a href="docs/pages/page-8.png"><img src="docs/pages/page-8.png" width="100%" alt="Return distribution, performance report, colophon"></a></td>
  </tr>
</table>

Build the PDF (regenerates data, then renders `site/statistical-arbitrage.pdf`):

```bash
bash site/build_pdf.sh
```

Or iterate on the page in a browser:

```bash
PYTHONPATH=src python3 site/export_data.py    # writes site/data.json from a live run
python3 -m http.server 8011 --directory site  # then open http://localhost:8011
```

---

## Quickstart

```bash
# deps (pyproject.toml): numpy, scipy, numba  ·  pytest for tests
python3 -m pytest                                      # 15 tests

PYTHONPATH=src python3 -m stat_arb.cli --demo                           # synthetic walk-forward
PYTHONPATH=src python3 -m stat_arb.cli --demo --report-dir reports/demo # + JSON/Markdown report
PYTHONPATH=src python3 -m stat_arb.cli --demo --basket-size 3           # + Johansen baskets
PYTHONPATH=src python3 -m stat_arb.cli --benchmark-events 10000000      # throughput benchmark
```

Run with real files:

```bash
PYTHONPATH=src python3 -m stat_arb.cli --csv ticks.csv
PYTHONPATH=src python3 -m stat_arb.cli --quote-csv quotes.csv
PYTHONPATH=src python3 -m stat_arb.cli --polygon-csv polygon_aggregates.csv
```

Additional flags: `--events --train-events --test-events --step-events --max-pairs
--strict-diagnostics`.

---

## Input formats

```text
# Tick CSV
timestamp,symbol,price,volume
2025-01-02T09:30:00,AAPL,187.10,12000

# Quote CSV (mid used for research; bid/ask used for adverse-side fills)
timestamp,symbol,bid,ask,volume,sector
2025-01-02T09:30:00,AAPL,187.09,187.11,12000,TECH

# Polygon-style aggregate CSV
timestamp,symbol,close,volume
2025-01-02T09:30:00,AAPL,187.10,12000
```

All inputs are aligned into an `(n_events × n_symbols)` matrix with forward-fill for missing ticks.
The `--demo` universe is generated with **known** cointegrated pairs (4 planted pairs + 4 noise
assets) so the discovery pipeline can be verified against ground truth.

---

## Module map (`src/stat_arb/`)

| Module | Responsibility |
|---|---|
| `data.py` | `MarketData` matrices; tick/quote/Polygon CSV loaders; synthetic universe generator |
| `statistics.py` | OLS hedge, ADF + `mackinnon_pvalue`, Benjamini–Hochberg, Bonferroni, Johansen trace |
| `ou.py` | OU fit via AR(1), half-life, z-score, cost-aware threshold optimization |
| `diagnostics.py` | parameter-uncertainty SEs, Chow/CUSUM/rolling-ADF break report, rolling stability |
| `research.py` | `discover_pairs` — the in-sample pipeline + multiple-testing correction |
| `baskets.py` | `discover_baskets` — multi-asset Johansen scan |
| `backtester.py` | `run_pair_backtest` + the Numba `_run_loop` execution kernel and friction model |
| `portfolio.py` | `allocate_pairs` — score-weighted, capped, correlation-pruned allocation |
| `walkforward.py` | `run_walk_forward` — rolling train/test orchestration + drawdown stop |
| `analytics.py` | `compute_performance` — the post-friction risk/return report |
| `reporting.py` | reproducible JSON + Markdown experiment artifacts |
| `benchmark.py` | JIT-warmed event-loop throughput measurement |
| `cli.py` | argparse entry point |

---

## Design notes & limitations

- Dependency-light by design (NumPy + SciPy + Numba only); the mathematics is explicit and unit-tested.
- Known approximations: MacKinnon coefficients are the constant-only ("c") N=1 case; the Chow
  break p-value uses a `1/(1+F)` proxy; Johansen trace statistics are reported without MHM
  critical-value tables.
- The annualization constant treats one event ≈ one second of a 6.5-hour trading day
  (`periods_per_year = 252·6.5·3600`); adjust it for other event cadences.
- File adapters only (no live feeds), so research runs stay reproducible.
