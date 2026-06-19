# Statistical Arbitrage Backtester — Complete Project Summary

> A single self-contained reference. Reading this should give you a full mental model of the
> project: the problem, the mathematics, the architecture, every module, the results, how to run
> it, and its known limitations. Written for a reader (human or LLM) who has not seen the code.

---

## 1. What it is and what problem it solves

A research-grade **statistical-arbitrage (pairs-trading) backtester** for intraday data, written in
Python on NumPy with a single Numba-compiled execution kernel. It:

1. **Discovers** pairs of assets whose prices are individually non-stationary but whose linear
   combination (the *spread*) is mean-reverting (*cointegrated*).
2. **Models** each spread's mean-reversion dynamics with an Ornstein–Uhlenbeck (OU) process.
3. **Trades** the spread out-of-sample: short it when stretched high, long it when stretched low,
   exit near the mean — under a realistic friction model.
4. **Validates** everything with rolling walk-forward analysis and reports institutional
   risk-adjusted performance.

**The thesis the project defends.** Most pairs-trading backtests look profitable for two illegitimate
reasons: (a) **look-ahead bias** (using future information to normalize signals or pick parameters),
and (b) **phantom alpha** (ignoring real trading costs). This system is architected specifically to
eliminate both, plus a third killer — **data-snooping** from testing many pairs/parameters.

**Performance targets (from the original spec, all met):**
- Replay ≥10,000,000 tick events in <4 s (achieved: ~13M events/s → ~0.75 s for 10M).
- Zero look-ahead bias; explicit multiple-testing correction.
- Integrated market-friction model so reported returns are post-cost.

---

## 2. Core architecture: two strictly separated halves

```
[ aligned intraday data ]
          │
          ▼
┌─────────────────────────────┐   sees ONLY the training window
│  RESEARCH PIPELINE (in-sample)
│  • Engle–Granger cointegration screen (OLS + ADF/MacKinnon)
│  • OU fit (AR(1)), half-life, threshold selection
│  • multiple-testing correction (BH / Bonferroni)
│  • structural-break + stability + parameter-uncertainty diagnostics
└─────────────────────────────┘
          │  outputs: FROZEN pairs + hedge ratios + thresholds (μ, σ_eq frozen)
          ▼
┌─────────────────────────────┐   sees ONLY the subsequent test window
│  EXECUTION SANDBOX (out-of-sample)
│  • Numba event loop, path-dependent state
│  • bid/ask fills, commission, slippage, impact, borrow, latency
│  • stop-loss, borrow-recall, drawdown liquidation
└─────────────────────────────┘
          │
          ├──► portfolio allocation (score-weighted, capped, correlation-pruned)
          └──► risk analytics (Sharpe, Sortino, drawdown, VaR/CVaR, turnover …)
```

**Why the split matters.** All estimation (hedge ratio β, mean μ, equilibrium std σ_eq, entry/exit
thresholds) happens *only* on the training window. Those numbers are **frozen** before the test
window is touched. The z-score at time *t* is therefore never normalized with information from *t*'s
own future — the canonical defense against look-ahead bias.

---

## 3. The mathematics

### 3.1 Cointegration & the hedge (Engle–Granger step 1)

For two price series X_t and Y_t, estimate the long-run equilibrium by OLS:

    Y_t = β·X_t + α + ε_t

The residual is the tradeable **spread**:  ε_t = Y_t − β·X_t − α.
β is the hedge ratio (units of X per unit of Y). Implemented via `np.linalg.lstsq` on a design
matrix `[1, X]`; R² is reported and used as a pre-filter (`min_r_squared`).

### 3.2 Stationarity test (Engle–Granger step 2): ADF + MacKinnon

To decide whether ε_t is stationary (mean-reverting) rather than a random walk, run an
**Augmented Dickey–Fuller** regression with a constant and `adf_lags` lagged differences:

    Δε_t = γ·ε_{t-1} + Σ_i δ_i·Δε_{t-i} + c + u_t

Test statistic = γ̂ / se(γ̂). Reject the unit-root null (→ stationary) when the statistic is
sufficiently negative.

**Critical correctness detail.** Under the unit-root null the statistic does **not** follow a
Student-t distribution — it follows the non-standard **Dickey–Fuller distribution**. The 5% critical
value with a constant is ≈ −2.86, not ≈ −1.65. The p-value is therefore computed from the
**MacKinnon (1994, 2010) response surface** (constant-only case, N=1), implemented inline:

```
tau_max=2.74, tau_min=-18.83, tau_star=-1.61
small-p coefs (stat ≤ -1.61): [2.1659, 1.4412, 0.038269]
large-p coefs (stat > -1.61): [1.7339, 0.93202, -0.12745, -0.010368]
p = Φ( polynomial(stat, coefs) )      # Φ = standard normal CDF
```

This reproduces the canonical critical values (p≈0.01 at −3.43, 0.05 at −2.86, 0.10 at −2.57).
(An earlier version used `stats.t.cdf`, which overstated significance ~10× and was fixed.)

### 3.3 Spread dynamics: Ornstein–Uhlenbeck process

A stationary spread is modeled as a continuous-time mean-reverting process:

    dX_t = θ·(μ − X_t)·dt + σ·dW_t

- θ = speed of mean reversion, μ = long-run mean, σ = instantaneous volatility, W = Brownian motion.

**Fitting** uses the exact discrete equivalent — an AR(1) regression of the spread on its lag
(`X_{t+1} = c + φ·X_t + η`, fit by OLS) — then closed-form parameter recovery:

    φ = OLS slope (clipped to (1e-6, 0.999999))
    θ = −ln(φ) / dt
    μ = c / (1 − φ)
    residual_std = std(η)
    σ = residual_std · sqrt( 2θ / (1 − φ²) )
    σ_eq = σ / sqrt(2θ)            # stationary (equilibrium) standard deviation

**Half-life of mean reversion** (expected time to close half a deviation; sets holding period and
screens out spreads that drift too slowly via `max_half_life`):

    t_½ = ln(2) / θ

### 3.4 Trading signal: the z-score

Deviation is normalized by the *frozen* equilibrium distribution:

    z_t = (ε_t − μ) / σ_eq

Trade rules (per pair, in the event loop): **enter** when |z| ≥ entry_z (long the spread if z<0,
short if z>0), **take profit** when |z| ≤ exit_z, **stop out** when |z| ≥ stop_z. μ and σ_eq are
from training only.

### 3.5 Threshold selection (cost-aware, analytic)

Rather than guessing ±2σ, entry/exit thresholds are chosen by maximizing an OU profit-rate proxy
over a grid (entry ∈ [1.25, 3.5], exit ∈ [0, 1]):

    expected_hold(entry, exit) = ln(entry / max(exit, 0.05)) / θ
    score = (gross_z − execution_cost_z) / expected_hold      # profit per unit time
    where gross_z = entry − exit

This rewards wide, fast-reverting opportunities and penalizes slow ones; the chosen `threshold_score`
also feeds portfolio weighting.

### 3.6 Multiple-testing correction (anti data-snooping)

Testing N candidate pairs at α=0.05 admits ~N·α false positives by chance. Two procedures gate
acceptance on the vector of ADF p-values:

- **Benjamini–Hochberg (FDR, default):** sort p-values; keep the largest k with p_(k) ≤ (k/N)·α,
  and everything ranked below it.
- **Bonferroni (family-wise):** keep p ≤ α/N (much stricter).
- `"none"`: plain p ≤ α (no correction).

In the demo this prunes 66 tested pairs → 6 uncorrected → **4** under BH (exactly the 4 genuinely
planted pairs).

### 3.7 Multi-asset baskets: Johansen-style diagnostic

For baskets of ≥3 assets, a dependency-free **Johansen trace** diagnostic estimates canonical
correlations between differenced series and lagged levels (eigenvalues of
`S11⁻¹·S10·S00⁻¹·S01` after demeaning), returning eigenvalues, trace statistics, and an approximate
cointegration rank. (Engle–Granger is used for the 2-asset pairs; Johansen is the multi-asset
generalization, exposed for basket research.)

### 3.8 Regime / robustness diagnostics (per pair)

- **Structural break (Chow):** scan candidate split points; max F-stat over a trend model; flags a
  break. CUSUM statistic on cumulative deviations. Rolling-ADF p-value range over sub-windows.
  `regime_break` is true if any condition trips.
- **Rolling stability:** refit OU on chunks; report coefficient-of-variation of θ and β
  (`theta_cv`, `beta_cv`); `stable` if both small. `max_theta_cv` is a screen.
- **Parameter uncertainty:** OLS standard errors for α, β (from `σ²·(XᵀX)⁻¹`) and approximate
  standard errors for θ, μ, σ.

---

## 4. Module map (`src/stat_arb/`)

| Module | Responsibility |
|---|---|
| `data.py` | `MarketData` dataclass (aligned price/volume/bid/ask/sector matrices). Loaders for tick CSV, quote CSV, Polygon-aggregate CSV (forward-fill alignment). `generate_synthetic_market_data()` builds a universe with *known* cointegrated pairs + noise assets. |
| `statistics.py` | `ols_hedge`, `adf_test` (+ `mackinnon_pvalue`), `benjamini_hochberg`, `bonferroni`, `johansen_trace_test`. |
| `ou.py` | `fit_ou_mle` (AR(1) → OU params + half-life), `zscore_from_ou`, `optimize_thresholds`. |
| `diagnostics.py` | `ols_parameter_uncertainty`, `structural_break_report` (Chow/CUSUM/rolling-ADF), `rolling_stability`. |
| `research.py` | `discover_pairs`: the in-sample pipeline. Iterates all pairs, applies pre-filters (R², half-life, stability), runs ADF, applies the multiple-testing correction, returns ranked `PairModel`s. |
| `baskets.py` | `discover_baskets`: multi-asset Johansen scan. |
| `backtester.py` | `run_pair_backtest` + the Numba `_run_loop` kernel: the out-of-sample execution sandbox. |
| `portfolio.py` | `allocate_pairs`: score-weighted capital allocation with caps and correlation pruning. |
| `walkforward.py` | `run_walk_forward`: rolling train/test orchestration, equity stitching, portfolio-level drawdown stop. |
| `analytics.py` | `compute_performance`: the risk/return report. |
| `reporting.py` | `write_experiment_report`: reproducible JSON + Markdown artifacts. |
| `benchmark.py` | `benchmark_event_loop`: JIT-warmed throughput measurement. |
| `cli.py` | argparse entry point (`python -m stat_arb.cli`). |

---

## 5. Execution model & market frictions (`backtester.py`)

The simulator is a **hybrid vectorized/event-driven loop**: all state-independent signals (the
z-score series) are precomputed with NumPy, then a single `@njit` (Numba) loop handles
path-dependent state (positions, cash, stops) at C speed. Per event it applies:

- **Bid/ask fills** — buys at the ask, sells at the bid (adverse side). Falls back to a synthetic
  half-spread (`half_spread_bps`) if quotes are absent.
- **Commission** — per share (`commission_per_share`, default $0.005).
- **Slippage** (`slippage_bps`) + **volume-based market impact** (`impact_bps_per_adv` scaled by
  participation = shares / volume, capped at `max_volume_participation`).
- **Borrow fees** — annualized `borrow_rate_annual` accrued each event on the short leg's notional
  (per-event dt = 1/`periods_per_year`).
- **Latency** — signals are read `latency_events` steps in the past.
- **Risk exits** — stop-out at `stop_z`, **borrow recall** at `borrow_recall_z`, per-pair
  **drawdown liquidation** at `max_pair_drawdown`, and a minimum holding time `min_holding_events`.

Position sizing: `leg_notional` per leg, with β-scaled X-leg shares, each capped by volume
participation. `periods_per_year = 252·6.5·3600 ≈ 5.9M` (treats each event as ~1 second of a
6.5-hour trading day).

---

## 6. Portfolio construction (`portfolio.py`)

Given the accepted pairs for a window, allocate capital:

- **Score** each pair: `threshold_score · (−log₁₀ p_ADF) · 1/half_life · stability_bonus ·
  uncertainty_penalty` — rewards statistical evidence, fast reversion, stable params, low β
  uncertainty.
- **Correlation pruning:** drop a pair whose spread correlates ≥ `max_pair_correlation` (0.80) with
  an already-selected pair (avoid duplicated bets).
- **Weights** = normalized scores, then capped per-pair (`max_pair_weight` 0.35) and per-sector
  (`max_sector_weight` 0.50), renormalized.
- **Exposure:** gross capped by `max_gross_leverage` (1.5); reports a `net_beta_proxy` (Σ wᵢ·(1−|βᵢ|))
  as a beta-neutrality diagnostic.

---

## 7. Walk-forward validation (`walkforward.py`)

Rolling, fully out-of-sample:

1. Train on events `[start, start+train_events)` (default 8,000).
2. Discover + allocate using **only** that window.
3. Test (frozen params) on `[train_stop, train_stop+test_events)` (default 2,000).
4. Step forward by `step_events` (default 2,000) and repeat.

Per-pair equity curves are summed into a slice equity curve, stitched across slices, with a
portfolio-level **drawdown stop** (`portfolio_drawdown_stop` 0.12) that liquidates the book. The
combined equity curve is the only one reported as performance — it has never seen its own future.

---

## 8. Performance analytics (`analytics.py`)

From the equity curve (returns rₜ = Δequity/equity) and trade P&Ls, annualized with
`periods_per_year`:

- **Total / annualized return**, **annualized volatility** (std·√periods).
- **Sharpe** = mean(r)/std(r)·√periods; **Sortino** = mean(r)/downside_std·√periods.
- **Max drawdown** = min(equity/running_max − 1); **Calmar** = annualized_return/|maxDD|.
- **VaR₉₅** = 5th-percentile return; **CVaR₉₅** = mean of returns ≤ VaR (expected shortfall).
- **Trades, win rate, average trade P&L, turnover, tail ratio.**

---

## 9. Data formats & the synthetic generator

**Inputs (`data.py`):**
- Tick CSV: `timestamp,symbol,price[,volume]`
- Quote CSV: `timestamp,symbol,bid,ask[,volume,sector]` (mid used for research; bid/ask for fills)
- Polygon aggregate CSV: `timestamp,symbol,close[,volume]`

All are aligned into an `(n_events × n_symbols)` matrix with forward-fill for missing ticks.

**Synthetic universe** (`generate_synthetic_market_data`, default seed 7): builds `n_pairs` (4)
genuine cointegrated pairs — a base random-walk price plus a hedge leg `β·base + α + spread`, where
`spread` is a real OU process — and `n_noise_assets` (4) independent random walks. So the demo
universe has **12 symbols**, of which exactly 4 pairs are truly cointegrated. This gives a ground
truth to verify the discovery pipeline against.

---

## 10. Results (default demo: `--demo`, 20,000 events)

- Universe: 20,000 events, 12 symbols, **6 walk-forward slices**.
- Discovery (first window): 66 pairs tested → 6 pass uncorrected → **4 accepted under BH**
  (the 4 planted pairs).
- Out-of-sample portfolio performance:
  - Total return ≈ **0.021%**, annualized ≈ **10.9%**
  - **Sharpe ≈ 12.16**, Sortino ≈ 2.11
  - Max drawdown ≈ **−0.046%**, Calmar ≈ 235
  - Annualized vol ≈ 0.85%, **8 trades**, win rate **87.5%**, turnover ≈ $3.33M
  - VaR₉₅ ≈ 0, CVaR₉₅ ≈ −1.3e-7 (per event)
- Throughput benchmark: **~13M events/s** → a full 10M-tick replay ≈ **0.75 s** (target was <4 s).

> Honest framing: absolute returns are tiny because the strategy trades a clean synthetic universe
> conservatively (entry ~3.5σ). The meaningful read is risk-adjusted (Sharpe) and the
> *cost-erosion* demonstration: on a single pair, realistic net return is ~¼ of the frictionless
> "phantom" return.

---

## 11. Running it

```bash
# install (pyproject.toml): numpy, scipy, numba; pytest for tests
python3 -m pytest                                   # 15 tests

PYTHONPATH=src python3 -m stat_arb.cli --demo        # synthetic walk-forward
PYTHONPATH=src python3 -m stat_arb.cli --demo --report-dir reports/demo   # + JSON/MD report
PYTHONPATH=src python3 -m stat_arb.cli --demo --basket-size 3             # + Johansen baskets
PYTHONPATH=src python3 -m stat_arb.cli --csv ticks.csv                    # real tick data
PYTHONPATH=src python3 -m stat_arb.cli --quote-csv quotes.csv             # real quotes
PYTHONPATH=src python3 -m stat_arb.cli --benchmark-events 10000000        # throughput
```

CLI flags also expose `--events --train-events --test-events --step-events --max-pairs
--strict-diagnostics`. The CLI uses `ResearchConfig(correction="bh", min_r_squared=0.55,
max_half_life=500)`.

---

## 12. Key default parameters

- **Research:** adf_alpha 0.05, adf_lags 1, min_r_squared 0.65 (CLI 0.55), max_half_life 500,
  correction "bh", max_theta_cv 1.25.
- **Backtest:** initial_cash $1M, leg_notional $100k, commission $0.005/sh, half_spread 1 bp,
  slippage 0.5 bp, borrow 3%/yr, stop_z 5, max_pair_drawdown 8%, borrow_recall_z 6,
  min_holding_events 2, impact 20 bps/ADV, max_volume_participation 5%.
- **Walk-forward:** train 8,000 / test 2,000 / step 2,000, max 3 pairs/window, portfolio DD stop 12%.
- **Portfolio:** max gross leverage 1.5, max pair weight 0.35, max sector weight 0.50, max pair
  correlation 0.80.

---

## 13. Testing

15 unit tests (`tests/`) cover: data alignment/synthetic generation, ADF/MacKinnon correctness
(critical values, monotonicity, random-walk vs stationary), OU recovery, pair discovery (finds the
planted pair), the execution loop, portfolio allocation + reporting, walk-forward, baskets, and the
benchmark.

---

## 14. Showcase deliverable (`site/`)

An editorial, research-paper-style **PDF** (`site/statistical-arbitrage.pdf`) explaining the platform
end to end — typeset math (KaTeX), seven hand-rolled SVG figures, the per-window and full
performance tables — with every number generated from a real run via `site/export_data.py → data.json`
and printed by `site/build_pdf.sh` (headless Chrome). The reusable look is specified in
`QUANT_SHOWCASE_STYLE.md`.

---

## 15. Design decisions, approximations & limitations

- **Dependency-light by design:** NumPy + SciPy + Numba only; no pandas/statsmodels, so all the math
  is explicit and auditable.
- **Known approximations:** MacKinnon coefficients are the constant-only ("c") N=1 case; the Chow
  structural-break p-value uses a simple `1/(1+F)` proxy (not an exact F-distribution CDF); Johansen
  trace stats are reported without MacKinnon-Haug-Michelis critical-value tables.
- **Synthetic-data caveat:** the demo universe is clean by construction, so R²≈1 and ADF p-values are
  extreme (~1e-30). Real data would produce noisier, more realistic discovery.
- **Event = ~1 second:** the annualization constant assumes one event ≈ one second of a 6.5-hour
  day; adjust `periods_per_year` for other event cadences.
- **Not included:** live data feeds (file adapters only, for reproducibility), corporate-action
  handling beyond forward-fill, and a true tiered-commission schedule (flat per-share is used).

---

## 16. One-paragraph elevator description

A walk-forward statistical-arbitrage research platform for intraday pairs trading. A research layer
discovers cointegrated pairs (Engle–Granger OLS + ADF scored against the MacKinnon Dickey–Fuller
surface), fits Ornstein–Uhlenbeck mean-reversion dynamics via an exact AR(1) solver, selects
cost-aware z-score thresholds, and controls data-snooping with Benjamini–Hochberg / Bonferroni
corrections — all strictly in-sample. The execution layer receives frozen parameters and replays the
out-of-sample window in a Numba-compiled, path-dependent event loop with bid/ask fills, commission,
slippage, volume impact, borrow fees, latency, and stop/recall/drawdown liquidation. Pairs are
combined with score-weighted, correlation-pruned, capped portfolio allocation; performance is
reported post-friction (Sharpe, Sortino, drawdown, Calmar, VaR/CVaR, turnover) over rolling
walk-forward slices. The design's purpose is to eliminate the three things that make most backtests
lie: look-ahead bias, phantom alpha, and data-snooping.
