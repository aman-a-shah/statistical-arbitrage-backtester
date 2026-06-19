# Statistical Arbitrage Backtester

A Python research and execution sandbox for intraday pairs trading. It implements:

- Engle-Granger cointegration screening with a direct ADF implementation, scored against MacKinnon Dickey-Fuller p-value surfaces (not the Student-t distribution).
- Ornstein-Uhlenbeck parameter fitting from the spread's discrete AR(1) dynamics.
- Multiple-testing controls with Bonferroni and Benjamini-Hochberg procedures.
- Walk-forward train/test validation with no look-ahead normalization.
- Structural-break diagnostics, rolling parameter stability checks, and parameter uncertainty estimates.
- Dependency-free Johansen-style diagnostics for multi-asset basket research.
- Quote-aware execution using bid/ask data when available, with latency, volume-based impact, commissions, borrow fees, stop-outs, borrow recalls, and drawdown liquidation.
- Portfolio-level allocation with score weighting, correlation pruning, sector caps, gross exposure limits, and beta-neutrality diagnostics.
- Post-friction risk analytics: Sharpe, Sortino, drawdown, Calmar, VaR, CVaR, turnover, win rate, and trade-level PnL.
- Experiment reports that save reproducible JSON and Markdown artifacts.
- Benchmark tooling for event-loop throughput.

Run a full synthetic demo:

```bash
PYTHONPATH=src python3 -m stat_arb.cli --demo
```

Run a synthetic demo and save research artifacts:

```bash
PYTHONPATH=src python3 -m stat_arb.cli --demo --report-dir reports/demo
PYTHONPATH=src python3 -m stat_arb.cli --demo --basket-size 3
```

Run with real files:

```bash
PYTHONPATH=src python3 -m stat_arb.cli --csv ticks.csv
PYTHONPATH=src python3 -m stat_arb.cli --quote-csv quotes.csv
PYTHONPATH=src python3 -m stat_arb.cli --polygon-csv polygon_aggregates.csv
```

Run an event-loop benchmark:

```bash
PYTHONPATH=src python3 -m stat_arb.cli --benchmark-events 1000000
```

Run tests:

```bash
python3 -m pytest
```

The implementation avoids pandas/statsmodels so it can run in lean environments while keeping the math explicit.

## Showcase PDF

`site/` renders an editorial, research-paper-style **PDF** that explains the platform end to end —
the math (typeset with KaTeX), seven figures, and the full performance report. Every number and
chart is generated from a real engine run, not mocked. The HTML/CSS/JS in `site/` is the rendering
engine; headless Chrome prints it to PDF.

Build the PDF (regenerates data, then renders `site/statistical-arbitrage.pdf`):

```bash
bash site/build_pdf.sh
```

Or iterate on the page in a browser:

```bash
PYTHONPATH=src python3 site/export_data.py   # writes site/data.json from a live run
python3 -m http.server 8011 --directory site # then open http://localhost:8011
```

The charts are hand-rolled dependency-free SVG (`site/charts.js`); KaTeX and the web fonts load
from a CDN. The reusable design spec for this look lives in `QUANT_SHOWCASE_STYLE.md`.

## Input Formats

Tick CSV:

```text
timestamp,symbol,price,volume
2025-01-02T09:30:00,AAPL,187.10,12000
```

Quote CSV:

```text
timestamp,symbol,bid,ask,volume,sector
2025-01-02T09:30:00,AAPL,187.09,187.11,12000,TECH
```

Polygon-style aggregate CSV:

```text
timestamp,symbol,close,volume
2025-01-02T09:30:00,AAPL,187.10,12000
```

## Why This Is Built Like A Quant Research Platform

The code intentionally separates research from execution. Pair discovery, OU fitting, multiple-testing correction, diagnostics, and threshold selection happen only in the training window. The out-of-sample simulator receives frozen parameters, then handles path-dependent execution in a compiled loop. That separation is the core defense against look-ahead bias.

The system also reports why a pair was selected: ADF evidence, OU half-life, threshold score, parameter uncertainty, stability diagnostics, structural-break flags, allocation weight, and realized post-friction performance.
