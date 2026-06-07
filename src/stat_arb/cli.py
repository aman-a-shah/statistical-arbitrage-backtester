from __future__ import annotations

import argparse
from pathlib import Path

from stat_arb.benchmark import benchmark_event_loop
from stat_arb.baskets import discover_baskets
from stat_arb.data import generate_synthetic_market_data, load_polygon_aggregate_csv, load_quote_csv, load_tick_csv
from stat_arb.reporting import write_experiment_report
from stat_arb.research import ResearchConfig
from stat_arb.walkforward import WalkForwardConfig, run_walk_forward


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a statistical arbitrage walk-forward backtest.")
    parser.add_argument("--demo", action="store_true", help="run on synthetic intraday data")
    parser.add_argument("--csv", type=Path, help="CSV with timestamp,symbol,price[,volume]")
    parser.add_argument("--quote-csv", type=Path, help="CSV with timestamp,symbol,bid,ask[,volume,sector]")
    parser.add_argument("--polygon-csv", type=Path, help="Polygon-style aggregate CSV with timestamp,symbol,close[,volume]")
    parser.add_argument("--report-dir", type=Path, help="write JSON and Markdown experiment report")
    parser.add_argument("--benchmark-events", type=int, help="run event-loop benchmark with this many synthetic events")
    parser.add_argument("--strict-diagnostics", action="store_true", help="reject pairs flagged by structural-break diagnostics")
    parser.add_argument("--events", type=int, default=20_000, help="synthetic event count")
    parser.add_argument("--train-events", type=int, default=8_000)
    parser.add_argument("--test-events", type=int, default=2_000)
    parser.add_argument("--step-events", type=int, default=2_000)
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--basket-size", type=int, help="also scan multi-asset baskets of this size")
    args = parser.parse_args()

    if args.benchmark_events:
        result = benchmark_event_loop(events=args.benchmark_events)
        print("Event Loop Benchmark")
        print(f"events={result.events:,}")
        print(f"elapsed_seconds={result.elapsed_seconds:.6f}")
        print(f"events_per_second={result.events_per_second:,.0f}")
        print(f"trades={result.trades}")
        return

    if args.csv:
        data = load_tick_csv(args.csv)
    elif args.quote_csv:
        data = load_quote_csv(args.quote_csv)
    elif args.polygon_csv:
        data = load_polygon_aggregate_csv(args.polygon_csv)
    elif args.demo:
        data = generate_synthetic_market_data(n_events=args.events)
    else:
        parser.error("use --demo, --csv PATH, --quote-csv PATH, --polygon-csv PATH, or --benchmark-events N")

    config = WalkForwardConfig(
        train_events=args.train_events,
        test_events=args.test_events,
        step_events=args.step_events,
        max_pairs_per_window=args.max_pairs,
        research=ResearchConfig(
            correction="bh",
            min_r_squared=0.55,
            max_half_life=500.0,
            reject_regime_breaks=args.strict_diagnostics,
        ),
    )
    result = run_walk_forward(data, config)
    report = result.report

    print("Statistical Arbitrage Walk-Forward Backtest")
    print(f"events={data.n_events:,} symbols={data.n_symbols} slices={len(result.slices)}")
    print(f"total_return={report.total_return:.4%}")
    print(f"annualized_return={report.annualized_return:.4%}")
    print(f"sharpe={report.sharpe:.3f} sortino={report.sortino:.3f}")
    print(f"max_drawdown={report.max_drawdown:.4%} calmar={report.calmar:.3f}")
    print(f"trades={report.trades} win_rate={report.win_rate:.2%}")
    print(f"turnover=${report.turnover:,.0f}")
    print(f"var95={report.value_at_risk_95:.6f} cvar95={report.conditional_value_at_risk_95:.6f}")
    print()
    print("Walk-forward slices")
    for idx, wf_slice in enumerate(result.slices, start=1):
        pair_names = ", ".join(pair.name for pair in wf_slice.selected_pairs) or "none"
        print(
            f"{idx:02d}: train=[{wf_slice.train_start},{wf_slice.train_stop}) "
            f"test=[{wf_slice.test_start},{wf_slice.test_stop}) "
            f"accepted={wf_slice.research.accepted_pairs} selected={pair_names} "
            f"gross=${wf_slice.allocation.gross_exposure:,.0f}"
        )
    if args.basket_size:
        baskets = discover_baskets(data.window(0, min(data.n_events, args.train_events)), basket_size=args.basket_size, max_baskets=100)
        print()
        print("Basket diagnostics")
        for basket in baskets[:5]:
            symbols = "/".join(basket.symbols)
            print(f"{symbols}: johansen_rank={basket.johansen.rank} trace0={basket.johansen.trace_statistics[0]:.3f}")
    if args.report_dir:
        json_path, md_path = write_experiment_report(result, args.report_dir)
        print()
        print(f"wrote_report={md_path}")
        print(f"wrote_summary={json_path}")


if __name__ == "__main__":
    main()
