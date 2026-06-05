from __future__ import annotations

import argparse
from pathlib import Path

from stat_arb.data import generate_synthetic_market_data, load_tick_csv
from stat_arb.research import ResearchConfig
from stat_arb.walkforward import WalkForwardConfig, run_walk_forward


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a statistical arbitrage walk-forward backtest.")
    parser.add_argument("--demo", action="store_true", help="run on synthetic intraday data")
    parser.add_argument("--csv", type=Path, help="CSV with timestamp,symbol,price[,volume]")
    parser.add_argument("--events", type=int, default=20_000, help="synthetic event count")
    parser.add_argument("--train-events", type=int, default=8_000)
    parser.add_argument("--test-events", type=int, default=2_000)
    parser.add_argument("--step-events", type=int, default=2_000)
    parser.add_argument("--max-pairs", type=int, default=3)
    args = parser.parse_args()

    if args.csv:
        data = load_tick_csv(args.csv)
    elif args.demo:
        data = generate_synthetic_market_data(n_events=args.events)
    else:
        parser.error("use --demo or --csv PATH")

    config = WalkForwardConfig(
        train_events=args.train_events,
        test_events=args.test_events,
        step_events=args.step_events,
        max_pairs_per_window=args.max_pairs,
        research=ResearchConfig(correction="bh", min_r_squared=0.55, max_half_life=500.0),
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
    print()
    print("Walk-forward slices")
    for idx, wf_slice in enumerate(result.slices, start=1):
        pair_names = ", ".join(pair.name for pair in wf_slice.selected_pairs) or "none"
        print(
            f"{idx:02d}: train=[{wf_slice.train_start},{wf_slice.train_stop}) "
            f"test=[{wf_slice.test_start},{wf_slice.test_stop}) "
            f"accepted={wf_slice.research.accepted_pairs} selected={pair_names}"
        )


if __name__ == "__main__":
    main()
