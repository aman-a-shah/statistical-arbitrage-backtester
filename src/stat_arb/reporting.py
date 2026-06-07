from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from stat_arb.walkforward import WalkForwardResult


def write_experiment_report(result: WalkForwardResult, output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "experiment_summary.json"
    md_path = output / "experiment_report.md"
    summary = _result_summary(result)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    md_path.write_text(_markdown_report(summary))
    return json_path, md_path


def _result_summary(result: WalkForwardResult) -> dict[str, Any]:
    return {
        "performance": _jsonable(result.report),
        "equity_points": int(result.equity.size),
        "final_equity": float(result.equity[-1]) if result.equity.size else 0.0,
        "slices": [
            {
                "train": [s.train_start, s.train_stop],
                "test": [s.test_start, s.test_stop],
                "tested_pairs": s.research.tested_pairs,
                "accepted_pairs": s.research.accepted_pairs,
                "selected_pairs": [p.name for p in s.selected_pairs],
                "allocated_pairs": [
                    {
                        "pair": a.pair.name,
                        "weight": a.weight,
                        "capital": a.capital,
                        "leg_notional": a.leg_notional,
                        "expected_score": a.expected_score,
                    }
                    for a in s.allocation.allocations
                ],
                "gross_exposure": s.allocation.gross_exposure,
                "net_beta_proxy": s.allocation.net_beta_proxy,
                "rejected_pairs": list(s.allocation.rejected_pairs),
            }
            for s in result.slices
        ],
    }


def _markdown_report(summary: dict[str, Any]) -> str:
    perf = summary["performance"]
    lines = [
        "# Statistical Arbitrage Experiment Report",
        "",
        "## Performance",
        "",
        f"- Total return: {perf['total_return']:.4%}",
        f"- Annualized return: {perf['annualized_return']:.4%}",
        f"- Sharpe: {perf['sharpe']:.3f}",
        f"- Sortino: {perf['sortino']:.3f}",
        f"- Max drawdown: {perf['max_drawdown']:.4%}",
        f"- Calmar: {perf['calmar']:.3f}",
        f"- VaR 95: {perf['value_at_risk_95']:.6f}",
        f"- CVaR 95: {perf['conditional_value_at_risk_95']:.6f}",
        f"- Trades: {perf['trades']}",
        f"- Win rate: {perf['win_rate']:.2%}",
        "",
        "## Walk-Forward Windows",
        "",
    ]
    for idx, item in enumerate(summary["slices"], start=1):
        allocated = ", ".join(a["pair"] for a in item["allocated_pairs"]) or "none"
        lines.append(
            f"{idx}. train={item['train']} test={item['test']} "
            f"accepted={item['accepted_pairs']} allocated={allocated} "
            f"gross=${item['gross_exposure']:,.0f}"
        )
    lines.append("")
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _jsonable(val) for key, val in asdict(value).items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
