from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceReport:
    total_return: float
    annualized_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    volatility: float
    trades: int
    win_rate: float
    average_trade_pnl: float
    turnover: float
    value_at_risk_95: float
    conditional_value_at_risk_95: float
    tail_ratio: float


def compute_performance(
    equity: np.ndarray,
    trade_pnls: np.ndarray | None = None,
    turnover: float = 0.0,
    periods_per_year: float = 252 * 6.5 * 60 * 60,
) -> PerformanceReport:
    equity = np.asarray(equity, dtype=np.float64)
    if equity.size < 2:
        raise ValueError("equity curve must contain at least two points")
    returns = np.diff(equity) / np.maximum(equity[:-1], 1e-12)
    total_return = float(equity[-1] / equity[0] - 1.0)
    annualized_return = float((1.0 + total_return) ** (periods_per_year / max(1, returns.size)) - 1.0)
    volatility = float(np.std(returns, ddof=1) * np.sqrt(periods_per_year)) if returns.size > 1 else 0.0
    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    sharpe = float(mean / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
    downside = returns[returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if downside.size > 1 else 0.0
    sortino = float(mean / downside_std * np.sqrt(periods_per_year)) if downside_std > 0 else 0.0
    running_max = np.maximum.accumulate(equity)
    drawdowns = equity / np.maximum(running_max, 1e-12) - 1.0
    max_drawdown = float(np.min(drawdowns))
    calmar = float(annualized_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0

    pnls = np.asarray(trade_pnls if trade_pnls is not None else [], dtype=np.float64)
    trades = int(pnls.size)
    win_rate = float(np.mean(pnls > 0)) if trades else 0.0
    average_trade_pnl = float(np.mean(pnls)) if trades else 0.0
    var_95 = float(np.percentile(returns, 5)) if returns.size else 0.0
    tail_losses = returns[returns <= var_95]
    cvar_95 = float(np.mean(tail_losses)) if tail_losses.size else 0.0
    upper_tail = abs(float(np.percentile(returns, 95))) if returns.size else 0.0
    lower_tail = abs(float(np.percentile(returns, 5))) if returns.size else 0.0
    tail_ratio = upper_tail / lower_tail if lower_tail > 0 else 0.0
    return PerformanceReport(
        total_return=total_return,
        annualized_return=annualized_return,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        calmar=calmar,
        volatility=volatility,
        trades=trades,
        win_rate=win_rate,
        average_trade_pnl=average_trade_pnl,
        turnover=float(turnover),
        value_at_risk_95=var_95,
        conditional_value_at_risk_95=cvar_95,
        tail_ratio=tail_ratio,
    )
