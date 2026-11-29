"""Compute segment-level performance from the real daily account ledger."""

import numpy as np
import pandas as pd


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def calculate_metrics(
    daily_df: pd.DataFrame,
    *,
    annualization_days: int = 252,
    rf: float = 0.02,
    initial_capital: float = 1_000_000,
) -> dict:
    """Use each segment's first close as base and its following closes for returns."""
    index = daily_df.index
    if (
        daily_df.empty
        or not isinstance(index, pd.DatetimeIndex)
        or index.hasnans
        or not index.is_monotonic_increasing
        or not index.is_unique
    ):
        raise ValueError("daily_df must have a nonempty, strictly increasing trading-date index")
    if (
        not np.isfinite([annualization_days, initial_capital, rf]).all()
        or annualization_days <= 0
        or initial_capital <= 0
        or rf <= -1
    ):
        raise ValueError("annualization and initial capital must be positive, and rf must exceed -1")

    levels = daily_df.loc[:, ["nav", "benchmark_norm_nav"]]
    if not np.isfinite(levels.to_numpy()).all() or levels.le(0).any().any():
        raise ValueError("portfolio and benchmark NAV must be finite and positive")
    levels = levels.div(levels.iloc[0])
    # A fractional index holding and the index path can differ by floating-point roundoff only.
    if np.allclose(levels["nav"], levels["benchmark_norm_nav"], rtol=8 * np.finfo(float).eps, atol=0):
        levels["benchmark_norm_nav"] = levels["nav"]

    returns = levels.pct_change(fill_method=None).iloc[1:]
    daily_return = returns["nav"]
    daily_rf = np.expm1(np.log1p(rf) / annualization_days)
    excess = daily_return - daily_rf
    active = daily_return - returns["benchmark_norm_nav"]
    annualization_factor = np.sqrt(annualization_days)
    daily_volatility = daily_return.std(ddof=1)
    downside = np.sqrt(excess.clip(upper=0).pow(2).mean())

    cumulative = float(levels["nav"].iloc[-1] - 1)
    if len(returns):
        cagr, benchmark_cagr = levels.iloc[-1].pow(annualization_days / len(returns)).sub(1)
    else:
        cagr = benchmark_cagr = float("nan")

    nav = levels["nav"]
    drawdowns = nav.div(nav.cummax()).sub(1)
    trough = drawdowns.idxmin()
    decline = float(drawdowns.loc[trough])
    peak = nav.loc[:trough].idxmax()

    # The first month's return starts at the segment's first available close.
    month_ends = levels.groupby(index.to_period("M")).tail(1).index
    monthly = levels.loc[index[:1].union(month_ends)].pct_change(fill_method=None).iloc[1:]
    monthly_win_rate = float(monthly["nav"].gt(monthly["benchmark_norm_nav"]).mean())

    return {
        "cumulative_return": cumulative,
        "cagr": float(cagr),
        "max_drawdown": decline,
        "drawdown_peak": peak,
        "drawdown_trough": trough,
        "sharpe": _ratio(excess.mean() * annualization_factor, daily_volatility),
        "annualized_volatility": float(daily_volatility * annualization_factor),
        "calmar": _ratio(cagr, -decline),
        "sortino": _ratio(excess.mean() * annualization_factor, downside),
        "annualized_excess_return": float(cagr - benchmark_cagr),
        "information_ratio": _ratio(active.mean() * annualization_factor, active.std(ddof=1)),
        "monthly_win_rate": monthly_win_rate,
        "annualized_turnover": float(daily_df["turnover"].sum() * annualization_days / len(index)),
        "trading_cost_ratio": float(daily_df["trade_cost"].sum() / initial_capital),
    }
