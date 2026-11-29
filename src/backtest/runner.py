"""Evaluate the benchmark and strategy variants on the same trading calendar."""

from dataclasses import dataclass

import pandas as pd
import yaml

from ..data.loader import CONFIG_PATH, load_market_data
from ..strategy.factors import calculate_factors
from ..strategy.signals import generate_target_weights
from .engine import BacktestResult, run_backtest
from .metrics import calculate_metrics


@dataclass
class ComparisonResult:
    """Continuous runs, rebased daily tables by segment and mode, and metrics."""

    runs: dict[str, BacktestResult]
    segments: dict[str, dict[str, pd.DataFrame]]
    metrics: pd.DataFrame


def rebase_daily(daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Slice a continuous ledger and use the requested period's first close as base."""
    segment = daily.loc[start:end].copy()
    if segment.empty:
        raise ValueError(f"no backtest sessions from {start.date()} to {end.date()}")
    segment["norm_nav"] = segment["nav"] / segment["nav"].iloc[0]
    segment["benchmark_norm_nav"] = segment["benchmark_norm_nav"] / segment["benchmark_norm_nav"].iloc[0]
    segment["daily_return"] = segment["norm_nav"].pct_change(fill_method=None).fillna(0.0)
    return segment


def run_comparison(
    market_data: pd.DataFrame, config: dict, *, equal_weight_frequency: str = "M",
) -> ComparisonResult:
    """Run all modes continuously and then evaluate each configured date range."""
    periods = config["periods"]
    in_sample = pd.Timestamp(periods["in_sample"]["start"]), pd.Timestamp(periods["in_sample"]["end"])
    out_of_sample = (
        pd.Timestamp(periods["out_of_sample"]["start"]),
        pd.Timestamp(periods["out_of_sample"]["end"]),
    )
    start, end = in_sample[0], out_of_sample[1]
    calendar = market_data.index
    first_session = calendar.searchsorted(start)
    if first_session == 0 or first_session == len(calendar):
        raise ValueError("the benchmark requires a trading session before the sample entry")

    # A signal on the last warm-up session enters the reference at the first sample open.
    benchmark = config["assets"]["benchmark"]
    targets = {"benchmark": pd.DataFrame(1.0, index=calendar[[first_session - 1]], columns=[benchmark])}
    factors = calculate_factors(market_data, config)
    equal_weight_config = {
        **config, "strategy": {**config["strategy"], "rebalance_frequency": equal_weight_frequency}
    }
    for mode in ("equal_weight", "factors_only", "full"):
        strategy_config = equal_weight_config if mode == "equal_weight" else config
        targets[mode] = generate_target_weights(
            market_data, strategy_config, trading_calendar=calendar, factors=factors, mode=mode,
        )
    runs = {
        mode: run_backtest(market_data, weights, config, start=start, end=end)
        for mode, weights in targets.items()
    }

    ranges = {"full_sample": (start, end), "in_sample": in_sample, "out_of_sample": out_of_sample}
    settings = config["backtest"]
    segments, statistics = {}, {}
    for label, (first, last) in ranges.items():
        segments[label] = {}
        for mode, run in runs.items():
            daily = rebase_daily(run.daily_df, first, last)
            segments[label][mode] = daily
            statistics[label, mode] = calculate_metrics(
                daily,
                annualization_days=settings["annualization_days"],
                rf=settings["rf"],
                initial_capital=settings["initial_capital"],
            )
    metrics = pd.DataFrame.from_dict(statistics, orient="index").rename_axis(index=["segment", "mode"])
    return ComparisonResult(runs, segments, metrics)


CORE_COLUMNS = {
    "cumulative_return": "累计收益",
    "cagr": "年化收益",
    "max_drawdown": "最大回撤",
    "sharpe": "夏普",
    "annualized_excess_return": "超额年化",
    "annualized_turnover": "年化换手",
}
ADDITIONAL_COLUMNS = {
    "drawdown_peak": "回撤峰值日",
    "drawdown_trough": "回撤谷值日",
    "annualized_volatility": "年化波动",
    "calmar": "Calmar",
    "sortino": "Sortino",
    "information_ratio": "IR",
    "monthly_win_rate": "月度胜率",
    "trading_cost_ratio": "交易成本占比",
}
DATE_COLUMNS = {"drawdown_peak", "drawdown_trough"}
RATIO_COLUMNS = {"sharpe", "calmar", "sortino", "information_ratio"}


def _print_table(table: pd.DataFrame, columns: dict[str, str]) -> None:
    display = table[list(columns)].copy()
    for key in columns:
        if key in DATE_COLUMNS:
            display[key] = display[key].map(lambda value: value.strftime("%Y-%m-%d") if pd.notna(value) else "—")
        elif key in RATIO_COLUMNS:
            display[key] = display[key].map(lambda value: f"{value:.3f}" if pd.notna(value) else "—")
        else:
            display[key] = display[key].map(lambda value: f"{value:.2%}" if pd.notna(value) else "—")
    print(display.rename(columns=columns).rename_axis("策略").to_string())


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    result = run_comparison(load_market_data(), config)
    labels = {"full_sample": "全样本", "in_sample": "样本内（IS）", "out_of_sample": "样本外（OOS）"}
    for segment, title in labels.items():
        dates = result.segments[segment]["benchmark"].index
        print(f"\n{title} {dates[0].date()} 至 {dates[-1].date()}")
        table = result.metrics.loc[segment]
        _print_table(table, CORE_COLUMNS)
        print()
        _print_table(table, ADDITIONAL_COLUMNS)

    full = result.runs["full"]
    cost_share = result.metrics.loc[("full_sample", "full"), "trading_cost_ratio"]
    print(
        f"\nfull 策略全样本成交 {len(full.trades_df)} 笔，"
        f"交易成本占初始资金 {cost_share:.2%}，关键买卖或切换点 {len(full.key_events_df)} 个。"
    )


if __name__ == "__main__":
    main()
