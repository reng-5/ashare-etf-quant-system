"""Interactive ETF backtests using the project's market data and engine."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import yaml

# Streamlit executes this script from app/, which is outside the src package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.metrics import calculate_metrics
from src.backtest.runner import (
    ADDITIONAL_COLUMNS, CORE_COLUMNS, DATE_COLUMNS, RATIO_COLUMNS, rebase_daily, run_comparison,
)
from src.data.loader import CACHE_PATH, CONFIG_PATH, load_market_data
from src.viz.charts import plotly_allocation, plotly_annual_returns, plotly_nav


PERIODS = {
    "full_sample": "全样本",
    "in_sample": "样本内（IS）",
    "out_of_sample": "样本外（OOS）",
    "custom": "自定义日期",
}
STRATEGIES = {
    "full": "完整策略",
    "factors_only": "纯多因子",
    "equal_weight": "风险资产等权",
    "benchmark": "沪深 300",
}
FREQUENCIES = {"M": "M · 月末", "2W": "2W · 双周", "W": "W · 每周"}
TRADE_DIRECTIONS = {"all": "全部", "BUY": "买入", "SELL": "卖出"}


@st.cache_data(show_spinner=False)
def _market_data(cache_mtime: int | None) -> pd.DataFrame:
    """Invalidate the display cache when the underlying market panel changes."""
    return load_market_data()


def _parameters(config):
    settings = config["strategy"]
    backtest = config["backtest"]
    periods = config["periods"]
    pool_size = len(config["assets"]["sectors"])

    with st.sidebar:
        st.header("回测参数")
        segment = st.selectbox("回测区间", list(PERIODS), format_func=PERIODS.__getitem__, key="segment")
        with st.form("backtest_parameters", border=False):
            dates = None
            if segment == "custom":
                first = pd.Timestamp(periods["in_sample"]["start"]).date()
                last = pd.Timestamp(periods["out_of_sample"]["end"]).date()
                dates = st.date_input(
                    "起止日期", value=(first, last), min_value=first, max_value=last,
                    format="YYYY-MM-DD", key="custom_dates",
                )

            modes = ("full", "factors_only", "equal_weight")
            mode = st.selectbox(
                "策略模式", modes, index=modes.index(settings["mode"]),
                format_func=STRATEGIES.__getitem__, key="mode",
            )
            with st.expander("高级参数", expanded=False):
                frequency = st.selectbox(
                    "调仓频率", list(FREQUENCIES), index=list(FREQUENCIES).index(settings["rebalance_frequency"]),
                    format_func=FREQUENCIES.__getitem__, key="frequency",
                )
                top_k = st.number_input("选基数量", 1, pool_size, settings["top_k"], step=1, key="top_k")
                target_vol = st.number_input(
                    "目标波动率（%）", 0.1, 100.0, settings["timing"]["target_vol"] * 100,
                    step=1.0, format="%.1f", key="target_vol",
                )
                weight_band = st.number_input(
                    "无交易缓冲带（%）", 0.0, 100.0, backtest["min_weight_diff"] * 100,
                    step=0.5, format="%.1f", key="min_weight_diff",
                )
                fee_column, slip_column = st.columns(2)
                commission = fee_column.number_input(
                    "佣金率（%）", 0.0, 99.0, backtest["commission_rate"] * 100,
                    step=0.005, format="%.3f", key="commission",
                )
                slippage = slip_column.number_input(
                    "滑点率（%）", 0.0, 99.0, backtest["slippage"] * 100,
                    step=0.005, format="%.3f", key="slippage",
                )
            submitted = st.form_submit_button("运行回测", type="primary", width="stretch")

    active = deepcopy(config)
    active["strategy"].update(mode=mode, rebalance_frequency=frequency, top_k=top_k)
    active["strategy"]["keep_rank"] = max(settings["keep_rank"], top_k)
    active["strategy"]["timing"]["target_vol"] = target_vol / 100
    active["backtest"].update(
        min_weight_diff=weight_band / 100, commission_rate=commission / 100, slippage=slippage / 100,
    )
    return active, segment, dates, submitted


def _render_comparison(result, mode):
    columns = {**CORE_COLUMNS, "trading_cost_ratio": "交易成本占比", **ADDITIONAL_COLUMNS}
    table = result.metrics[list(columns)].reset_index()
    table["segment"] = table["segment"].map(PERIODS)
    table["mode"] = table["mode"].map(STRATEGIES)
    table = table.rename(columns={"segment": "区间", "mode": "策略", **columns})
    formatting = {"区间": st.column_config.TextColumn(pinned=True), "策略": st.column_config.TextColumn(pinned=True)}
    for key, label in columns.items():
        if key in DATE_COLUMNS:
            formatting[label] = st.column_config.DatetimeColumn(format="YYYY-MM-DD")
        else:
            formatting[label] = st.column_config.NumberColumn(format="%.3f" if key in RATIO_COLUMNS else "percent")
    st.subheader("策略绩效对比")
    st.dataframe(table, column_config=formatting, hide_index=True, width="stretch")
    st.plotly_chart(
        plotly_annual_returns(result, mode=mode), theme=None, key="annual_returns",
        config={"displaylogo": False},
    )


def _render_ledger(run, market_data, assets, first, last):
    st.plotly_chart(
        plotly_allocation(run, market_data, assets, start=first, end=last),
        theme=None, key="allocation", config={"displaylogo": False},
    )
    st.subheader("成交明细")
    trades = run.trades_df
    trades = trades.loc[trades["exec_date"].between(first, last)]
    ticker_column, side_column = st.columns([3, 2])
    tickers = ticker_column.multiselect(
        "标的", sorted(trades["ticker"].unique()), placeholder="全部标的", key="trade_tickers",
    )
    side = side_column.selectbox(
        "买卖方向", list(TRADE_DIRECTIONS), format_func=TRADE_DIRECTIONS.__getitem__, key="trade_side",
    )
    if tickers:
        trades = trades.loc[trades["ticker"].isin(tickers)]
    if side != "all":
        trades = trades.loc[trades["side"].eq(side)]

    st.caption(f"符合条件的成交 {len(trades):,} 笔")
    displayed = trades.rename(columns={
        "signal_date": "信号日", "exec_date": "成交日", "ticker": "标的", "side": "方向",
        "shares": "份数", "exec_price": "成交价", "notional": "成交额",
        "commission": "佣金", "slippage_cost": "滑点成本",
    })
    st.dataframe(
        displayed, hide_index=True, width="stretch", height=350,
        column_config={
            "信号日": st.column_config.DatetimeColumn(format="YYYY-MM-DD"),
            "成交日": st.column_config.DatetimeColumn(format="YYYY-MM-DD"),
            "份数": st.column_config.NumberColumn(format="%d"),
            "成交价": st.column_config.NumberColumn(format="%.4f"),
            **{
                column: st.column_config.NumberColumn(format="%.2f")
                for column in ("成交额", "佣金", "滑点成本")
            },
        },
    )
    st.download_button(
        "下载筛选后的成交 CSV", data=trades.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig"),
        file_name=f"trades_{first.date()}_{last.date()}.csv", mime="text/csv",
        disabled=trades.empty, on_click="ignore",
    )


def main():
    st.set_page_config(page_title="量化系统", layout="wide")
    st.html("""
    <style>
        [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {display: none;}
        [data-testid="stMainBlockContainer"] {max-width: 1440px; padding-top: 2.5rem;}
        [data-testid="stMetric"] {border-radius: 12px; padding: 0.3rem 0.35rem;}
        [data-testid="stMetricValue"] {font-size: clamp(1.05rem, 1.7vw, 1.45rem);}
        [data-testid="stMetricValue"] > div {white-space: normal; overflow-wrap: anywhere;}
        [data-testid="stTabs"] [role="tablist"] {gap: 1.15rem;}
    </style>
    """)
    st.title("量化系统")

    with CONFIG_PATH.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    cache_mtime = CACHE_PATH.stat().st_mtime_ns if CACHE_PATH.is_file() else None
    market_data = _market_data(cache_mtime)
    active, segment, dates, submitted = _parameters(config)
    mode = active["strategy"]["mode"]

    current = st.session_state.get("backtest_result")
    if submitted or current is None:
        custom_bounds = None
        if segment == "custom":
            if not dates or len(dates) != 2:
                st.sidebar.error("请选择开始和结束日期。")
            else:
                first, last = map(pd.Timestamp, dates)
                if len(market_data.loc[first:last]) >= 2:
                    custom_bounds = first, last
                else:
                    st.sidebar.error("自定义区间至少需要两个交易日。")

        if segment != "custom" or custom_bounds is not None:
            with st.spinner("正在计算因子、撮合成交并汇总绩效…"):
                result = run_comparison(
                    market_data, active, equal_weight_frequency=active["strategy"]["rebalance_frequency"],
                )
                if custom_bounds is not None:
                    selected = {
                        name: rebase_daily(result.runs[name].daily_df, *custom_bounds)
                        for name in (mode, "benchmark")
                    }
                    result = replace(result, segments={**result.segments, "custom": selected})
                    settings = active["backtest"]
                    metrics = calculate_metrics(
                        selected[mode], annualization_days=settings["annualization_days"],
                        rf=settings["rf"], initial_capital=settings["initial_capital"],
                    )
                else:
                    metrics = result.metrics.loc[(segment, mode)]
            current = result, metrics, active, segment, market_data
            st.session_state["backtest_result"] = current

    if current is None:
        st.stop()
    result, metrics, active, segment, run_market_data = current
    mode = active["strategy"]["mode"]
    selected_daily = result.segments[segment][mode]
    first, last = selected_daily.index[[0, -1]]
    frequency = FREQUENCIES[active["strategy"]["rebalance_frequency"]]
    st.caption(f"{STRATEGIES[mode]}  ·  {PERIODS[segment]}  ·  {first.date()} 至 {last.date()}  ·  {frequency}")

    overview, comparison, ledger = st.tabs(["概览与净值", "消融与基准对比", "仓位与成交账本"])
    with overview:
        keys = ("cumulative_return", "cagr", "max_drawdown", "sharpe", "annualized_excess_return")
        for column, key in zip(st.columns(len(keys)), keys, strict=True):
            value = metrics[key]
            display = (f"{value:.3f}" if key == "sharpe" else f"{value:.2%}") if pd.notna(value) else "—"
            column.metric(CORE_COLUMNS[key], display, border=True)
        st.plotly_chart(
            plotly_nav(result, mode=mode, segment=segment),
            theme=None, key="nav_and_drawdown", config={"displaylogo": False},
        )
    with comparison:
        _render_comparison(result, mode)
    with ledger:
        _render_ledger(result.runs[mode], run_market_data, active["assets"], first, last)


if __name__ == "__main__":
    main()
