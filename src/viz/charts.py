"""Static and interactive views of the same marked-to-market backtest ledger."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


MODES = ("full", "factors_only", "equal_weight", "benchmark")
MODE_LABELS = {
    "full": "完整策略",
    "factors_only": "纯因子",
    "equal_weight": "等权组合",
    "benchmark": "沪深 300",
}
MODE_COLORS = {
    "full": "#164B83",
    "factors_only": "#7151A2",
    "equal_weight": "#B56A24",
    "benchmark": "#68798A",
}
SEGMENT_LABELS = {"full_sample": "全样本", "in_sample": "样本内", "out_of_sample": "样本外"}
ASSET_COLORS = {
    "权益": "#28639A",
    "黄金": "#C89437",
    "国债": "#6A8C79",
    "货币基金及现金": "#B8C6D1",
}
EVENT_STYLES = {
    "BUY": ("权益加仓", "#148050", "^", "triangle-up"),
    "SELL": ("权益减仓", "#B6334C", "v", "triangle-down"),
}
TEXT = "#21384A"
GRID = "#E1E8EE"
MUTED = "#516578"
CHINESE_FONTS = (
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC",
    "Source Han Sans SC", "PingFang SC", "WenQuanYi Zen Hei", "Arial Unicode MS",
)


def _drawdown(nav: pd.Series) -> pd.Series:
    return nav.div(nav.cummax()).sub(1.0)


def _event_points(run, nav: pd.Series) -> pd.DataFrame:
    events = run.key_events_df
    important = events["equity_weight_change"].abs().ge(0.25 - 1e-12)
    return events.loc[important & events["exec_date"].isin(nav.index)]


def _allocation(run, market_data: pd.DataFrame, assets: dict, start=None, end=None) -> pd.DataFrame:
    first = pd.Timestamp(start) if start is not None else None
    last = pd.Timestamp(end) if end is not None else None
    daily = run.daily_df.loc[first:last]
    holdings = run.positions_df.loc[daily.index]
    closes = market_data.xs("Adj Close", axis="columns", level="Field")
    marks = holdings.mul(closes.loc[holdings.index, holdings.columns])
    gold, bond, money = assets["defensive"]
    zero = pd.Series(0.0, index=daily.index)
    return pd.DataFrame({
        "权益": daily["equity_weight"],
        "黄金": marks.get(gold, zero).div(daily["nav"]),
        "国债": marks.get(bond, zero).div(daily["nav"]),
        "货币基金及现金": marks.get(money, zero).add(daily["cash"]).div(daily["nav"]),
    })


def _annual_returns(result, mode: str) -> pd.DataFrame:
    segment = result.segments["full_sample"]
    levels = pd.DataFrame({
        series: segment[series]["norm_nav"] for series in dict.fromkeys((mode, "benchmark"))
    })
    year_end = levels.groupby(levels.index.year).last()
    starts = year_end.shift()
    starts.iloc[0] = levels.iloc[0]
    return year_end.div(starts).sub(1)


def _oos_start(result, supplied=None):
    if supplied is not None:
        return pd.Timestamp(supplied)
    if "out_of_sample" in result.segments:
        return result.segments["out_of_sample"]["benchmark"].index[0]
    return None


def _plotly_layout(figure, height):
    figure.update_layout(
        template="plotly_white",
        height=height,
        font={"family": ", ".join((*CHINESE_FONTS, "sans-serif")), "color": TEXT},
        hovermode="x unified",
        legend={"orientation": "h", "x": 0, "y": 1.13, "xanchor": "left", "yanchor": "bottom"},
        margin={"l": 65, "r": 25, "t": 76, "b": 35},
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    figure.update_xaxes(showgrid=False, hoverformat="%Y-%m-%d")
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, separatethousands=False)
    return figure


def plotly_nav(result, *, mode="full", segment="full_sample", oos_start=None) -> go.Figure:
    """Build selected-period equity curves, execution markers, and underwater panel."""
    curves = result.segments[segment]
    nav = curves[mode]["norm_nav"]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.11)
    for series in MODES:
        if series not in curves:
            continue
        values = curves[series]["norm_nav"]
        figure.add_trace(go.Scatter(
            x=values.index, y=values, mode="lines", name=MODE_LABELS[series], legendgroup=series,
            line={"color": MODE_COLORS[series], "width": 2.7 if series == mode else 1.55,
                  "dash": "dash" if series == "benchmark" else "solid"},
            hovertemplate="%{y:.3f}",
        ), row=1, col=1)

    events = _event_points(result.runs[mode], nav)
    for side, (label, color, _, symbol) in EVENT_STYLES.items():
        subset = events.loc[events["side"].eq(side)]
        if subset.empty:
            continue
        figure.add_trace(go.Scatter(
            x=subset["exec_date"], y=nav.reindex(subset["exec_date"]), mode="markers",
            name=label, marker={"symbol": symbol, "size": 9, "color": color,
                                "line": {"color": "white", "width": 0.7}},
            customdata=subset["equity_weight_change"],
            hovertemplate="净值 %{y:.3f}<br>权益变化 %{customdata:+.1%}",
        ), row=1, col=1)

    for series in dict.fromkeys((mode, "benchmark")):
        values = _drawdown(curves[series]["norm_nav"])
        figure.add_trace(go.Scatter(
            x=values.index, y=values, mode="lines", name=MODE_LABELS[series], legendgroup=series,
            showlegend=False, line={"color": MODE_COLORS[series], "width": 2 if series == mode else 1.4,
                                    "dash": "dash" if series == "benchmark" else "solid"},
            fill="tozeroy" if series == mode else None, fillcolor="rgba(22,75,131,0.10)",
            hovertemplate="%{y:.1%}",
        ), row=2, col=1)

    boundary = _oos_start(result, oos_start)
    if boundary is not None and nav.index[0] < boundary <= nav.index[-1]:
        figure.add_vline(x=boundary, line={"color": "#8091A4", "width": 1.25, "dash": "dash"})
        figure.add_annotation(
            x=boundary, y=1.0, xref="x", yref="y domain", text="样本外起点",
            showarrow=False, xanchor="left", yshift=10, xshift=5, font={"color": MUTED, "size": 11},
        )
    figure.update_yaxes(title_text="归一化净值", row=1, col=1)
    figure.update_yaxes(title_text="动态回撤", tickformat=".0%", row=2, col=1)
    figure.update_xaxes(range=[nav.index[0], nav.index[-1]])
    return _plotly_layout(figure, 610)


def plotly_allocation(run, market_data, assets, *, start=None, end=None) -> go.Figure:
    """Build a stacked area chart from end-of-day position values."""
    allocation = _allocation(run, market_data, assets, start, end)
    figure = go.Figure()
    for label, color in ASSET_COLORS.items():
        figure.add_trace(go.Scatter(
            x=allocation.index, y=allocation[label], name=label, mode="lines",
            stackgroup="portfolio", fillcolor=color, line={"color": color, "width": 0.5},
            hovertemplate="%{y:.1%}",
        ))
    figure.update_yaxes(title_text="实际仓位", tickformat=".0%", range=[0, 1])
    figure.update_xaxes(range=[allocation.index[0], allocation.index[-1]])
    return _plotly_layout(figure, 420)


def plotly_annual_returns(result, *, mode="full") -> go.Figure:
    """Build grouped calendar-year returns against the index."""
    returns = _annual_returns(result, mode)
    years = returns.index.astype(str)
    figure = go.Figure()
    for series in returns:
        figure.add_trace(go.Bar(
            x=years, y=returns[series], name=MODE_LABELS[series], marker_color=MODE_COLORS[series],
            hovertemplate="%{y:+.2%}",
        ))
    figure.update_layout(barmode="group", bargap=0.29, bargroupgap=0.11)
    figure.update_xaxes(type="category")
    figure.update_yaxes(title_text="年度收益率", tickformat=".0%")
    return _plotly_layout(figure, 420)


def _font_families():
    windows_fonts = Path("C:/Windows/Fonts")
    for filename in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf"):
        path = windows_fonts / filename
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    available = {font.name for font in font_manager.fontManager.ttflist}
    return [name for name in CHINESE_FONTS if name in available] + ["DejaVu Sans"]


def _canvas(size, title, subtitle):
    figure = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.076, 0.955, title, fontsize=22, fontweight="bold", va="top")
    figure.text(0.077, 0.889, subtitle, fontsize=11, color=MUTED, va="top")
    return figure


def _axes_style(axis, *, dates=False, percent=False, interval=2):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, pad=7, colors=MUTED, labelsize=10)
    axis.yaxis.label.set_color(MUTED)
    if dates:
        axis.xaxis.set_major_locator(mdates.YearLocator(interval))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if percent:
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _series_line(axis, nav, mode, *, label=True):
    return axis.plot(
        nav.index, nav, color=MODE_COLORS[mode],
        linestyle="--" if mode == "benchmark" else "-",
        linewidth=2 if mode == "full" else 1.35,
        label=MODE_LABELS[mode] if label else None,
        zorder=3 if mode == "full" else 2,
    )[0]


def _figure_legend(figure, handles, *, y=0.84):
    figure.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.073, y), ncols=len(handles),
        frameon=False, handlelength=2.0, columnspacing=1.5, borderaxespad=0,
    )


def _nav_figure(result, boundary):
    curves = result.segments["full_sample"]
    full = curves["full"]["norm_nav"]
    figure = _canvas(
        (12.4, 7.8), "净值与动态回撤",
        f"全样本 {full.index[0].year}–{full.index[-1].year} · 首日净值为 1.0 · "
        "标记为权益仓位变动至少 25 个百分点的成交日",
    )
    nav, underwater = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.8, 1]})
    figure.subplots_adjust(left=0.086, right=0.971, top=0.775, bottom=0.088, hspace=0.30)
    handles = [_series_line(nav, curves[mode]["norm_nav"], mode) for mode in MODES]
    nav.axhline(1.0, linewidth=0.8, color=GRID)
    events = _event_points(result.runs["full"], full)
    for side, (label, color, marker, _) in EVENT_STYLES.items():
        subset = events.loc[events["side"].eq(side)]
        if not subset.empty:
            dates = subset["exec_date"]
            handles.append(nav.scatter(
                dates, full.reindex(dates), s=31, c=color, marker=marker,
                edgecolors="white", linewidths=0.45, zorder=5, label=label,
            ))
    _figure_legend(figure, handles)

    for mode in ("full", "benchmark"):
        _series_line(underwater, _drawdown(curves[mode]["norm_nav"]), mode, label=False)
    underwater.fill_between(full.index, _drawdown(full), alpha=0.10, color=MODE_COLORS["full"])
    underwater.set_ylim(top=0.015)
    for axis in (nav, underwater):
        axis.set_xlim(full.index[0], full.index[-1])
        axis.axvline(boundary, color="#8192A3", linewidth=1.15, linestyle=(0, (4, 3)), zorder=1)
    nav.text(boundary, 0.96, "  样本外起点", transform=nav.get_xaxis_transform(), va="top", color=MUTED)
    nav.set_ylabel("归一化净值")
    underwater.set_ylabel("动态回撤")
    _axes_style(nav, dates=True)
    _axes_style(underwater, dates=True, percent=True)
    return figure


def _segment_figure(result):
    figure = _canvas(
        (12.4, 6.0), "样本内与样本外表现",
        "每段从 1.0 独立起算 · 区间指标沿用连续回测账本",
    )
    axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.087, right=0.97, top=0.74, bottom=0.13, wspace=0.24)
    for axis, segment in zip(axes, ("in_sample", "out_of_sample"), strict=True):
        curves = result.segments[segment]
        dates = curves["full"].index
        axis.set_title(
            f"{SEGMENT_LABELS[segment]}  {dates[0].year}–{dates[-1].year}",
            loc="left", fontsize=15, fontweight="bold", pad=10,
        )
        handles = [_series_line(axis, curves[mode]["norm_nav"], mode) for mode in MODES]
        axis.set_xlim(dates[0], dates[-1])
        axis.axhline(1.0, linewidth=0.8, color=GRID)
        axis.margins(y=0.15)
        bottom, top = axis.get_ylim()
        axis.set_ylim(bottom, top + 0.18 * (top - bottom))
        full = result.metrics.loc[(segment, "full"), :]
        benchmark = result.metrics.loc[(segment, "benchmark"), :]
        text = (
            "完整策略 / 沪深 300\n"
            f"年化收益    {full['cagr']:+.2%} / {benchmark['cagr']:+.2%}\n"
            f"最大回撤    {full['max_drawdown']:.2%} / {benchmark['max_drawdown']:.2%}\n"
            f"夏普比率    {full['sharpe']:.2f} / {benchmark['sharpe']:.2f}"
        )
        axis.text(
            0.028, 0.971, text, transform=axis.transAxes, va="top", fontsize=9.3,
            linespacing=1.45, zorder=6,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "white",
                  "edgecolor": GRID, "linewidth": 0.75, "alpha": 0.95},
        )
        _axes_style(axis, dates=True, interval=1)
    axes[0].set_ylabel("归一化净值")
    _figure_legend(figure, handles)
    return figure


def _allocation_figure(result, market_data, assets, boundary):
    allocation = _allocation(result.runs["full"], market_data, assets)
    figure = _canvas(
        (12.4, 5.8), "动态资产配置",
        f"完整策略 {allocation.index[0].year}–{allocation.index[-1].year} · "
        "按每日收盘市值计算 · 货币基金及账户现金合计",
    )
    axis = figure.subplots()
    figure.subplots_adjust(left=0.086, right=0.971, top=0.735, bottom=0.132)
    handles = axis.stackplot(
        allocation.index, allocation.T.to_numpy(), labels=list(ASSET_COLORS),
        colors=list(ASSET_COLORS.values()), linewidth=0.18, edgecolor="white",
    )
    axis.set_xlim(allocation.index[0], allocation.index[-1])
    axis.set_ylim(0, 1)
    axis.set_ylabel("实际仓位")
    axis.axvline(boundary, color="white", linewidth=1.35, linestyle=(0, (4, 3)), zorder=5)
    _axes_style(axis, dates=True, percent=True)
    _figure_legend(figure, handles)
    return figure


def _annual_figure(result):
    returns = _annual_returns(result, "full")
    figure = _canvas(
        (12.4, 5.9), "逐年收益率",
        "完整策略与沪深 300 · 首年自首个样本交易日收盘起算，此后以上年末为基准",
    )
    axis = figure.subplots()
    figure.subplots_adjust(left=0.086, right=0.971, top=0.74, bottom=0.135)
    positions = np.arange(len(returns))
    width = 0.34
    handles = []
    for offset, mode in zip((-0.5, 0.5), ("full", "benchmark"), strict=True):
        values = returns[mode]
        bars = axis.bar(
            positions + offset * width, values, width=width, color=MODE_COLORS[mode],
            label=MODE_LABELS[mode], zorder=3,
        )
        handles.append(bars)
        axis.bar_label(
            bars, labels=[f"{value:+.1%}" for value in values], color=MODE_COLORS[mode],
            padding=3, fontsize=7.6,
        )
    axis.set_xticks(positions, returns.index.astype(str))
    axis.set_xlim(-0.65, len(returns) - 0.35)
    axis.set_ylabel("年度收益率")
    axis.axhline(0, linewidth=0.85, color="#97A7B6", zorder=2)
    axis.margins(y=0.19)
    _axes_style(axis, percent=True)
    _figure_legend(figure, handles)
    return figure


def export_figures(result, market_data, config, output_dir) -> list[Path]:
    """Render the four report figures as standalone, 300 DPI PNG files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    boundary = _oos_start(result)
    style = {
        "font.family": "sans-serif", "font.sans-serif": _font_families(),
        "font.size": 10.5, "axes.unicode_minus": False, "text.color": TEXT,
    }
    files = []
    with mpl.rc_context(style):
        figures = {
            "01_nav_and_drawdown.png": _nav_figure(result, boundary),
            "02_is_oos_comparison.png": _segment_figure(result),
            "03_asset_allocation.png": _allocation_figure(result, market_data, config["assets"], boundary),
            "04_annual_returns.png": _annual_figure(result),
        }
        for filename, figure in figures.items():
            path = output_dir / filename
            figure.savefig(path, dpi=300, facecolor="white")
            figure.clear()
            files.append(path)
    return files
