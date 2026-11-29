"""Long-only cash and position accounting with next-session open fills."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


DAILY_COLUMNS = (
    "nav", "norm_nav", "daily_return", "cash", "equity_weight",
    "defensive_weight", "cash_weight", "turnover", "trade_cost", "benchmark_norm_nav",
)
TRADE_COLUMNS = (
    "signal_date", "exec_date", "ticker", "side", "shares", "exec_price",
    "notional", "commission", "slippage_cost",
)
EVENT_COLUMNS = (
    "signal_date", "exec_date", "side", "equity_weight_before",
    "equity_weight_after", "equity_weight_change",
)


@dataclass
class BacktestResult:
    daily_df: pd.DataFrame
    trades_df: pd.DataFrame
    key_events_df: pd.DataFrame
    positions_df: pd.DataFrame


def _trade(signal_date, exec_date, ticker, side, quantity, price, open_price, commission_rate):
    notional = quantity * price
    return {
        "signal_date": signal_date,
        "exec_date": exec_date,
        "ticker": ticker,
        "side": side,
        "shares": quantity,
        "exec_price": price,
        "notional": notional,
        "commission": notional * commission_rate,
        "slippage_cost": quantity * abs(price - open_price),
    }


def _rebalance(shares, cash, opens, volumes, weights, tickers, lot_size, settings, signal_date, exec_date):
    commission = settings["commission_rate"]
    slippage = settings["slippage"]
    opening_nav = cash + shares @ opens
    target_shares = opening_nav * weights / opens
    if lot_size is not None:
        target_shares = np.floor(target_shares / lot_size) * lot_size
    current_weights = shares * opens / opening_nav
    weight_diff = np.abs(weights - current_weights)
    outside_band = (weights == 0) | (weight_diff >= settings.get("min_weight_diff", 0.0))
    # The band applies to opening weights before any fills and never blocks liquidation.
    orders = np.where((volumes > 0) & outside_band, target_shares - shares, 0)
    trades = []

    for index in np.flatnonzero(orders < 0):
        quantity = float(-orders[index]) if lot_size is None else int(-orders[index])
        fill = _trade(
            signal_date, exec_date, tickers[index], "SELL", quantity,
            opens[index] * (1 - slippage), opens[index], commission,
        )
        shares[index] -= quantity
        cash += fill["notional"] - fill["commission"]
        trades.append(fill)

    buy_prices = opens * (1 + slippage)
    buy_unit_cost = buy_prices * (1 + commission)
    requested = orders.clip(min=0)
    total_requested = requested @ buy_unit_cost
    if total_requested > cash:
        # Scale all requested buys together so a cash shortfall does not prefer a ticker.
        requested *= cash / total_requested

    for index in np.flatnonzero(requested > 0):
        affordable = cash / buy_unit_cost[index]
        quantity = float(min(requested[index], affordable))
        if lot_size is not None:
            quantity = int(np.floor(quantity / lot_size)) * lot_size
        if quantity == 0:
            continue
        fill = _trade(
            signal_date, exec_date, tickers[index], "BUY", quantity,
            buy_prices[index], opens[index], commission,
        )
        outlay = fill["notional"] + fill["commission"]
        if outlay > cash and not np.isclose(outlay, cash, rtol=1e-14, atol=0):
            raise ArithmeticError("buy would exceed the available cash")
        shares[index] += quantity
        cash = max(0.0, cash - outlay)
        trades.append(fill)

    return cash, trades


def run_backtest(
    market_data: pd.DataFrame,
    target_weights: pd.DataFrame,
    config: dict,
    *,
    start=None,
    end=None,
) -> BacktestResult:
    """Execute target rows once on the open following their signal session.

    Each run opens with cash. The index-only comparator uses fractional
    simulated index units and the same commission and slippage as ETF fills.
    """
    settings, assets = config["backtest"], config["assets"]
    if settings["execution_price"] != "next_open" or settings["stamp_tax_rate"] != 0:
        raise ValueError("the ETF engine requires next_open execution and zero stamp tax")
    if not 0 <= settings.get("min_weight_diff", 0.0) <= 1:
        raise ValueError("min_weight_diff must be between zero and one")
    cash = float(settings["initial_capital"])
    lot_size = settings["lot_size"]
    fees = (settings["commission_rate"], settings["slippage"])
    if (
        not np.isfinite(cash) or cash <= 0
        or not isinstance(lot_size, int) or lot_size <= 0
        or not all(0 <= fee < 1 for fee in fees)
    ):
        raise ValueError("invalid initial capital, lot size or trading fees")

    sessions = market_data.index
    if (
        not isinstance(sessions, pd.DatetimeIndex) or sessions.hasnans
        or not sessions.is_unique or not sessions.is_monotonic_increasing
    ):
        raise ValueError("market sessions must be unique and in chronological order")
    first = pd.Timestamp(start) if start is not None else None
    last = pd.Timestamp(end) if end is not None else None
    dates = market_data.loc[first:last].index
    if dates.empty:
        raise ValueError("no market sessions in the requested backtest window")

    benchmark = assets["benchmark"]
    tickers = target_weights.columns.tolist()
    if not tickers or not target_weights.columns.is_unique:
        raise ValueError("target weights must identify unique portfolio tickers")
    if tickers == [benchmark]:
        lot_size = None
    elif not set(tickers).issubset([*assets["sectors"], *assets["defensive"]]):
        raise ValueError("target weights include a ticker outside the configured ETF pool")

    if not isinstance(target_weights.index, pd.DatetimeIndex) or not target_weights.index.is_unique:
        raise ValueError("target weights must use unique trading dates")
    weights = target_weights.to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(axis=1) > 1 + 1e-9).any():
        raise ValueError("target weights must be finite, nonnegative and sum to at most one")
    signal_positions = sessions.get_indexer(target_weights.index)
    if (signal_positions < 0).any():
        raise ValueError("target weights contain dates outside the market calendar")
    scheduled = {
        sessions[position + 1]: (signal_date, row)
        for position, signal_date, row in zip(signal_positions, target_weights.index, weights)
        if position + 1 < len(sessions)
    }

    window = market_data.loc[dates]
    opens = window.xs("Open", axis="columns", level="Field").loc[:, tickers].to_numpy(dtype=float)
    close_frame = window.xs("Adj Close", axis="columns", level="Field")
    closes = close_frame.loc[:, tickers].to_numpy(dtype=float)
    volumes = window.xs("Volume", axis="columns", level="Field").loc[:, tickers].to_numpy(dtype=float)
    benchmark_close = close_frame[benchmark]
    if (
        not np.isfinite(opens).all() or (opens <= 0).any()
        or not np.isfinite(closes).all() or (closes <= 0).any()
        or not np.isfinite(benchmark_close).all() or benchmark_close.le(0).any()
        or not np.isfinite(volumes).all() or (volumes < 0).any()
    ):
        raise ValueError("prices must be finite and positive and volume must be finite and nonnegative")

    equity = np.isin(tickers, [*assets["sectors"], benchmark])
    defensive = np.isin(tickers, assets["defensive"])
    shares = np.zeros(len(tickers), dtype=float)
    days, trades, events, positions = [], [], [], []
    for date, open_row, close_row, volume_row in zip(dates, opens, closes, volumes):
        turnover = trade_cost = 0.0
        if date in scheduled:
            signal_date, target = scheduled[date]
            opening_nav = cash + shares @ open_row
            equity_before = (shares[equity] @ open_row[equity]) / opening_nav
            cash, fills = _rebalance(
                shares, cash, open_row, volume_row, target, tickers,
                lot_size, settings, signal_date, date,
            )
            trades.extend(fills)
            turnover = sum(fill["notional"] for fill in fills) / opening_nav
            trade_cost = sum(fill["commission"] + fill["slippage_cost"] for fill in fills)
            # Mark both sides of the allocation change at the same open prices.
            equity_after = (shares[equity] @ open_row[equity]) / (cash + shares @ open_row)
            change = equity_after - equity_before
            if fills and abs(change) >= settings["event_threshold"]:
                events.append((signal_date, date, "BUY" if change > 0 else "SELL", equity_before, equity_after, change))

        market_values = shares * close_row
        nav = cash + market_values.sum()
        days.append(
            (nav, cash, market_values[equity].sum() / nav, market_values[defensive].sum() / nav,
             cash / nav, turnover, trade_cost)
        )
        positions.append(shares.copy())

    daily = pd.DataFrame(days, index=dates, columns=[
        "nav", "cash", "equity_weight", "defensive_weight", "cash_weight", "turnover", "trade_cost",
    ])
    daily["norm_nav"] = daily["nav"] / daily["nav"].iat[0]
    daily["daily_return"] = daily["nav"].pct_change(fill_method=None).fillna(0.0)
    daily["benchmark_norm_nav"] = benchmark_close / benchmark_close.iat[0]
    holdings = pd.DataFrame(positions, index=dates, columns=tickers, dtype=float if lot_size is None else "int64")
    return BacktestResult(
        daily.loc[:, list(DAILY_COLUMNS)],
        pd.DataFrame(trades, columns=TRADE_COLUMNS),
        pd.DataFrame(events, columns=EVENT_COLUMNS),
        holdings,
    )
