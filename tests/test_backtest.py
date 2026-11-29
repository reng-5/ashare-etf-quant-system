from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
import pytest
import yaml

from src.backtest.engine import run_backtest
from src.backtest.metrics import calculate_metrics
from src.data.loader import load_market_data
from src.strategy.signals import generate_target_weights


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


@pytest.fixture(scope="module")
def market_inputs():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    return load_market_data(), config


@pytest.fixture(scope="module")
def full_backtest(market_inputs):
    market_data, config = market_inputs
    targets = generate_target_weights(market_data, config, trading_calendar=market_data.index)
    result = run_backtest(
        market_data,
        targets,
        config,
        start=config["periods"]["in_sample"]["start"],
        end=config["periods"]["out_of_sample"]["end"],
    )
    return result, targets


def test_daily_assets_equal_cash_plus_marked_positions(market_inputs, full_backtest):
    market_data, _ = market_inputs
    result, _ = full_backtest
    positions = result.positions_df
    assert not positions.empty and positions.index.equals(result.daily_df.index)

    close = market_data.xs("Adj Close", axis="columns", level="Field")
    position_values = positions.mul(close.loc[positions.index, positions.columns])
    closing_value = position_values.sum(axis="columns", min_count=len(positions.columns))
    error = (result.daily_df["cash"] + closing_value - result.daily_df["nav"]).abs()
    assert error.lt(1e-6).all(), error[error.ge(1e-6)].to_string()


def test_cash_is_nonnegative(market_inputs, full_backtest):
    _, config = market_inputs
    result, _ = full_backtest
    cash = result.daily_df["cash"]
    assert cash.iloc[0] == pytest.approx(config["backtest"]["initial_capital"])
    assert cash.ge(0).all(), cash[cash.lt(0)].to_string()


def test_signals_execute_on_next_session_at_slipped_open(market_inputs, full_backtest):
    market_data, config = market_inputs
    result, targets = full_backtest
    trades = result.trades_df
    assert not trades.empty
    signal_dates = pd.DatetimeIndex(trades["signal_date"])
    assert signal_dates.isin(targets.index).all()
    next_sessions = market_data.index[market_data.index.searchsorted(signal_dates, side="right")]
    assert pd.DatetimeIndex(trades["exec_date"]).equals(next_sessions)

    execution_keys = list(zip(trades["exec_date"], trades["ticker"]))
    assert all(market_data.at[date, (ticker, "Volume")] > 0 for date, ticker in execution_keys)
    opens = np.array([market_data.at[date, (ticker, "Open")] for date, ticker in execution_keys])
    direction = trades["side"].str.lower().map({"buy": 1, "sell": -1})
    expected_price = opens * (1.0 + direction * config["backtest"]["slippage"])
    np.testing.assert_allclose(trades["exec_price"], expected_price, rtol=0, atol=1e-10)


def test_zero_volume_order_is_skipped(market_inputs):
    market_data, config = market_inputs
    config = {**config, "strategy": {**config["strategy"], "rebalance_frequency": "W"}}
    ticker = "sz.159915"
    signal, execution, following_session = pd.to_datetime(["2021-02-05", "2021-02-08", "2021-02-09"])
    targets = generate_target_weights(
        market_data, config, trading_calendar=market_data.index, mode="equal_weight",
    ).loc[[signal]]
    assert targets.at[signal, ticker] > 0
    assert market_data.at[execution, (ticker, "Volume")] == 0
    assert market_data.at[following_session, (ticker, "Volume")] > 0

    result = run_backtest(market_data, targets, config, start=signal, end=following_session)
    trades = result.trades_df
    assert not trades.empty
    assert trades["exec_date"].eq(execution).all()
    assert not trades["ticker"].eq(ticker).any()


def test_no_trade_band_skips_micro_adjustment_but_allows_full_exit(market_inputs):
    market_data, config = market_inputs
    ticker = "sh.510300"
    signal, entry, adjustment, exit_date = pd.to_datetime(
        ["2015-12-31", "2016-01-04", "2016-01-05", "2016-01-06"]
    )
    targets = pd.DataFrame({ticker: [0.05, 0.07, 0.0]}, index=[signal, entry, adjustment])
    band_config = {**config, "backtest": {**config["backtest"], "min_weight_diff": 0.05}}
    no_band_config = {**config, "backtest": {**config["backtest"], "min_weight_diff": 0.0}}
    result = run_backtest(market_data, targets, band_config, start=signal, end=exit_date)
    no_band = run_backtest(market_data, targets, no_band_config, start=signal, end=exit_date)

    # An exact five-percentage-point entry fills. The subsequent smaller buy is skipped.
    assert result.trades_df["exec_date"].tolist() == [entry, exit_date]
    assert result.trades_df["side"].tolist() == ["BUY", "SELL"]
    assert adjustment in no_band.trades_df["exec_date"].tolist()
    held = result.positions_df.at[entry, ticker]
    assert held > 0 and result.positions_df.at[adjustment, ticker] == held
    adjustment_value = held * market_data.at[adjustment, (ticker, "Open")]
    adjustment_weight = adjustment_value / (result.daily_df.at[entry, "cash"] + adjustment_value)
    assert 0 < targets.at[entry, ticker] - adjustment_weight < 0.05

    # The same threshold cannot prevent a full exit from a position already under five percent.
    exit_value = held * market_data.at[exit_date, (ticker, "Open")]
    exit_weight = exit_value / (result.daily_df.at[adjustment, "cash"] + exit_value)
    assert 0 < exit_weight < 0.05
    assert result.positions_df.at[exit_date, ticker] == 0


def test_metrics_match_hand_calculated_returns_and_drawdown():
    dates = pd.date_range("2024-01-08", periods=5, name="Date")
    daily = pd.DataFrame(
        {
            "nav": [100.0, 110.0, 88.0, 96.8, 121.0],
            "benchmark_norm_nav": [1.00, 1.02, 0.99, 1.01, 1.03],
            "turnover": [0.0, 0.10, 0.20, 0.15, 0.0],
            "trade_cost": [0.0, 0.10, 0.20, 0.15, 0.0],
        },
        index=dates,
    )
    periods_per_year, annual_rf = 8, 0.02
    result = calculate_metrics(
        daily, annualization_days=periods_per_year, rf=annual_rf, initial_capital=100.0,
    )
    returns = (0.10, -0.20, 0.10, 0.25)
    daily_rf = (1.0 + annual_rf) ** (1.0 / periods_per_year) - 1.0
    expected_sharpe = (mean(returns) - daily_rf) / stdev(returns) * periods_per_year ** 0.5

    assert result["cumulative_return"] == pytest.approx(0.21)
    assert result["cagr"] == pytest.approx(0.4641)
    assert result["max_drawdown"] == pytest.approx(-0.20)
    assert pd.Timestamp(result["drawdown_peak"]) == dates[1]
    assert pd.Timestamp(result["drawdown_trough"]) == dates[2]
    assert result["sharpe"] == pytest.approx(expected_sharpe)
