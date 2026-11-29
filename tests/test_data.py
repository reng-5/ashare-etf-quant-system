import pandas as pd
import pytest

from src.data.loader import load_market_data


TICKERS = (
    "sh.000300", "sh.510300", "sh.510500", "sz.159915", "sh.510880",
    "sh.510050", "sh.512010", "sz.159928", "sh.510230", "sh.510410",
    "sh.518880", "sh.511010", "sh.511880",
)
FIELDS = ("Adj Close", "Open", "High", "Low", "Volume")


@pytest.fixture(scope="module")
def market_data():
    return load_market_data()


def test_market_data_has_no_missing_values(market_data):
    assert not market_data.empty
    missing = market_data.isna().sum()
    assert not missing.any(), missing[missing > 0].to_string()


def test_market_dates_are_strictly_increasing(market_data):
    assert isinstance(market_data.index, pd.DatetimeIndex)
    assert market_data.index.is_monotonic_increasing
    assert market_data.index.is_unique
    assert market_data.index[0] == pd.Timestamp("2015-01-05")
    assert market_data.index[-1] == pd.Timestamp("2025-12-31")
    assert len(market_data.index) == 2674


def test_market_data_has_all_tickers_and_fields(market_data):
    expected = pd.MultiIndex.from_product((TICKERS, FIELDS), names=("Ticker", "Field"))
    assert isinstance(market_data.columns, pd.MultiIndex)
    assert market_data.columns.names == expected.names
    assert market_data.columns.is_unique
    assert set(market_data.columns) == set(expected)


def test_market_data_has_no_extreme_opening_gaps(market_data):
    opened = market_data.xs("Open", axis="columns", level="Field")
    closed = market_data.xs("Adj Close", axis="columns", level="Field")
    gaps = opened.div(closed.shift()).sub(1).stack(future_stack=True)
    extreme = gaps[gaps.abs().gt(0.25)]
    assert extreme.empty, extreme.map("{:+.2%}".format).to_string()
