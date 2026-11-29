from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pandas.testing import assert_index_equal

from src.data.loader import load_market_data
from src.strategy.factors import calculate_factors
from src.strategy.signals import generate_target_weights


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
CUTOFF = pd.Timestamp("2020-06-30")
MODES = ("full", "factors_only", "equal_weight")
FACTOR_NAMES = ("risk_adj_mom", "trend_quality", "low_downside_vol", "composite_score")


@pytest.fixture(scope="module")
def strategy_data():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    market_data = load_market_data()
    truncated = market_data.loc[:CUTOFF]
    return (
        config,
        market_data,
        truncated,
        calculate_factors(market_data, config),
        calculate_factors(truncated, config),
    )


@pytest.mark.parametrize("mode", MODES)
def test_target_weights_are_valid(strategy_data, mode):
    config, market_data, _, factors, _ = strategy_data
    risks = config["assets"]["sectors"]
    defensive = config["assets"]["defensive"]
    weights = generate_target_weights(
        market_data, config, trading_calendar=market_data.index, factors=factors, mode=mode,
    )

    assert not weights.empty
    assert weights.columns.tolist() == [*risks, *defensive]
    assert weights.index.is_unique and weights.index.is_monotonic_increasing
    assert np.isfinite(weights.to_numpy()).all()
    assert weights.ge(0).all().all()
    assert weights.sum(axis=1).sub(1.0).abs().lt(1e-6).all()

    if mode == "full":
        defensive_total = weights[defensive].sum(axis=1)
        assert weights["sh.518880"].le(0.5 * defensive_total + 1e-10).all()
    else:
        assert weights[defensive].eq(0).all().all()
        if mode == "equal_weight":
            assert np.allclose(weights[risks].to_numpy(), 1.0 / len(risks))


def test_factors_do_not_change_when_future_prices_are_removed(strategy_data):
    config, _, _, full_factors, truncated_factors = strategy_data
    expected_columns = pd.MultiIndex.from_product(
        [config["assets"]["sectors"], FACTOR_NAMES], names=["Ticker", "Factor"],
    )
    assert full_factors.columns.names == expected_columns.names
    assert full_factors.columns.is_unique
    assert set(full_factors.columns) == set(expected_columns)
    expected = full_factors.loc[:CUTOFF]
    assert_index_equal(expected.index, truncated_factors.index)
    assert_index_equal(expected.columns, truncated_factors.columns)
    assert np.allclose(
        expected.to_numpy(), truncated_factors.to_numpy(), rtol=0, atol=1e-12, equal_nan=True,
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("frequency", ("M", "W", "2W"))
def test_weights_do_not_change_when_future_prices_are_removed(strategy_data, frequency, mode):
    config, market_data, truncated, full_factors, truncated_factors = strategy_data
    config = deepcopy(config)
    config["strategy"]["rebalance_frequency"] = frequency
    # Exchange session dates define the schedule independently of available prices.
    calendar = market_data.index
    expected = generate_target_weights(
        market_data, config, trading_calendar=calendar, factors=full_factors, mode=mode,
    ).loc[:CUTOFF]
    actual = generate_target_weights(
        truncated, config, trading_calendar=calendar, factors=truncated_factors, mode=mode,
    )

    assert not actual.empty
    assert_index_equal(expected.index, actual.index)
    assert_index_equal(expected.columns, actual.columns)
    assert np.allclose(expected.to_numpy(), actual.to_numpy(), rtol=0, atol=1e-12, equal_nan=True)
    assert (CUTOFF in actual.index) == (frequency == "M")
    if frequency == "W":
        assert pd.Timestamp("2020-06-24") in actual.index
