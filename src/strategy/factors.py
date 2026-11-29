"""Trailing indicators and daily cross-sectional scores for the risk ETFs."""

import numpy as np
import pandas as pd


def adjusted_closes(market_data: pd.DataFrame) -> pd.DataFrame:
    """Select the adjusted close for each ticker from the market data panel."""
    return market_data.xs("Adj Close", level="Field", axis="columns")


def annualized_volatility(
    returns: pd.DataFrame | pd.Series, window: int, periods_per_year: int
) -> pd.DataFrame | pd.Series:
    """Annualize the trailing sample standard deviation of daily returns."""
    return returns.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def _signed_r_squared(log_prices: np.ndarray, time: np.ndarray, time_ss: float) -> float:
    if log_prices.max() == log_prices.min():
        return 0.0
    centered_prices = log_prices - log_prices.mean()
    covariance = np.dot(time, centered_prices)
    price_ss = np.dot(centered_prices, centered_prices)
    r_squared = covariance**2 / (time_ss * price_ss)
    return float(np.sign(covariance) * min(r_squared, 1.0))


def _trend_quality(closes: pd.DataFrame, window: int) -> pd.DataFrame:
    # Centered time projections give the OLS slope sign and R² with an intercept.
    time = np.arange(window, dtype=float) - (window - 1) / 2
    return np.log(closes).rolling(window).apply(
        _signed_r_squared, raw=True, args=(time, np.dot(time, time))
    )


def _low_downside_vol(
    returns: pd.DataFrame, window: int, periods_per_year: int
) -> pd.DataFrame:
    # The denominator counts negative returns only. A complete window without
    # a negative return has zero downside volatility.
    squared_losses = returns.clip(upper=0).pow(2).rolling(window).sum()
    negative_days = returns.lt(0).where(returns.notna()).rolling(window).sum()
    mean_squared_loss = squared_losses.div(negative_days.replace(0, 1))
    return -np.sqrt(mean_squared_loss * periods_per_year)


def _robust_zscore(values: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    lower, upper = quantiles
    clipped = values.clip(
        lower=values.quantile(lower, axis="columns"),
        upper=values.quantile(upper, axis="columns"),
        axis="index",
    )
    flat = clipped.min(axis="columns").eq(clipped.max(axis="columns"))
    centered = clipped.sub(clipped.mean(axis="columns"), axis="index")
    spread = clipped.std(axis="columns", ddof=0)
    zscores = centered.div(spread.mask(flat, 1.0), axis="index")
    return zscores.mask(flat, 0.0, axis="index").where(values.notna())


def calculate_factors(market_data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Return the raw factors and composite for each risk ETF through each close."""
    tickers = config["assets"]["sectors"]
    settings = config["strategy"]["factors"]
    periods_per_year = config["strategy"]["annualization_days"]
    closes = adjusted_closes(market_data).loc[:, tickers]
    returns = closes.pct_change(fill_method=None)
    volatility = annualized_volatility(
        returns, settings["volatility_window"], periods_per_year
    ).clip(lower=settings["volatility_floor"])

    skip = settings["momentum_skip"]
    skipped_closes = closes.shift(skip)
    momentum = sum(
        weight * skipped_closes.div(closes.shift(skip + lookback)).sub(1).div(volatility)
        for lookback, weight in zip(
            settings["momentum_lookbacks"], settings["momentum_weights"], strict=True
        )
    )
    raw_factors = {
        "risk_adj_mom": momentum,
        "trend_quality": _trend_quality(closes, settings["trend_window"]),
        "low_downside_vol": _low_downside_vol(
            returns, settings["downside_window"], periods_per_year
        ),
    }
    composite = sum(
        _robust_zscore(values, settings["winsor_quantiles"]) * settings["weights"][name]
        for name, values in raw_factors.items()
    )
    scores = {**raw_factors, "composite_score": composite}
    columns = pd.MultiIndex.from_product([tickers, scores], names=["Ticker", "Factor"])
    return (
        pd.concat(scores, axis="columns", names=["Factor", "Ticker"], sort=False)
        .swaplevel(axis="columns")
        .reindex(columns=columns)
    )
