import pandas as pd

from .factors import adjusted_closes, annualized_volatility, calculate_factors


def _rebalance_dates(calendar, index, config):
    settings = config["strategy"]
    frequency = settings["rebalance_frequency"]
    if frequency not in ("M", "W", "2W"):
        raise ValueError(f"unsupported rebalance frequency: {frequency}")

    # Use the known session calendar, not the last available bar of a truncated month or week.
    sessions = pd.DatetimeIndex(calendar).sort_values()
    periods = sessions.to_period("M" if frequency == "M" else "W-FRI")
    closes = pd.Series(sessions, index=periods).groupby(level=0).last()
    if frequency == "2W":
        anchor = pd.Timestamp(settings["biweekly_anchor"])
        week_ends = closes.index.to_timestamp(how="end").normalize()
        weeks_since_anchor = (week_ends - anchor).days // 7
        closes = closes.loc[weeks_since_anchor % 2 == 0]

    dates = index.intersection(pd.DatetimeIndex(closes, name=index.name))
    start = pd.Timestamp(config["periods"]["in_sample"]["start"])
    end = pd.Timestamp(config["periods"]["out_of_sample"]["end"])
    return dates[(dates >= start) & (dates <= end)]


def _buffered_selection(scores, held, top_k, keep_rank):
    ranked = scores.dropna().sort_values(ascending=False, kind="stable").index
    selected = [ticker for ticker in ranked[:keep_rank] if ticker in held][:top_k]
    remaining = [ticker for ticker in ranked if ticker not in selected]
    return selected + remaining[:top_k - len(selected)]


def _inverse_volatility(volatility):
    inverse = 1.0 / volatility
    return inverse / inverse.sum()


def generate_target_weights(
    market_data: pd.DataFrame,
    config: dict,
    *,
    trading_calendar: pd.DatetimeIndex,
    factors: pd.DataFrame | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Return targets determined at each rebalance close for subsequent execution.

    The calendar is a date-only schedule covering complete periods. Supply the
    same known calendar when recomputing on a price prefix.
    """
    settings, assets = config["strategy"], config["assets"]
    mode = settings["mode"] if mode is None else mode
    if mode not in ("full", "factors_only", "equal_weight"):
        raise ValueError(f"unsupported strategy mode: {mode}")
    risk, defense = assets["sectors"], assets["defensive"]
    columns = [*risk, *defense]
    dates = _rebalance_dates(trading_calendar, market_data.index, config)

    if mode == "equal_weight":
        weights = pd.DataFrame(0.0, index=dates, columns=columns)
        weights[risk] = 1.0 / len(risk)
        return weights

    if factors is None:
        factors = calculate_factors(market_data, config)
    scores = factors.xs("composite_score", axis="columns", level="Factor").loc[:, risk]
    closes = adjusted_closes(market_data)
    periods_per_year = settings["annualization_days"]
    factor_settings = settings["factors"]
    returns = closes.pct_change(fill_method=None)
    volatility = annualized_volatility(
        returns.loc[:, columns], factor_settings["volatility_window"], periods_per_year
    ).clip(lower=factor_settings["volatility_floor"])
    top_k, keep_rank = settings["top_k"], settings["keep_rank"]
    if not 1 <= top_k <= keep_rank <= len(risk):
        raise ValueError("expected 1 <= top_k <= keep_rank <= risk pool size")

    if mode == "full":
        timing, defensive = settings["timing"], settings["defense"]
        risk_closes = closes.loc[:, risk]
        risk_trend = risk_closes.gt(risk_closes.rolling(timing["risk_ma_window"]).mean())
        risk_trend &= risk_closes.pct_change(timing["risk_return_window"], fill_method=None).gt(0)

        benchmark = assets["benchmark"]
        market = closes[benchmark]
        market_ma = market.rolling(timing["market_ma_window"]).mean()
        market_vol = annualized_volatility(returns[benchmark], timing["market_vol_window"], periods_per_year)
        vol_scale = timing["target_vol"] / market_vol.clip(lower=timing["market_vol_floor"])
        vol_scale = vol_scale.clip(lower=timing["min_vol_scale"], upper=timing["max_vol_scale"])
        regime_cap = market.lt(market_ma).map({True: timing["bear_equity_cap"], False: 1.0})

        gold, bond, cash = defensive["gold"], defensive["bond"], defensive["cash"]
        defense_closes = closes.loc[:, [gold, bond]]
        defense_trend = defense_closes.gt(defense_closes.rolling(defensive["ma_window"]).mean())
    elif settings["factors_only_weighting"] not in ("equal", "inverse_volatility"):
        raise ValueError("factors_only_weighting must be equal or inverse_volatility")

    previous_holdings = set()
    rows, target_dates = [], []
    for date in dates:
        selected = _buffered_selection(scores.loc[date], previous_holdings, top_k, keep_rank)
        if not selected:
            continue
        weights = pd.Series(0.0, index=columns)

        if mode == "factors_only":
            if settings["factors_only_weighting"] == "equal":
                weights.loc[selected] = 1.0 / len(selected)
            else:
                weights.loc[selected] = _inverse_volatility(volatility.loc[date, selected])
        else:
            if pd.isna(vol_scale.loc[date]) or pd.isna(market_ma.loc[date]):
                continue
            eligible = [ticker for ticker in selected if risk_trend.loc[date, ticker]]
            # Trend failures leave vacant slots. Their budget flows into defense.
            risk_weight = min(len(eligible) / top_k, regime_cap.loc[date]) * vol_scale.loc[date]
            if eligible:
                weights.loc[eligible] = risk_weight * _inverse_volatility(volatility.loc[date, eligible])

            defense_weight = 1.0 - risk_weight
            eligible_defense = [ticker for ticker in (gold, bond) if defense_trend.loc[date, ticker]]
            if eligible_defense:
                weights.loc[eligible_defense] = defense_weight * _inverse_volatility(
                    volatility.loc[date, eligible_defense]
                )
                weights.loc[gold] = min(weights.loc[gold], defense_weight * defensive["gold_cap"])
            weights.loc[cash] = max(0.0, defense_weight - weights.loc[[gold, bond]].sum())

        previous_holdings = {ticker for ticker in risk if weights.loc[ticker] > 0}
        rows.append(weights)
        target_dates.append(date)

    return pd.DataFrame(rows, index=pd.DatetimeIndex(target_dates, name=dates.name), columns=columns)
