import argparse
import socket
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import akshare as ak
import baostock as bs
import pandas as pd
import yaml
from requests.exceptions import RequestException

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "market_data.parquet"
CACHE_VERSION = 2
PRICE_FIELDS = ["Adj Close", "Open", "High", "Low"]
FIELDS = (*PRICE_FIELDS, "Volume")
BAOSTOCK = "BaoStock"
AKSHARE = "AKShare"
BAR_COLUMNS = {
    "date": "Date", "open": "Open", "high": "High", "low": "Low",
    "close": "Adj Close", "volume": "Volume",
}
ETF_COLUMNS = {
    "日期": "Date", "开盘": "Open", "最高": "High", "最低": "Low",
    "收盘": "Adj Close", "成交量": "Volume",
}


@contextmanager
def _atomic_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


@contextmanager
def _baostock_session():
    # BaoStock inherits the timeout when it creates its TCP socket during login.
    previous_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(20)
    try:
        login = bs.login()
    finally:
        socket.setdefaulttimeout(previous_timeout)
    if login.error_code != "0":
        print(f"{BAOSTOCK} login failed [{login.error_code}]: {login.error_msg}", flush=True)
        yield False
        return
    try:
        yield True
    finally:
        logout = bs.logout()
        if logout.error_code != "0":
            print(f"{BAOSTOCK} logout failed [{logout.error_code}]: {logout.error_msg}", flush=True)


def _normalize(raw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if raw.columns.has_duplicates or not set(FIELDS).issubset(raw.columns):
        raise ValueError(f"invalid OHLCV columns: {raw.columns.tolist()}")
    raw = raw.loc[:, list(FIELDS)].copy()
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.index)).tz_localize(None).normalize().rename("Date")
    if raw.index.hasnans or raw.index.has_duplicates:
        raise ValueError("missing or duplicate dates")
    raw = raw.sort_index().loc[start:end].apply(pd.to_numeric, errors="coerce")
    raw = raw.replace([float("inf"), -float("inf")], float("nan"))
    if raw.dropna(how="all").empty:
        raise ValueError("no daily OHLCV data in the requested date range")
    return raw


def _download_baostock(ticker: str, start: pd.Timestamp, end: pd.Timestamp, benchmark: bool) -> pd.DataFrame:
    adjustment = {} if benchmark else {"adjustflag": "2"}
    # Short requests avoid BaoStock's timeouts on large responses.
    rows = []
    fields = list(BAR_COLUMNS)
    for year in range(start.year, end.year + 1):
        first = max(start, pd.Timestamp(year, 1, 1)).date().isoformat()
        last = min(end, pd.Timestamp(year, 12, 31)).date().isoformat()
        result = bs.query_history_k_data_plus(
            ticker, ",".join(fields), start_date=first, end_date=last, frequency="d", **adjustment,
        )
        while result.error_code == "0" and result.next():
            rows.append(result.get_row_data())
        if result.error_code != "0":
            raise ValueError(f"{first} to {last}: [{result.error_code}] {result.error_msg}")
    if not rows:
        raise ValueError("empty daily OHLCV response")
    raw = pd.DataFrame(rows, columns=fields)
    return _normalize(raw.rename(columns=BAR_COLUMNS).set_index("Date"), start, end)


def _download_akshare(ticker: str, start: pd.Timestamp, end: pd.Timestamp, benchmark: bool) -> pd.DataFrame:
    if benchmark:
        raw = ak.index_zh_daily_sina(symbol=ticker.replace(".", "")).rename(columns=BAR_COLUMNS)
    else:
        raw = ak.fund_etf_hist_em(
            symbol=ticker.split(".")[1],
            period="daily",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            adjust="qfq",
        ).rename(columns=ETF_COLUMNS)
    if raw.empty:
        raise ValueError("empty daily OHLCV response")
    bars = _normalize(raw.set_index("Date"), start, end)
    if not benchmark:
        # Eastmoney ETF volume is in lots. BaoStock uses fund units.
        bars["Volume"] *= 100
    return bars


def _date_strings(index: pd.DatetimeIndex) -> list[str]:
    return index.strftime("%Y-%m-%d").tolist()


def _assess_asset(raw, sessions, source, gap_limit, missing_limit, benchmark):
    observed = raw.index[raw.notna().any(axis="columns")]
    aligned = raw.reindex(sessions)
    missing = aligned.isna().any(axis="columns")
    missing_dates = _date_strings(aligned.index[missing])
    missing_ratio = len(missing_dates) / len(sessions)
    bad_prices = int(aligned[PRICE_FIELDS].le(0).sum().sum())
    negative_volume = int(aligned["Volume"].lt(0).sum())
    raw_zero_volume = int(aligned["Volume"].eq(0).sum())
    issues = []
    unexpected = observed.difference(sessions)
    if len(unexpected):
        issues.append(f"dates absent from benchmark: {_date_strings(unexpected)}")
    if bad_prices or negative_volume:
        issues.append(f"{bad_prices} nonpositive prices, {negative_volume} negative volumes")
    if missing_dates:
        if benchmark or missing_ratio >= missing_limit:
            issues.append(f"{len(missing_dates)} incomplete sessions ({missing_ratio:.2%})")
        else:
            aligned[PRICE_FIELDS] = aligned[PRICE_FIELDS].ffill()
            aligned["Volume"] = aligned["Volume"].mask(missing, 0)
            if aligned.isna().any().any():
                issues.append("leading missing prices cannot be forward filled")

    prior_close = aligned["Adj Close"].ffill().shift()
    gaps = aligned["Open"].div(prior_close).sub(1)
    extreme_gaps = gaps[gaps.abs().gt(gap_limit)]
    gap_returns = dict(zip(_date_strings(extreme_gaps.index), extreme_gaps.tolist()))
    if gap_returns:
        details = ", ".join(f"{day} ({change:+.2%})" for day, change in gap_returns.items())
        issues.append(f"extreme opening gaps: {details}")

    row = {
        "source": source,
        "first": observed[0].date().isoformat() if len(observed) else "-",
        "last": observed[-1].date().isoformat() if len(observed) else "-",
        "missing_days": len(missing_dates),
        "missing_pct": f"{missing_ratio:.2%}",
        "raw_zero_volume": raw_zero_volume,
        "zero_volume": int(aligned["Volume"].eq(0).sum()),
        "large_gaps": len(gap_returns),
        "nonpositive_prices": bad_prices,
        "missing_dates": missing_dates,
        "gap_returns": gap_returns,
    }
    return aligned, row, issues


def _read_raw(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    raw = pd.read_csv(path, index_col="Date")
    if not raw["CacheVersion"].eq(CACHE_VERSION).all():
        raise ValueError("raw cache predates the current adjustment checks")
    source = raw["Source"].unique()
    if len(source) != 1 or source[0] not in (BAOSTOCK, AKSHARE):
        raise ValueError("missing or invalid cached source")
    if pd.Timestamp(raw["RequestedStart"].iat[0]) > start or pd.Timestamp(raw["RequestedEnd"].iat[0]) < end:
        raise ValueError("raw cache does not cover the requested date window")
    return _normalize(raw, start, end), str(source[0])


def _print_report(sessions, quality, gap_limit, cache_label):
    print(
        f"{cache_label}: {len(sessions)} CSI 300 sessions, {sessions[0].date()} to {sessions[-1].date()}, "
        f"absolute gap threshold {gap_limit:.0%}",
        flush=True,
    )
    table = []
    for ticker, row in quality.items():
        missing_dates = row["missing_dates"]
        gap_returns = row["gap_returns"]
        if missing_dates:
            print(f"{ticker}: raw missing dates: {', '.join(missing_dates)}", flush=True)
        if gap_returns:
            details = ", ".join(f"{day} ({change:+.2%})" for day, change in gap_returns.items())
            print(f"{ticker}: extreme opening gaps: {details}", flush=True)
        scalar_columns = {key: value for key, value in row.items() if key not in {"missing_dates", "gap_returns"}}
        table.append({"ticker": ticker, **scalar_columns})
    print(pd.DataFrame(table).to_string(index=False), flush=True)


def _build_panel(tickers, start, end, gap_limit, missing_limit, force_refresh):
    sessions = None
    baostock_ready = None
    frames, quality, failures = {}, {}, []
    with ExitStack() as stack:
        for ticker in tickers:
            benchmark = ticker == tickers[0]
            path = RAW_DIR / f"{ticker}.csv"
            result = None
            if path.is_file() and not force_refresh:
                try:
                    raw, source = _read_raw(path, start, end)
                    dates = raw.index if benchmark else sessions
                    filled, row, issues = _assess_asset(raw, dates, source, gap_limit, missing_limit, benchmark)
                    if issues:
                        raise ValueError(", ".join(issues))
                except (KeyError, ValueError, OSError) as error:
                    print(f"{ticker}: raw cache unavailable: {error}", flush=True)
                else:
                    result = filled, row, issues
                    print(f"{ticker}: {source} (raw cache)", flush=True)

            if result is None:
                akshare = (AKSHARE, _download_akshare)
                baostock = (BAOSTOCK, _download_baostock)
                providers = (baostock, akshare) if benchmark else (akshare, baostock)
                source_errors = []
                for source, download in providers:
                    if source == BAOSTOCK:
                        if baostock_ready is None:
                            try:
                                baostock_ready = stack.enter_context(_baostock_session())
                            except (OSError, RuntimeError) as error:
                                print(f"{BAOSTOCK} login failed: {error}", flush=True)
                                baostock_ready = False
                        if not baostock_ready:
                            continue
                    try:
                        raw = download(ticker, start, end, benchmark)
                    except (RequestException, OSError, KeyError, ValueError, IndexError) as error:
                        message = f"{source}: {type(error).__name__}: {error}"
                        source_errors.append(message)
                        print(f"{ticker}: {message}", flush=True)
                        continue
                    dates = raw.index if benchmark else sessions
                    filled, row, issues = _assess_asset(raw, dates, source, gap_limit, missing_limit, benchmark)
                    if issues:
                        source_errors.append(f"{source}: {', '.join(issues)}")
                        print(f"{ticker}: {source} quality check: {', '.join(issues)}", flush=True)
                        if result is None or row["nonpositive_prices"]:
                            result = filled, row, issues
                        continue
                    result = filled, row, issues
                    with _atomic_output(path) as temporary_path:
                        raw.assign(
                            Source=source,
                            RequestedStart=start.date().isoformat(),
                            RequestedEnd=end.date().isoformat(),
                            CacheVersion=CACHE_VERSION,
                        ).to_csv(temporary_path)
                    print(f"{ticker}: {source} (saved raw cache)", flush=True)
                    break
                if result is None and not benchmark:
                    empty = pd.DataFrame(index=sessions[:0], columns=FIELDS, dtype=float)
                    filled, row, issues = _assess_asset(empty, sessions, "-", gap_limit, missing_limit, False)
                    result = filled, row, source_errors + issues
                elif result is not None and result[2]:
                    result = result[0], result[1], source_errors

            if result is None:
                raise ValueError(f"{ticker}: no benchmark data from BaoStock or AKShare")
            filled, row, issues = result
            quality[ticker] = row
            if benchmark:
                sessions = filled.index
                if issues:
                    _print_report(sessions, quality, gap_limit, "Benchmark")
                    raise ValueError(f"{ticker}: {', '.join(issues)}")
            if issues:
                failures.append(f"{ticker}: {', '.join(issues)}")
            frames[ticker] = filled

    _print_report(sessions, quality, gap_limit, "Downloaded or resumed raw data")
    if failures:
        raise ValueError("Market data quality check failed:\n" + "\n".join(failures))
    panel = pd.concat(frames, axis="columns", names=["Ticker", "Field"], sort=False)
    panel.attrs["sources"] = {ticker: row["source"] for ticker, row in quality.items()}
    panel.attrs["quality"] = quality
    return panel


def _read_panel(tickers, start, end, gap_limit, settings):
    panel = pd.read_parquet(CACHE_PATH, engine="pyarrow")
    columns = pd.MultiIndex.from_product([tickers, FIELDS], names=["Ticker", "Field"])
    if panel.attrs.get("settings") != settings or not panel.columns.equals(columns):
        return None
    prices = panel.drop(columns="Volume", level="Field")
    volumes = panel.xs("Volume", axis="columns", level="Field")
    if (
        panel.empty or not isinstance(panel.index, pd.DatetimeIndex)
        or panel.index.hasnans or not panel.index.is_unique or not panel.index.is_monotonic_increasing
        or panel.index[0] < start or panel.index[-1] > end
        or panel.isin([float("inf"), -float("inf")]).any().any() or panel.isna().any().any()
        or prices.le(0).any().any() or volumes.lt(0).any().any()
    ):
        raise ValueError("Parquet cache failed validation. Rebuild with --force-refresh.")
    quality = panel.attrs.get("quality", {})
    if set(quality) != set(tickers) or any(row["large_gaps"] for row in quality.values()):
        return None
    _print_report(panel.index, quality, gap_limit, "Parquet cache")
    return panel


def load_market_data(force_refresh: bool = False) -> pd.DataFrame:
    """Load an A-share daily panel indexed by the configured benchmark's sessions."""
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    assets, settings = config["assets"], config["data"]
    tickers = [assets["benchmark"], *assets["sectors"], *assets["defensive"]]
    start, end = pd.Timestamp(settings["start"]), pd.Timestamp(settings["end"])
    gap_limit = settings["max_absolute_overnight_gap"]
    missing_limit = settings["max_missing_day_ratio"]
    cache_settings = [CACHE_VERSION, start.date().isoformat(), end.date().isoformat(), gap_limit, missing_limit]

    if CACHE_PATH.is_file() and not force_refresh:
        panel = _read_panel(tickers, start, end, gap_limit, cache_settings)
        if panel is not None:
            return panel

    panel = _build_panel(tickers, start, end, gap_limit, missing_limit, force_refresh)
    panel.attrs["settings"] = cache_settings
    with _atomic_output(CACHE_PATH) as temporary_path:
        panel.to_parquet(temporary_path, engine="pyarrow")
    print(f"Saved cache: {CACHE_PATH}")
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and validate daily A-share ETF market data.")
    parser.add_argument("--force-refresh", action="store_true", help="Redownload each ticker without using its cache.")
    load_market_data(force_refresh=parser.parse_args().force_refresh)
