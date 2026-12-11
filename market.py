"""Normalize daily bars and calculate the indicators shared by all reports."""

from datetime import date, datetime, timedelta, timezone
from math import isfinite
from typing import NamedTuple

import pandas as pd


SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")
DEFAULT_INTERVALS = (91, 182, 365, 547)
EXCHANGES = {
    "SHFE": "上期所",
    "DCE": "大商所",
    "CZCE": "郑商所",
    "CFFEX": "中金所",
    "INE": "上期能源",
    "GFEX": "广期所",
}


class Bar(NamedTuple):
    date: str
    open: float
    high: float
    low: float
    close: float
    timestamp: str | None = None


def normalize_intervals(days):
    if not days or any(type(day) is not int or not 1 <= day <= 10000 for day in days):
        raise ValueError("统计周期必须为 1–10000 之间的整数天数")
    return sorted(set(days), reverse=True)


def trading_date(timestamp):
    """TqSdk assigns evening bars to the next weekday's trading session."""
    day = timestamp.date()
    if timestamp.hour >= 18:
        day += timedelta(days=1)
    if day.weekday() >= 5:
        day += timedelta(days=7 - day.weekday())
    return day.isoformat()


def normalize_bars(frame):
    """Discard padded rows from short TqSdk series and keep the latest row per session."""
    fields = ["open", "high", "low", "close"]
    required = ["datetime", *fields]
    if frame is None or frame.empty or not set(required).issubset(frame.columns):
        return []

    frame = frame.loc[frame["datetime"].gt(0), required].dropna()
    frame = frame.sort_values("datetime", kind="stable")
    timestamps = pd.to_datetime(
        frame["datetime"], unit="ns", utc=True, errors="coerce"
    ).dt.tz_convert(SHANGHAI)
    bars = {}
    for timestamp, values in zip(timestamps, frame[fields].itertuples(index=False, name=None)):
        if pd.isna(timestamp) or not all(map(isfinite, values)):
            continue
        opening, high, low, close = map(float, values)
        if low <= min(opening, close) <= max(opening, close) <= high:
            day = trading_date(timestamp)
            bars[day] = Bar(day, opening, high, low, close, timestamp.isoformat())
    return list(bars.values())


def percent_difference(current, reference):
    if reference == 0:
        return None
    value = (current - reference) / abs(reference) * 100
    return value if isfinite(value) else None


def summarize_instrument(exchange, symbol, name, bars, intervals):
    latest = bars[-1]
    latest_date = date.fromisoformat(latest.date)
    windows = {}
    closest = None
    cut = latest.date

    for days in intervals:
        start = (latest_date - timedelta(days=days - 1)).isoformat()
        cut = min(cut, start)
        sample = [bar for bar in bars if bar.date >= start]
        high = max(bar.high for bar in sample)
        low = min(bar.low for bar in sample)
        windows[days] = {
            "high": high,
            "low": low,
            "position": (latest.close - low) / (high - low) * 100 if high > low else None,
            "count": len(sample),
        }
        for side, current, extreme in (("high", latest.high, high), ("low", latest.low, low)):
            # Measure each gap against the corresponding daily high or low.
            difference = percent_difference(extreme, current)
            if difference is None:
                continue
            distance = abs(difference)
            if distance <= 5 and (closest is None or distance < closest[2]):
                closest = (side, days, distance)

    signal, signal_days, distance = closest or ("neutral", None, None)
    return {
        "id": f"{exchange}.{symbol}",
        "exchange": exchange,
        "symbol": symbol,
        "name": name,
        "date": latest.date,
        "bar_time": latest.timestamp,
        "open": latest.open,
        "high": latest.high,
        "low": latest.low,
        "close": latest.close,
        "change": percent_difference(latest.close, bars[-2].close) if len(bars) > 1 else None,
        "signal": signal,
        "signal_days": signal_days,
        "distance": distance,
        "windows": windows,
        "history": [bar[:5] for bar in bars if bar.date >= cut],
    }


def market_snapshot(instruments, intervals, expected, demo=False):
    if not instruments:
        raise RuntimeError("没有可用的日线数据，未生成报表")
    latest_date = max(row["date"] for row in instruments)
    bar_times = (
        row["bar_time"] for row in instruments if row["date"] == latest_date and row["bar_time"]
    )
    return {
        "generated_at": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        "date": latest_date,
        "data_time": max(bar_times, default=None),
        "demo": demo,
        "intervals": sorted(intervals),
        "exchanges": EXCHANGES,
        "expected": expected,
        "rows": instruments,
    }


def summary_dataframe(snapshot):
    """Keep the original mail report's columns and direction labels."""
    rows = []
    days = sorted(snapshot["intervals"], reverse=True)
    for item in snapshot["rows"]:
        row = {
            "合约": item["symbol"],
            "方向": {"high": "多", "low": "空", "neutral": "—"}[item["signal"]],
            "天数": item["signal_days"] or 0,
            "距离%": item["distance"] or 0,
            "今日最高": item["high"],
        }
        row.update({f"{day}天内最高": item["windows"][day]["high"] for day in days})
        row["今日最低"] = item["low"]
        row.update({f"{day}天内最低": item["windows"][day]["low"] for day in days})
        rows.append(row)
    return pd.DataFrame(rows).round(3)
