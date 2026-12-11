"""Deterministic sample data for trying the dashboard without a market data account."""

from datetime import date, timedelta
from math import sin
from random import Random

from market import Bar, market_snapshot, summarize_instrument


PRODUCTS = (
    ("SHFE", "au", "黄金", 774, 0.22, 0.98),
    ("SHFE", "ag", "白银", 8120, 0.15, 0.89),
    ("SHFE", "cu", "沪铜", 79120, 0.13, 0.81),
    ("SHFE", "al", "沪铝", 20650, 0.21, 0.48),
    ("SHFE", "rb", "螺纹钢", 3150, -0.12, 0.19),
    ("SHFE", "zn", "沪锌", 22640, 0.09, 0.57),
    ("DCE", "i", "铁矿石", 796, -0.18, 0.18),
    ("DCE", "m", "豆粕", 3080, -0.10, 0.66),
    ("DCE", "p", "棕榈油", 8540, 0.03, 0.43),
    ("DCE", "jm", "焦煤", 1015, -0.22, 0.08),
    ("DCE", "c", "玉米", 2346, -0.12, 0.18),
    ("CZCE", "SA", "纯碱", 1366, -0.14, 0.02),
    ("CZCE", "CF", "棉花", 13970, 0.09, 0.59),
    ("CZCE", "TA", "PTA", 4856, -0.11, 0.47),
    ("CZCE", "SR", "白糖", 5980, 0.11, 0.85),
    ("CZCE", "MA", "甲醇", 2485, 0.09, 0.44),
    ("CFFEX", "IF", "沪深300", 3872, 0.12, 0.91),
    ("CFFEX", "IM", "中证1000", 5833, 0.17, 0.64),
    ("CFFEX", "T", "十年期国债", 108.5, 0.03, 0.90),
    ("INE", "sc", "原油", 495, -0.15, 0.37),
    ("INE", "nr", "20号胶", 12525, -0.18, 0.14),
    ("GFEX", "si", "工业硅", 9100, -0.16, 0.38),
    ("GFEX", "lc", "碳酸锂", 72950, 0.14, 0.76),
    ("GFEX", "ps", "多晶硅", 36720, 0.16, 0.56),
)


def demo_snapshot(intervals):
    end = date(2025, 5, 30)
    dates = [end - timedelta(days=offset) for offset in range(max(8, intervals[0]), -1, -1)]
    dates = [day.isoformat() for day in dates if day.weekday() < 5]
    rows = []
    for index, (exchange, symbol, name, base, slope, level) in enumerate(PRODUCTS):
        rng = Random(index)
        bars = []
        for offset, day in enumerate(dates):
            progress = offset / (len(dates) - 1)
            closeness = max(0, (progress - 0.84) / 0.16) * (level - 0.5) * 0.21
            wave = 0.05 * sin(progress * 18 + index) + 0.018 * sin(progress * 50 + index)
            close = base * (1 + slope * progress + wave + closeness + rng.uniform(-0.014, 0.014))
            opening = close * (1 + rng.uniform(-0.011, 0.011))
            bars.append(Bar(
                day, round(opening, 3), round(max(opening, close) * 1.006, 3),
                round(min(opening, close) * 0.994, 3), round(close, 3),
                f"{day}T09:00:00+08:00",
            ))
        rows.append(summarize_instrument(exchange, symbol, name, bars, intervals))
    return market_snapshot(rows, intervals, len(rows), demo=True, data_time=f"{end}T15:15:00+08:00")
