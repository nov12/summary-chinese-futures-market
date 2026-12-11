"""CSV storage for the daily bars used to rebuild the market dashboard."""

import csv
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from market import Bar


PRICE_COLUMNS = ("open", "high", "low", "close")
LEGACY_DAILY_COLUMNS = ("exchange", "symbol", "trade_date", *PRICE_COLUMNS)
DAILY_COLUMNS = (*LEGACY_DAILY_COLUMNS, "bar_time")
PRODUCT_COLUMNS = ("exchange", "symbol", "name", "backfill_bars")


@dataclass(frozen=True)
class ProductHistory:
    name: str
    backfill_bars: int
    bars: list[Bar]


def read_csv(path, *schemas):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) not in schemas:
            raise ValueError(f"{path.name} 的 CSV 列与预期不符")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name} 第 {reader.line_num} 行的字段数量有误")
            yield row


def read_archive(directory):
    daily = directory / "daily.csv"
    products = directory / "products.csv"
    if not daily.exists() and not products.exists():
        return {}

    metadata = {}
    if products.exists():
        for row in read_csv(products, PRODUCT_COLUMNS):
            metadata[(row["exchange"], row["symbol"])] = (row["name"], int(row["backfill_bars"]))

    bars = defaultdict(dict)
    for row in read_csv(daily, DAILY_COLUMNS, LEGACY_DAILY_COLUMNS):
        key = (row["exchange"], row["symbol"])
        day = date.fromisoformat(row["trade_date"]).isoformat()
        prices = [float(row[field]) for field in PRICE_COLUMNS]
        if not all(map(isfinite, prices)):
            raise ValueError(f"daily.csv 包含无效价格 {key[0]}.{key[1]} {day}")
        bars[key][day] = Bar(day, *prices, row.get("bar_time") or None)

    return {
        key: ProductHistory(*metadata.get(key, (key[1], 0)), sorted(series.values()))
        for key, series in bars.items()
    }


def write_csv(path, fields, rows):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as file:
        try:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)
            file.close()
            os.chmod(file.name, 0o644)
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def write_archive(directory, archive):
    directory.mkdir(parents=True, exist_ok=True)
    products = sorted(archive.items())
    write_csv(directory / "daily.csv", DAILY_COLUMNS, (
        (*key, bar.date, *map(float, bar[1:5]), bar.timestamp)
        for key, product in products
        for bar in product.bars
    ))
    write_csv(directory / "products.csv", PRODUCT_COLUMNS, (
        (*key, product.name, product.backfill_bars) for key, product in products
    ))
