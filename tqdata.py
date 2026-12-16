"""Market data adapter for Tianqin futures indices."""

import logging
import re
from datetime import date, datetime, timedelta

import pandas as pd

from archive import ProductHistory
from market import EXCHANGES, SHANGHAI, last_complete_trading_date, market_snapshot, normalize_bars
from market import normalize_intervals, summarize_instrument, summary_dataframe


logger = logging.getLogger(__name__)
FUTURE = re.compile(r"([A-Z]+)\.([A-Za-z]+)\d+")
CONTINUOUS = re.compile(r"KQ\.[im]@([A-Z]+)\.([A-Za-z]+)")
MAX_KLINE_BARS = 10000
DAILY_REFRESH_BARS = 3
# Treasury bond futures trade to 15:15, later than the 15:00 gold session.
TIME_REFERENCE_PRODUCTS = (("CFFEX", "T"), ("SHFE", "au"))
# Gold's overnight session can add up to 330 minute bars.
MINUTE_LOOKBACK_BARS = 360


def update_length(product, required_bars, as_of):
    if product is None:
        return max(2, required_bars)
    gap = (as_of - date.fromisoformat(product.bars[-1].date)).days
    backfill = required_bars if product.backfill_bars < required_bars else 0
    # Overlap the previous two days to merge revised bars and cover non-trading days.
    return min(MAX_KLINE_BARS, max(DAILY_REFRESH_BARS, gap + 2, backfill))


class TqdataClient:
    def __init__(self, username: str, password: str, *, intervals=(90, 180, 270, 365)):
        self._username = username
        self._password = password
        self.api = None
        self.intervals = normalize_intervals(intervals)
        self.only_symbols = {}
        self.current_symbol = {}
        self.archive = {}

    @property
    def inited(self):
        return self.api is not None

    def login(self):
        if self.inited:
            return True
        if not self._username or not self._password:
            return False

        from tqsdk import TqApi, TqAuth

        try:
            self.api = TqApi(auth=TqAuth(self._username, self._password))
        except Exception as error:
            logger.error("天勤登录失败（%s），请检查账号权限及网络。", type(error).__name__)
        return self.inited

    def close(self):
        if self.inited:
            api, self.api = self.api, None
            api.close()

    def reconnect(self):
        self.close()
        return self.login()

    def query_contracts(self):
        if not self.inited:
            return
        contracts = {}
        roots = {}
        for contract in self.api.query_quotes(ins_class="FUTURE", expired=False):
            match = FUTURE.fullmatch(contract)
            if match and match[1] in EXCHANGES:
                exchange, symbol = match.groups()
                contracts.setdefault(exchange, set()).add(contract.split(".")[1])
                roots.setdefault(exchange, set()).add(symbol)

        self.current_symbol = {exchange: sorted(items) for exchange, items in contracts.items()}
        self.only_symbols = {exchange: sorted(items) for exchange, items in roots.items()}

    def query_all_history(self, archive=None, *, now=None):
        if not self.inited:
            return

        now = now or datetime.now(SHANGHAI)
        as_of = now.date()
        # Bars of the trading day still in session are partial, so only finished days are kept.
        cutoff = last_complete_trading_date(now).isoformat()
        history = {}
        for key, product in (archive or {}).items():
            # An earlier intraday run may have archived a partial bar. Drop it and fetch it again once final.
            bars = [bar for bar in product.bars if bar.date <= cutoff]
            if bars:
                history[key] = ProductHistory(product.name, product.backfill_bars, bars)
        contracts = {
            f"KQ.i@{exchange}.{symbol}": (exchange, symbol)
            for exchange, symbols in sorted(self.only_symbols.items())
            for symbol in symbols
        }
        available = set(self.api.query_quotes(ins_class="INDEX"))
        indices = {contract: key for contract, key in contracts.items() if contract in available}
        names = self.query_names([
            contract for contract, key in indices.items()
            if key not in history or history[key].name == key[1]
        ])

        logger.info("正在请求 %d 个商品与金融期货指数的日线数据。", len(indices))
        refreshed = 0
        requested_bars = 0
        for contract, key in indices.items():
            previous = history.get(key)
            length = update_length(previous, self.intervals[0], as_of)
            requested_bars += length
            frame = self.query_history(contract, length=length)
            incoming = [bar for bar in normalize_bars(frame) if bar.date <= cutoff]
            if not incoming:
                logger.warning("%s 无可用日线。", contract)
                continue

            merged = {bar.date: bar for bar in previous.bars} if previous else {}
            merged.update((bar.date, bar) for bar in incoming)
            name = names.get(contract) or (previous.name if previous else key[1])
            depth = max(length, previous.backfill_bars if previous else 0)
            history[key] = ProductHistory(name, depth, sorted(merged.values()))
            refreshed += 1

        if not refreshed:
            raise RuntimeError("本次未取得可用的日线数据，未更新归档与页面")
        self.archive = history
        logger.info("更新了 %d/%d 个品种，本次共请求 %d 根日线。", refreshed, len(indices), requested_bars)

    def query_names(self, contracts):
        if not contracts:
            return {}
        try:
            info = self.api.query_symbol_info(contracts)
            return {
                instrument_id: name.removesuffix("指数").strip()
                for instrument_id, name in zip(info["instrument_id"], info["instrument_name"])
                if isinstance(name, str)
            }
        except Exception as error:
            logger.warning("品种名称暂不可用，将显示代码（%s）。", type(error).__name__)
            return {}

    def query_history(self, contract, interval=86400, length=300):
        if not self.inited:
            return None
        continuous = CONTINUOUS.fullmatch(contract)
        future = FUTURE.fullmatch(contract)
        if continuous:
            exchange, symbol = continuous.groups()
            known = symbol in self.only_symbols.get(exchange, ())
        elif future:
            known = contract.split(".")[1] in self.current_symbol.get(future[1], ())
        else:
            return None
        if not known:
            return None

        try:
            return self.api.get_kline_serial(contract, interval, length).sort_values("datetime")
        except Exception as error:
            logger.warning("%s 取数失败（%s）。", contract, type(error).__name__)
            return None

    def last_complete_minute_end(self, trade_date, *, now=None):
        now = now or datetime.now(SHANGHAI)
        minute = timedelta(minutes=1)
        last_complete_start = pd.Timestamp(now - minute).value
        endings = []
        for exchange, symbol in TIME_REFERENCE_PRODUCTS:
            contract = f"KQ.i@{exchange}.{symbol}"
            for length in (2, MINUTE_LOOKBACK_BARS):
                frame = self.query_history(contract, interval=60, length=length)
                if frame is None:
                    break
                bars = normalize_bars(frame.loc[frame["datetime"].le(last_complete_start)])
                bar = next((bar for bar in bars if bar.date == trade_date), None)
                if bar:
                    endings.append((datetime.fromisoformat(bar.timestamp) + minute, contract))
                    break
                # Retry only when the feed has already entered the next session.
                if not bars or bars[-1].date <= trade_date:
                    break

        if not endings:
            return None
        end, contract = max(endings)
        timestamp = end.isoformat(timespec="seconds")
        logger.info("数据时间取自 %s 的最后一根已结束分钟线：%s。", contract, timestamp)
        return timestamp

    def snapshot(self, days=None):
        intervals = self.intervals if days is None else normalize_intervals(days)
        rows = [
            summarize_instrument(
                exchange, symbol, product.name, product.bars, intervals
            )
            for exchange, symbols in sorted(self.only_symbols.items())
            for symbol in symbols
            if (product := self.archive.get((exchange, symbol)))
        ]
        return market_snapshot(rows, intervals, sum(map(len, self.only_symbols.values())))

    def generate_extreme_dataframe(self, days=None):
        if not self.archive:
            return pd.DataFrame()
        return summary_dataframe(self.snapshot(days))

    def get_dominant(self, symbol):
        if not self.login():
            return None
        product, _, exchange = symbol.partition(".")
        product = re.sub(r"\d", "", product)
        if not product.isalpha():
            return None
        for candidate in dict.fromkeys((product, product.swapcase())):
            matches = self.api.query_cont_quotes(exchange_id=exchange or None, product_id=candidate)
            if matches:
                market, contract = matches[0].split(".", 1)
                return f"{contract}.{market}" if exchange else contract
        return None

    def is_trading(self, trade_date: date | None = None):
        if not self.login():
            return False
        trade_date = trade_date or datetime.now(SHANGHAI).date()
        calendar = self.api.get_trading_calendar(trade_date, trade_date)
        return bool(calendar["trading"].iloc[0])
