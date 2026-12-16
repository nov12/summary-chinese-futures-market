import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from archive import ProductHistory, read_archive, write_archive
from market import Bar, SHANGHAI, last_complete_trading_date
from tqdata import TqdataClient, update_length


AFTER_CLOSE = datetime(2025, 5, 26, 19, 7, tzinfo=SHANGHAI)


def daily_frame(rows):
    return pd.DataFrame(
        [
            (pd.Timestamp(timestamp, tz=SHANGHAI).value, *prices)
            for timestamp, *prices in rows
        ],
        columns=["datetime", "open", "high", "low", "close"],
    )


class ArchiveTests(unittest.TestCase):
    def test_daily_csv_round_trip_and_no_changes_on_repeat(self):
        bars = [
            Bar("2025-05-23", 105, 110, 100, 109),
            Bar("2025-05-26", 108, 115, 102, 110, "2025-05-23T21:00:00+08:00"),
        ]
        original = {("SHFE", "au"): ProductHistory("黄金", 547, bars)}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertEqual(read_archive(path), {})
            write_archive(path, original)
            first = {file.name: file.read_bytes() for file in path.iterdir()}
            self.assertEqual(read_archive(path), original)

            write_archive(path, read_archive(path))
            self.assertEqual({file.name: file.read_bytes() for file in path.iterdir()}, first)

    def test_existing_archive_without_bar_times_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "daily.csv").write_text(
                "exchange,symbol,trade_date,open,high,low,close\nSHFE,au,2025-05-23,105,110,100,109\n",
                encoding="utf-8",
            )
            archive = read_archive(path)
            old_bar = archive[("SHFE", "au")].bars[0]
            self.assertEqual(old_bar, Bar("2025-05-23", 105, 110, 100, 109))
            write_archive(path, archive)
            self.assertEqual(read_archive(path), archive)

    def test_fetch_length_covers_gaps_and_expanded_windows(self):
        bar = Bar("2025-05-23", 100, 110, 95, 106)
        product = ProductHistory("黄金", 547, [bar])
        self.assertEqual(update_length(None, 547, date(2025, 5, 26)), 547)
        self.assertEqual(update_length(product, 547, date(2025, 5, 24)), 3)
        self.assertEqual(update_length(product, 547, date(2025, 5, 26)), 5)
        self.assertEqual(update_length(product, 547, date(2025, 6, 3)), 13)
        self.assertEqual(update_length(product, 730, date(2025, 5, 26)), 730)

    def test_updates_replace_overlap_and_retain_history_after_partial_failure(self):
        client = TqdataClient("user", "pass", intervals=[91, 547])
        api = MagicMock()
        client.api = api
        api.query_quotes.side_effect = [
            ["SHFE.au2506", "DCE.i2509"], ["KQ.i@SHFE.au", "KQ.i@DCE.i"]
        ]
        api.get_kline_serial.side_effect = [
            RuntimeError("指数暂不可用"),
            daily_frame([
                ("2025-05-23 15:00", 105, 111, 100, 109),
                ("2025-05-26 15:00", 109, 113, 105, 112),
                ("2025-05-26 21:00", 112, 117, 107, 116),
            ]),
        ]
        archived = {
            ("SHFE", "au"): ProductHistory("黄金", 547, [
                Bar("2025-05-22", 103, 109, 96, 105),
                Bar("2025-05-23", 105, 110, 100, 108),
            ]),
            ("DCE", "i"): ProductHistory("铁矿石", 547, [Bar("2025-05-23", 100, 110, 95, 106)]),
            ("SHFE", "wr"): ProductHistory("线材", 547, [Bar("2025-05-23", 100, 110, 95, 106)]),
        }

        client.query_contracts()
        client.query_all_history(archived, now=AFTER_CLOSE)
        snapshot = client.snapshot()

        product = client.archive[("SHFE", "au")]
        self.assertEqual([bar.close for bar in product.bars], [105, 109, 112])
        self.assertEqual(archived[("SHFE", "au")].bars[-1].close, 108)
        self.assertEqual([bar.high for bar in product.bars], [109, 111, 113])
        self.assertEqual(client.archive[("DCE", "i")], archived[("DCE", "i")])
        self.assertIn(("SHFE", "wr"), client.archive)
        self.assertEqual([row["symbol"] for row in snapshot["rows"]], ["i", "au"])
        self.assertEqual(snapshot["date"], "2025-05-26")
        self.assertAlmostEqual(snapshot["rows"][1]["change"], 3 / 109 * 100)
        api.get_kline_serial.assert_called_with("KQ.i@SHFE.au", 86400, 5)
        api.query_symbol_info.assert_not_called()

    def test_zero_success_keeps_previous_archive(self):
        client = TqdataClient("user", "pass", intervals=[91])
        api = MagicMock()
        client.api = api
        api.query_quotes.side_effect = [["SHFE.au2506"], ["KQ.i@SHFE.au"]]
        api.get_kline_serial.side_effect = RuntimeError("行情服务故障")
        cached = {
            ("SHFE", "au"): ProductHistory("黄金", 91, [Bar("2025-05-23", 100, 110, 95, 106)]),
        }
        client.query_contracts()
        with self.assertRaisesRegex(RuntimeError, "未更新归档"):
            client.query_all_history(cached, now=AFTER_CLOSE)
        self.assertEqual(cached[("SHFE", "au")].bars[-1].close, 106)

    def history_after(self, now, archived, frame):
        client = TqdataClient("user", "pass", intervals=[91])
        api = MagicMock()
        client.api = api
        api.query_quotes.side_effect = [["SHFE.au2506"], ["KQ.i@SHFE.au"]]
        api.get_kline_serial.return_value = frame
        client.query_contracts()
        client.query_all_history(archived, now=now)
        return client

    def test_intraday_run_discards_the_unfinished_day_and_purges_the_archived_one(self):
        # Monday 10:30: Monday's bar, opened by Friday's night session, is still forming.
        frame = daily_frame([
            ("2025-05-22 21:00", 105, 111, 100, 109),  # Friday's final bar
            ("2025-05-23 21:00", 109, 110, 108, 109.5),  # Monday's partial bar
        ])
        archived = {("SHFE", "au"): ProductHistory("黄金", 91, [
            Bar("2025-05-23", 105, 110, 100, 108),
            Bar("2025-05-26", 109, 110, 108, 109.5),  # stored by an earlier intraday run
        ])}
        client = self.history_after(datetime(2025, 5, 26, 10, 30, tzinfo=SHANGHAI), archived, frame)

        bars = client.archive[("SHFE", "au")].bars
        self.assertEqual([bar.date for bar in bars], ["2025-05-23"])
        self.assertEqual(bars[0].close, 109)
        self.assertEqual(client.snapshot()["date"], "2025-05-23")
        self.assertEqual(len(archived[("SHFE", "au")].bars), 2)

    def test_night_session_bar_is_not_published_before_the_day_closes(self):
        frame = daily_frame([
            ("2025-05-26 15:00", 109, 113, 105, 112),
            ("2025-05-26 21:00", 112, 117, 107, 116),
        ])
        client = self.history_after(datetime(2025, 5, 26, 22, 0, tzinfo=SHANGHAI), {}, frame)
        self.assertEqual([bar.date for bar in client.archive[("SHFE", "au")].bars], ["2025-05-26"])

    def test_product_with_only_an_unfinished_bar_is_refetched_in_full(self):
        frame = daily_frame([("2025-05-23 15:00", 105, 111, 100, 109)])
        archived = {("SHFE", "au"): ProductHistory("黄金", 91, [Bar("2025-05-26", 109, 110, 108, 109.5)])}
        client = self.history_after(datetime(2025, 5, 26, 10, 30, tzinfo=SHANGHAI), archived, frame)
        self.assertEqual([bar.date for bar in client.archive[("SHFE", "au")].bars], ["2025-05-23"])

    def test_last_complete_trading_date_switches_after_the_day_session(self):
        def at(*args):
            return last_complete_trading_date(datetime(*args, tzinfo=SHANGHAI)).isoformat()

        self.assertEqual(at(2025, 5, 27, 9, 0), "2025-05-26")
        self.assertEqual(at(2025, 5, 27, 15, 29), "2025-05-26")
        self.assertEqual(at(2025, 5, 27, 15, 30), "2025-05-27")
        self.assertEqual(at(2025, 5, 27, 23, 0), "2025-05-27")
        # Night-session hours after midnight still belong to the day that has not closed.
        self.assertEqual(at(2025, 5, 28, 1, 0), "2025-05-27")
        self.assertEqual(at(2025, 5, 24, 1, 0), "2025-05-23")
