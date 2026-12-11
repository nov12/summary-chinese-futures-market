from email import message_from_string
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from dashboard import write_dashboard
from email_client import Email
from market import SHANGHAI, Bar, market_snapshot, normalize_bars, summarize_instrument
from market import summary_dataframe
from tqdata import TqdataClient


def timestamp(day):
    return pd.Timestamp(day, tz=SHANGHAI).value


def minute_frame(*starts):
    return pd.DataFrame([
        {"datetime": timestamp(start), "open": 100, "high": 110, "low": 95, "close": 106}
        for start in starts
    ])


class MarketReportTests(unittest.TestCase):
    def test_padded_bars_are_removed_and_friday_night_belongs_to_monday(self):
        frame = pd.DataFrame(
            [(0, 0, 0, 0, 0), (timestamp("2025-05-23 15:00"), 100, 110, 99, 104),
             (timestamp("2025-05-23 21:00"), 104, 107, 102, 103),
             (timestamp("2025-05-26 09:00"), 104, 108, 101, 106),
             (timestamp("2025-05-27"), 104, float("inf"), 101, 106)],
            columns=["datetime", "open", "high", "low", "close"],
        )
        self.assertEqual(normalize_bars(frame), [
            Bar("2025-05-23", 100, 110, 99, 104, "2025-05-23T15:00:00+08:00"),
            Bar("2025-05-26", 104, 108, 101, 106, "2025-05-26T09:00:00+08:00"),
        ])

    def test_snapshot_keeps_the_source_bar_time_for_an_evening_session(self):
        frame = pd.DataFrame([{
            "datetime": timestamp("2025-05-23 21:00"), "open": 100,
            "high": 110, "low": 95, "close": 106
        }])
        row = summarize_instrument("SHFE", "cu", "沪铜", normalize_bars(frame), [91])
        snapshot = market_snapshot([row], [91], 1)
        self.assertEqual(snapshot["date"], "2025-05-26")
        self.assertEqual(snapshot["rows"][0]["bar_time"], "2025-05-23T21:00:00+08:00")
        self.assertIsNone(snapshot["data_time"])

    def test_data_time_compares_both_products_and_excludes_an_open_minute(self):
        client = TqdataClient("user", "pass")
        now = datetime(2025, 5, 26, 15, 15, 20, tzinfo=SHANGHAI)
        frames = [
            minute_frame("2025-05-26 15:14", "2025-05-26 15:15"),
            minute_frame("2025-05-26 14:59"),
        ]
        with patch.object(client, "query_history", side_effect=frames) as query:
            result = client.last_complete_minute_end("2025-05-26", now=now)
        self.assertEqual(result, "2025-05-26T15:15:00+08:00")
        self.assertEqual([call.args[0] for call in query.call_args_list], ["KQ.i@CFFEX.T", "KQ.i@SHFE.au"])

    def test_gold_can_supply_the_later_minute_on_the_same_trading_day(self):
        client = TqdataClient("user", "pass")
        now = datetime(2025, 5, 26, 15, 1, tzinfo=SHANGHAI)
        frames = [
            minute_frame("2025-05-26 14:58"),
            minute_frame("2025-05-26 14:59"),
        ]
        with patch.object(client, "query_history", side_effect=frames):
            result = client.last_complete_minute_end("2025-05-26", now=now)
        self.assertEqual(result, "2025-05-26T15:00:00+08:00")

    def test_minute_lookup_reaches_back_when_the_night_session_has_started(self):
        client = TqdataClient("user", "pass")
        now = datetime(2025, 5, 26, 21, 5, tzinfo=SHANGHAI)
        frames = [
            minute_frame("2025-05-26 14:58"),
            minute_frame("2025-05-26 21:00", "2025-05-26 21:01"),
            minute_frame("2025-05-26 14:59", "2025-05-26 21:00", "2025-05-26 21:01"),
        ]
        with patch.object(client, "query_history", side_effect=frames) as query:
            result = client.last_complete_minute_end("2025-05-26", now=now)
        self.assertEqual(result, "2025-05-26T15:00:00+08:00")
        self.assertGreater(query.call_args.kwargs["length"], 2)

    def test_near_low_uses_the_historical_low_and_longest_tied_window(self):
        bars = [
            Bar("2025-05-26", 105, 125, 98, 109),
            Bar("2025-05-27", 105, 125, 98, 104),
            Bar("2025-05-28", 106, 115, 100, 110),
        ]
        row = summarize_instrument("SHFE", "cu", "沪铜", bars, [5, 2])
        self.assertEqual(row["signal"], "near_low")
        self.assertEqual(row["signal_days"], 5)
        self.assertAlmostEqual(row["distance"], 2 / 98 * 100)
        self.assertEqual(row["windows"][2]["count"], 2)
        self.assertAlmostEqual(row["windows"][5]["position"], 100 * 12 / 27)
        self.assertAlmostEqual(row["change"], 100 * 6 / 104)
        report = summary_dataframe(market_snapshot([row], [5, 2], 1))
        self.assertEqual(report.iloc[0]["方向"], "空")
        self.assertEqual(report.iloc[0]["5天内最低"], 98)

    def test_breakout_compares_with_earlier_bars_instead_of_todays_range(self):
        earlier = Bar("2025-05-26", 105, 110, 100, 104)
        high = Bar("2025-05-27", 105, 120, 102, 113)
        low = Bar("2025-05-27", 105, 108, 90, 94)

        rise = summarize_instrument("SHFE", "cu", "沪铜", [earlier, high], [365, 91])
        self.assertEqual((rise["signal"], rise["signal_days"], rise["reference_price"]), ("break_high", 365, 110))
        self.assertAlmostEqual(rise["distance"], 10 / 110 * 100)
        self.assertEqual(rise["windows"][365]["high"], 120)

        fall = summarize_instrument("SHFE", "cu", "沪铜", [earlier, low], [365, 91])
        self.assertEqual((fall["signal"], fall["signal_days"], fall["reference_price"]), ("break_low", 365, 100))
        self.assertEqual(fall["distance"], 10)

    def test_flat_window_and_one_bar_can_be_published(self):
        row = summarize_instrument("SHFE", "cu", "</script>", [
            Bar("2025-05-28", 100, 100, 100, 100)
        ], [91])
        self.assertIsNone(row["change"])
        self.assertEqual(row["signal"], "insufficient")
        self.assertIsNone(row["windows"][91]["position"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "site" / "index.html"
            write_dashboard(path, market_snapshot([row], [91], 1))
            html = path.read_text(encoding="utf-8")
            self.assertIn(r"\u003c/script>", html)
            self.assertNotIn("DASHBOARD_DATA", html)
            self.assertIn('href="data:image/png;base64,iVBOR', html)
            self.assertEqual(html.count("</script>"), 2)
            self.assertEqual(path.stat().st_mode & 0o444, 0o444)

    def test_full_provider_failure_does_not_generate_a_snapshot(self):
        client = TqdataClient("user", "pass")
        with self.assertRaisesRegex(RuntimeError, "没有可用"):
            client.snapshot()

    def test_one_index_failure_does_not_discard_other_products(self):
        client = TqdataClient("user", "pass", intervals=[91, 365])
        api = MagicMock()
        client.api = api
        api.query_quotes.side_effect = [
            ["SHFE.au2506", "SHFE.au2507", "DCE.i2509", "CZCE.SA509"],
            ["KQ.i@SHFE.au", "KQ.i@DCE.i"],
        ]
        api.query_symbol_info.return_value = pd.DataFrame({
            "instrument_id": ["KQ.i@SHFE.au"],
            "instrument_name": ["黄金指数"],
        })
        api.get_kline_serial.side_effect = [
            RuntimeError("暂时无法获取铁矿石"),
            pd.DataFrame([{
                "datetime": timestamp("2025-05-26 09:00"), "open": 100,
                "high": 110, "low": 95, "close": 106
            }]),
        ]
        try:
            client.query_contracts()
            client.query_all_history()
            result = client.snapshot()
        finally:
            client.close()
        self.assertEqual(result["expected"], 3)
        self.assertEqual(result["date"], "2025-05-26")
        self.assertEqual([row["name"] for row in result["rows"]], ["黄金"])
        self.assertEqual(api.get_kline_serial.call_count, 2)
        api.close.assert_called_once()


class EmailTests(unittest.TestCase):
    @patch("email_client.smtplib.SMTP_SSL")
    def test_only_the_intended_recipient_is_in_each_message(self, smtp):
        server = smtp.return_value.__enter__.return_value
        receivers = ["one@example.com", "two@example.com"]
        Email("sender@example.com", "pass", "smtp.example.com", 465).send_html(
            receivers, "行情", "<p>内容</p>"
        )
        messages = [message_from_string(call.args[2]) for call in server.sendmail.call_args_list]
        self.assertEqual([msg.get_all("To") for msg in messages], [[recipient] for recipient in receivers])
