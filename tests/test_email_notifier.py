"""
tests/test_email_notifier.py — Email alert pipeline (no real SMTP traffic).
"""

import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from modules import email_notifier as en
from modules.dbot_engine import DBotEngine

ENV_ON = {
    "ALERT_EMAIL_ENABLED": "true",
    "SMTP_USER": "bot@example.com",
    "SMTP_APP_PASSWORD": "abcd efgh ijkl mnop",
    "ALERT_EMAIL_TO": "me@example.com",
    "ALERT_EMAIL_INSTANT": "true",
}


def _tx(cid, action, amount, ts, short, bal=None):
    d = {"contract_id": cid, "action_type": action, "amount": amount, "transaction_time": ts, "shortcode": short}
    if bal is not None:
        d["balance_after"] = bal
    return d


SAMPLE_TXS = [
    _tx(1, "buy", -2.0, 1796400000, "CALL_1HZ100V_3.77_1796400000_1796400030_S0P_0"),
    _tx(1, "sell", 3.77, 1796400030, "CALL_1HZ100V_3.77_1796400000_1796400030_S0P_0", 4492.81),
    _tx(2, "buy", -2.0, 1796402000, "PUT_1HZ100V_3.77_1796402000_1796402015_S0P_0"),
    _tx(2, "sell", 0.0, 1796402015, "PUT_1HZ100V_3.77_1796402000_1796402015_S0P_0", 4490.81),
    _tx(3, "buy", -2.0, 1796403000, "PUT_1HZ100V_3.77_1796403000_1796403015_S0P_0"),  # unsettled -> ignored
]


class TestReportBuilding(unittest.TestCase):
    def test_parse_and_stats(self):
        trades = en.parse_statement_transactions(SAMPLE_TXS)
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0]["dur"], 30)
        self.assertEqual(trades[0]["dir"], "CALL")
        self.assertTrue(trades[0]["won"])
        self.assertEqual(trades[1]["dur"], 15)
        s = en.compute_stats(trades)
        self.assertEqual((s["wins"], s["losses"]), (1, 1))
        self.assertAlmostEqual(s["net"], -0.23)
        self.assertAlmostEqual(s["breakeven_wr"], 53.05, places=1)

    def test_build_report_content(self):
        trades = en.parse_statement_transactions(SAMPLE_TXS)
        subject, text, html = en.build_daily_report("2026-12-04", trades, 4490.81, {"consecutive_losses": 1})
        self.assertIn("2026-12-04", subject)
        self.assertIn("-0.23", subject)
        self.assertIn("1W/1L", subject)
        self.assertIn("30s", text)
        self.assertIn("15s", text)
        self.assertIn("<table", html)

    def test_empty_day_report(self):
        subject, text, _ = en.build_daily_report("2026-12-05", [], 4488.81)
        self.assertIn("0W/0L", subject)
        self.assertIn("no trades today", text)


class TestNotifier(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state_patch = patch.object(en, "STATE_FILE", os.path.join(self.tmp.name, "email_state.json"))
        self.state_patch.start()

    def tearDown(self):
        self.state_patch.stop()
        self.tmp.cleanup()

    def test_disabled_when_unconfigured(self):
        with patch.dict(os.environ, {"ALERT_EMAIL_ENABLED": "true", "SMTP_USER": "", "SMTP_APP_PASSWORD": ""}, clear=False):
            n = en.EmailNotifier()
        self.assertFalse(n.enabled)
        self.assertFalse(asyncio.run(n.send("x", "y")))

    def test_send_uses_starttls_and_strips_password_spaces(self):
        with patch.dict(os.environ, ENV_ON, clear=False):
            n = en.EmailNotifier()
        smtp_instance = MagicMock()
        with patch("smtplib.SMTP") as smtp_cls:
            smtp_cls.return_value.__enter__.return_value = smtp_instance
            ok = asyncio.run(n.send("Subject", "Body", "<b>Body</b>"))
        self.assertTrue(ok)
        smtp_instance.starttls.assert_called_once()
        smtp_instance.login.assert_called_once_with("bot@example.com", "abcdefghijklmnop")
        smtp_instance.sendmail.assert_called_once()

    def test_smtp_failure_never_raises(self):
        with patch.dict(os.environ, ENV_ON, clear=False):
            n = en.EmailNotifier()
        with patch("smtplib.SMTP", side_effect=OSError("network down")):
            self.assertFalse(asyncio.run(n.send("S", "B")))

    def test_alert_throttling(self):
        with patch.dict(os.environ, ENV_ON, clear=False):
            n = en.EmailNotifier()
        with patch.object(n, "send", new_callable=AsyncMock, return_value=True) as mock_send:
            self.assertTrue(asyncio.run(n.send_alert("streak", "s", "b", throttle_s=1800)))
            self.assertFalse(asyncio.run(n.send_alert("streak", "s", "b", throttle_s=1800)))
            self.assertTrue(asyncio.run(n.send_alert("other", "s", "b", throttle_s=1800)))
        self.assertEqual(mock_send.await_count, 2)

    def test_daily_report_dedup(self):
        with patch.dict(os.environ, ENV_ON, clear=False):
            n = en.EmailNotifier()
        api = MagicMock()
        api.send = AsyncMock(side_effect=lambda req: (
            {"statement": {"transactions": SAMPLE_TXS}} if "statement" in req else {"balance": {"balance": 4490.81}}
        ))
        with patch.object(n, "send", new_callable=AsyncMock, return_value=True) as mock_send:
            self.assertTrue(asyncio.run(n.send_daily_report(api, "2026-12-04")))
            self.assertFalse(asyncio.run(n.send_daily_report(api, "2026-12-04")))
        self.assertEqual(mock_send.await_count, 1)
        self.assertTrue(n.already_sent("2026-12-04"))
        # Statement query is scoped to the UTC day
        stmt_req = api.send.await_args_list[0].args[0]
        self.assertEqual(stmt_req["date_to"] - stmt_req["date_from"], 86399)


class TestEngineIntegration(unittest.TestCase):
    def test_rollover_triggers_report_for_previous_day(self):
        async def scenario():
            engine = DBotEngine(persist_session=False, use_streaming=False)
            engine.notifier = MagicMock(enabled=True)
            engine._send_daily_report = AsyncMock()
            engine.daily_date_utc = "2026-12-04"
            engine.daily_net_pnl = -2.23
            engine._reset_daily_metrics("2026-12-05")
            await asyncio.gather(*list(engine._bg_tasks))
            return engine

        engine = asyncio.run(scenario())
        engine._send_daily_report.assert_awaited_once()
        date_arg, snap = engine._send_daily_report.await_args.args
        self.assertEqual(date_arg, "2026-12-04")
        self.assertAlmostEqual(snap["daily_net_pnl"], -2.23)
        self.assertEqual(engine.daily_net_pnl, 0.0)

    def test_restore_path_does_not_email(self):
        engine = DBotEngine(persist_session=False, use_streaming=False)
        engine.notifier = MagicMock(enabled=True)
        engine._send_daily_report = AsyncMock()
        engine.daily_date_utc = "2026-12-04"
        engine._reset_daily_metrics("2026-12-05", notify=False)
        engine._send_daily_report.assert_not_called()


if __name__ == "__main__":
    unittest.main()
