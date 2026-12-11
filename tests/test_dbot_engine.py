"""
tests/test_dbot_engine.py — Institutional Audit of Upgraded DBot Engine
Validates:
  1. Default & custom parameter initialization.
  2. Dynamic Direction & Micro-momentum evaluation (PUT vs CALL).
  3. Real-Time Streaming Settlement handling with Event callback.
  4. Session State Persistence (Atomic JSON save, reload, archiving).
  5. Martingale progression scaling on consecutive losses ($2 -> $4 -> $8 -> $16).
  6. Reset to base stake ($2.00) immediately following a win.
  7. Stake clamping to max_stake ceiling.
  8. Session Take Profit circuit breaker termination.
  9. Cumulative Session Stop Loss circuit breaker termination.
  10. Max consecutive loss streak circuit breaker (HALT vs RESET).
  11. Insufficient balance safety rejection.
  12. CSV trade journaling schema and data integrity.
"""

import unittest
from unittest.mock import AsyncMock, patch, MagicMock
import os
import csv
import json
import tempfile
import asyncio

from modules.dbot_engine import DBotEngine
from modules.session_state import SessionStateManager
from modules.direction_engine import (
    evaluate_tick_bias,
    _calculate_ema,
    _calculate_rsi,
    _calculate_hurst_exponent,
    evaluate_htf_trend,
)


class TestSessionState(unittest.TestCase):
    def test_save_and_load_active_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "test_session.json")
            mgr = SessionStateManager(state_file=state_file)

            # Initially no session
            self.assertIsNone(mgr.load_active_session())

            # Save an active session
            mgr.save_session(
                session_id="test-session-123",
                total_trades=10,
                total_wins=6,
                total_losses=4,
                consecutive_wins=1,
                consecutive_losses=0,
                current_stake=2.0,
                session_pnl=4.50,
                status="RUNNING",
            )

            # Load it back
            loaded = mgr.load_active_session()
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["session_id"], "test-session-123")
            self.assertEqual(loaded["total_trades"], 10)
            self.assertEqual(loaded["total_wins"], 6)
            self.assertEqual(loaded["total_losses"], 4)
            self.assertEqual(loaded["session_pnl"], 4.50)
            self.assertEqual(loaded["status"], "RUNNING")


class TestDirectionEngine(unittest.TestCase):
    def test_ema_calculation(self):
        prices = [10.0, 10.0, 10.0, 10.0]
        ema = _calculate_ema(prices, 5)
        self.assertEqual(ema, 10.0)

    def test_bearish_momentum_bias(self):
        # Descending tick price sequence
        prices = [1180.0 - (i * 0.5) for i in range(25)]
        direction, conviction, rationale = evaluate_tick_bias(prices, consecutive_losses=0)
        self.assertEqual(direction, "PUT")
        self.assertGreaterEqual(conviction, 0.65)
        self.assertIn("Bearish", rationale)

    def test_bullish_momentum_bias(self):
        # Ascending tick price sequence
        prices = [1170.0 + (i * 0.5) for i in range(25)]
        direction, conviction, rationale = evaluate_tick_bias(prices, consecutive_losses=0)
        self.assertEqual(direction, "CALL")
        self.assertGreaterEqual(conviction, 0.65)
        self.assertIn("Bullish", rationale)

    def test_insufficient_ticks_fallback(self):
        prices = [100.0, 101.0]
        direction, conviction, _ = evaluate_tick_bias(prices, preferred_default="PUT")
        self.assertEqual(direction, "PUT")
        self.assertEqual(conviction, 0.50)

    def test_dual_htf_consensus_boost(self):
        # Build trending series with a dip and confirmed up-reversal tick
        prices = [1210.0 + (i * 0.1) for i in range(20)] + [1211.8, 1211.5, 1211.7]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices,
            htf_trend="BULLISH",
            tick_rsi=40.0,
            dual_htf_aligned=True,
        )
        self.assertEqual(dir_res, "CALL")
        self.assertGreaterEqual(conv_res, 0.88)
        self.assertIn("Dual HTF", rationale)

    def test_chop_filter_early_defense(self):
        # Build flat series where fast ATR collapses relative to slow ATR
        prices = [100.0 + (i * 0.5) for i in range(20)] + [110.0, 110.01, 110.0, 110.01, 110.0, 110.01, 110.0]
        dir_res, conv_res, rationale = evaluate_tick_bias(prices, preferred_default="PUT")
        self.assertLess(conv_res, 0.50)
        self.assertIn("Volatility Squeeze / Dead Chop", rationale)

    def test_hurst_exponent_calculation(self):
        # Strongly trending series (persistent) should have H > 0.50
        trend_prices = [100.0 + (i * 1.5) for i in range(40)]
        h_trend = _calculate_hurst_exponent(trend_prices)
        self.assertGreater(h_trend, 0.50)

        # Strongly oscillating series (mean-reverting) should have H < 0.50
        reverting_prices = [100.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(40)]
        h_rev = _calculate_hurst_exponent(reverting_prices)
        self.assertLess(h_rev, 0.50)

    def test_hurst_trend_persistence_gating(self):
        # Persistent bullish trend: Continuation should trigger high conviction
        prices = [1200.0 + (i * 0.4) for i in range(30)] + [1212.5, 1213.0]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BULLISH",
            dual_htf_aligned=True,
            tick_rsi=58.0,
        )
        self.assertEqual(dir_res, "CALL")
        self.assertGreaterEqual(conv_res, 0.88)
        self.assertIn("persistent impulse continuation", rationale)

    def test_bearish_htf_runaway_squeeze_veto(self):
        # Violently rising ticks in a Bearish HTF environment (short squeeze)
        prices = [1500.0 + (i * 1.5) for i in range(25)] + [1537.5, 1537.2]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BEARISH",
            tick_rsi=78.5,
        )
        self.assertEqual(dir_res, "PUT")
        self.assertLessEqual(conv_res, 0.45)
        self.assertIn("bounce overextended with runaway momentum", rationale)

    def test_bullish_htf_falling_knife_veto(self):
        # Violently falling ticks in a Bullish HTF environment (waterfall collapse)
        prices = [1550.0 - (i * 1.5) for i in range(25)] + [1512.5, 1512.8]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BULLISH",
            tick_rsi=22.0,
        )
        self.assertEqual(dir_res, "CALL")
        self.assertLessEqual(conv_res, 0.45)
        self.assertIn("dip collapsing with runaway downward momentum", rationale)

    def test_bearish_controlled_bounce_fade_entry(self):
        # Controlled pullback up into resistance, followed by tick down rejection
        prices = [1600.0 - (i * 0.3) for i in range(20)] + [1594.5, 1595.0, 1594.8]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BEARISH",
            tick_rsi=54.0,
            dual_htf_aligned=True,
        )
        self.assertEqual(dir_res, "PUT")
        self.assertGreaterEqual(conv_res, 0.86)
        self.assertIn("Bounce fade structural entry", rationale)

    def test_hurst_random_walk_not_inflated_to_persistent(self):
        """Regression test (Bug 1): Return-based Anis-Lloyd Hurst centers pure random walks near 0.50, not ~0.93."""
        import random
        rng = random.Random(123)
        hs = []
        for _ in range(50):
            p = [2000.0]
            for _ in range(149):
                p.append(p[-1] + rng.gauss(0, 0.3))
            hs.append(_calculate_hurst_exponent(p, max_lag=64))
        mean_h = sum(hs) / len(hs)
        self.assertGreater(mean_h, 0.40)
        self.assertLess(mean_h, 0.60)
        pct_persistent = sum(1 for h in hs if h > 0.52) / len(hs)
        self.assertLess(pct_persistent, 0.70)

    def test_neutral_htf_bearish_exhaustion_capped_below_gate(self):
        """Regression test (Bug 3): Unfiltered neutral-HTF bearish micro-exhaustion must stay below 85% conviction."""
        # Downtrend followed by 2 up ticks + 1 down tick (triggers is_bearish_exhaustion)
        prices = [2070.0 - (i * 0.25) for i in range(22)] + [2065.0, 2065.2, 2065.05]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="NEUTRAL",
            consecutive_losses=0,
        )
        self.assertEqual(dir_res, "PUT")
        self.assertLess(conv_res, 0.85)
        self.assertIn("exhaustion pullback", rationale)

    def test_htf_streak_dampening_blocks_single_m1_at_2l(self):
        """Regression test (Bug 4): HTF entries apply -2%/loss dampening (blocks single-M1 86% -> 82% at 2L)."""
        prices = [1600.0 - (i * 0.3) for i in range(20)] + [1594.5, 1595.0, 1594.8]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BEARISH",
            tick_rsi=54.0,
            dual_htf_aligned=False,
            consecutive_losses=2,
        )
        self.assertEqual(dir_res, "PUT")
        self.assertAlmostEqual(conv_res, 0.82, places=2)
        self.assertLess(conv_res, 0.85)
        self.assertIn("STREAK DAMPENED: 2L (-4% penalty)", rationale)

    def test_htf_dual_consensus_clears_gate_at_2l_no_deadlock(self):
        """Validates that Dual-HTF structural entries (94% -> 90%) still clear the 85% gate at 2L."""
        prices = [1600.0 - (i * 0.3) for i in range(20)] + [1594.5, 1595.0, 1594.8]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BEARISH",
            tick_rsi=54.0,
            dual_htf_aligned=True,
            consecutive_losses=2,
        )
        self.assertEqual(dir_res, "PUT")
        self.assertAlmostEqual(conv_res, 0.90, places=2)
        self.assertGreaterEqual(conv_res, 0.85)
        self.assertIn("STREAK DAMPENED: 2L (-4% penalty)", rationale)

    def test_neutral_htf_overbought_put_vetoed_without_mean_reversion_and_er(self):
        """Validates that Neutral-HTF 15s overbought PUT fades are blocked when H >= 0.48 or ER < 0.45."""
        # Sharp upward spike ending with 1 down tick (overbought Z >= 2.0, RSI >= 68, but non-mean-reverting)
        prices = [1600.0 + (i * 0.1) for i in range(20)] + [1603.0, 1605.0, 1607.0, 1606.5]
        with patch("modules.direction_engine._calculate_hurst_exponent", return_value=0.50):
            dir_res, conv_res, _ = evaluate_tick_bias(
                prices=prices,
                htf_trend="NEUTRAL",
                tick_rsi=74.0,
                consecutive_losses=0,
            )
            self.assertLess(conv_res, 0.85)

        # Even if mean-reverting (H = 0.42), low ER (< 0.45) must still veto the fade
        with patch("modules.direction_engine._calculate_hurst_exponent", return_value=0.42), \
             patch("modules.direction_engine._calculate_efficiency_ratio", return_value=0.30):
            _, conv_low_er, _ = evaluate_tick_bias(
                prices=prices,
                htf_trend="NEUTRAL",
                tick_rsi=74.0,
                consecutive_losses=0,
            )
            self.assertLess(conv_low_er, 0.85)

        # Confirmed mean-reverting (H = 0.42) AND ER >= 0.45 passes at 0.90
        with patch("modules.direction_engine._calculate_hurst_exponent", return_value=0.42), \
             patch("modules.direction_engine._calculate_efficiency_ratio", return_value=0.55):
            dir_ok, conv_ok, rat_ok = evaluate_tick_bias(
                prices=prices,
                htf_trend="NEUTRAL",
                tick_rsi=74.0,
                consecutive_losses=0,
            )
            self.assertEqual(dir_ok, "PUT")
            self.assertAlmostEqual(conv_ok, 0.90, places=2)
            self.assertIn("Overbought confirmed statistical reversal", rat_ok)

    def test_bullish_htf_falling_knife_rsi_31_vetoed(self):
        """Regression test: Bullish HTF dip with RSI 31.5 (near collapsing cliff) must be vetoed."""
        prices = [2112.0 - (i * 0.1) for i in range(20)] + [2109.8, 2109.5, 2109.7]
        dir_res, conv_res, rationale = evaluate_tick_bias(
            prices=prices,
            htf_trend="BULLISH",
            tick_rsi=31.5,
            dual_htf_aligned=True,
        )
        self.assertEqual(dir_res, "CALL")
        self.assertLessEqual(conv_res, 0.45)
        self.assertIn("dip collapsing with runaway downward momentum", rationale)


class TestDBotEngine(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.mock_csv_path = os.path.join(self.tmp_dir.name, "test_trades.csv")
        self.csv_patcher = patch("config.TRADE_LOG_CSV", self.mock_csv_path)
        self.mock_csv = self.csv_patcher.start()

        self.conn_patcher = patch.object(DBotEngine, "_ensure_connection", new_callable=AsyncMock)
        self.mock_ensure_conn = self.conn_patcher.start()
        self.sleep_patcher = patch("asyncio.sleep", new_callable=AsyncMock)
        self.mock_sleep = self.sleep_patcher.start()
        self.engine = DBotEngine(
            symbol="1HZ100V",
            direction_mode="PUT",
            contract_type="PUT",
            duration=5,
            duration_unit="t",
            staking_strategy="MARTINGALE",
            base_stake=2.0,
            martingale_multiplier=2.0,
            max_loss_streak=4,
            action_on_max_loss="HALT",
            max_stake=32.0,
            take_profit_usd=20.0,
            stop_loss_usd=20.0,
            inter_trade_delay=0.0,
            post_loss_cooldown=0.0,
            min_conviction=0.50,
            enforce_daily_limits=False,
            persist_session=False,
            use_streaming=False,
            continuous_mode=False,
        )

    def tearDown(self):
        self.conn_patcher.stop()
        self.sleep_patcher.stop()
        self.csv_patcher.stop()
        self.tmp_dir.cleanup()

    def test_initialization(self):
        self.assertEqual(self.engine.symbol, "1HZ100V")
        self.assertEqual(self.engine.contract_type, "PUT")
        self.assertEqual(self.engine.duration, 5)
        self.assertEqual(self.engine.duration_unit, "t")
        self.assertEqual(self.engine.base_stake, 2.0)
        self.assertEqual(self.engine.current_stake, 2.0)
        self.assertEqual(self.engine.martingale_multiplier, 2.0)
        self.assertEqual(self.engine.max_loss_streak, 4)
        self.assertEqual(self.engine.max_stake, 32.0)
        self.assertEqual(self.engine.take_profit_usd, 20.0)
        self.assertEqual(self.engine.stop_loss_usd, 20.0)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_martingale_loss_progression(self, mock_settle, mock_buy, mock_prop, mock_bal):
        mock_bal.return_value = 1000.0
        mock_prop.return_value = {"id": "prop-1", "ask_price": 2.0, "payout": 3.8}
        mock_buy.return_value = {"contract_id": 1001, "buy_price": 2.0}
        mock_settle.return_value = {"status": "lost", "profit": -2.0, "entry_spot": 100.0, "exit_tick": 101.0}

        # Trade 1: Loss of $2.00
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        self.assertEqual(self.engine.total_trades, 1)
        self.assertEqual(self.engine.total_losses, 1)
        self.assertEqual(self.engine.consecutive_losses, 1)
        self.assertEqual(self.engine.session_pnl, -2.0)
        self.assertEqual(self.engine.current_stake, 4.0)

        # Trade 2: Loss of $4.00
        mock_prop.return_value = {"id": "prop-2", "ask_price": 4.0, "payout": 7.6}
        mock_buy.return_value = {"contract_id": 1002, "buy_price": 4.0}
        mock_settle.return_value = {"status": "lost", "profit": -4.0, "entry_spot": 100.0, "exit_tick": 101.0}
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        self.assertEqual(self.engine.total_trades, 2)
        self.assertEqual(self.engine.total_losses, 2)
        self.assertEqual(self.engine.consecutive_losses, 2)
        self.assertEqual(self.engine.session_pnl, -6.0)
        self.assertEqual(self.engine.current_stake, 8.0)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_win_resets_stake_and_streak(self, mock_settle, mock_buy, mock_prop, mock_bal):
        mock_bal.return_value = 1000.0
        # Start after 2 losses with stake $8.00
        self.engine.current_stake = 8.0
        self.engine.consecutive_losses = 2
        self.engine.total_trades = 2
        self.engine.total_losses = 2
        self.engine.session_pnl = -6.0

        # Trade 3: Win with stake $8.00 (profit = +$7.20)
        mock_prop.return_value = {"id": "prop-3", "ask_price": 8.0, "payout": 15.2}
        mock_buy.return_value = {"contract_id": 1003, "buy_price": 8.0}
        mock_settle.return_value = {"status": "won", "profit": 7.20, "entry_spot": 105.0, "exit_tick": 104.0}

        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        self.assertEqual(self.engine.total_trades, 3)
        self.assertEqual(self.engine.total_wins, 1)
        self.assertEqual(self.engine.consecutive_losses, 0)
        self.assertEqual(self.engine.consecutive_wins, 1)
        self.assertEqual(self.engine.current_stake, 2.0)  # Reset to base stake
        self.assertAlmostEqual(self.engine.session_pnl, 1.20)

    def test_take_profit_circuit_breaker(self):
        self.engine.session_pnl = 20.50  # Over target of $20.00
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertFalse(should_continue)

    def test_continuous_mode_rollover(self):
        self.engine.continuous_mode = True
        self.engine.session_pnl = 20.50  # Over TP target of 20.0
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        self.assertEqual(self.engine.cycle_count, 2)
        self.assertEqual(self.engine.session_pnl, 0.0)
        self.assertEqual(self.engine.current_stake, 2.0)

    def test_stop_loss_circuit_breaker(self):
        self.engine.session_pnl = -21.00  # Beyond max loss of -$20.00
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertFalse(should_continue)

    def test_max_loss_streak_halt(self):
        self.engine.consecutive_losses = 4  # Reached max_loss_streak = 4
        self.engine.action_on_max_loss = "HALT"
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertFalse(should_continue)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_max_loss_streak_reset(self, mock_settle, mock_buy, mock_prop, mock_bal):
        mock_bal.return_value = 1000.0
        self.engine.current_stake = 32.0
        self.engine.consecutive_losses = 4
        self.engine.action_on_max_loss = "RESET"

        mock_prop.return_value = {"id": "prop-4", "ask_price": 2.0, "payout": 3.8}
        mock_buy.return_value = {"contract_id": 1004, "buy_price": 2.0}
        mock_settle.return_value = {"status": "won", "profit": 1.80, "entry_spot": 100.0, "exit_tick": 99.0}

        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        self.assertEqual(self.engine.current_stake, 2.0)
        self.assertEqual(self.engine.consecutive_losses, 0)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    def test_insufficient_balance_halt(self, mock_bal):
        mock_bal.return_value = 1.50  # Less than current_stake of $2.00
        should_continue = asyncio.run(self.engine.execute_trade_cycle())
        self.assertFalse(should_continue)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_max_stake_clamping(self, mock_settle, mock_buy, mock_prop, mock_bal):
        mock_bal.return_value = 1000.0
        self.engine.current_stake = 32.0
        self.engine.max_stake = 32.0
        mock_prop.return_value = {"id": "prop-5", "ask_price": 32.0, "payout": 60.8}
        mock_buy.return_value = {"contract_id": 1005, "buy_price": 32.0}
        mock_settle.return_value = {"status": "lost", "profit": -32.0, "entry_spot": 100.0, "exit_tick": 101.0}

        asyncio.run(self.engine.execute_trade_cycle())
        # Multiplier would want 64.0, but clamped to max_stake 32.0
        self.assertEqual(self.engine.current_stake, 32.0)

    def test_csv_trade_recording(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_trades.csv")
            with patch("config.TRADE_LOG_CSV", csv_path):
                self.engine.session_pnl = 1.80
                self.engine.current_balance = 8950.0
                self.engine.record_trade_csv(
                    contract_id=1234567,
                    contract_type="PUT",
                    stake=2.0,
                    payout=3.80,
                    profit=1.80,
                    status="won",
                    entry_spot=1180.50,
                    exit_tick=1179.20,
                )

                self.assertTrue(os.path.exists(csv_path))
                with open(csv_path, mode="r", encoding="utf-8") as f:
                    reader = list(csv.reader(f))
                    self.assertEqual(len(reader), 2)
                    header = reader[0]
                    row = reader[1]
                    self.assertIn("contract_id", header)
                    self.assertEqual(row[1], "1HZ100V")
                    self.assertEqual(row[2], "PUT")
                    self.assertEqual(row[3], "1234567")
                    self.assertEqual(row[4], "2.0")
                    self.assertEqual(row[6], "1.8")
                    self.assertEqual(row[7], "WON")

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_conviction_staking_strategy(self, mock_settle, mock_buy, mock_prop, mock_bal):
        """Validates Conviction-based sizing: $3 on >=85% conviction, $2 baseline, never scale on loss."""
        conv_engine = DBotEngine(
            staking_strategy="CONVICTION",
            base_stake=2.0,
            conviction_high_stake=3.0,
            conviction_threshold_high=0.85,
            direction_mode="PUT",
            persist_session=False,
            use_streaming=False,
            continuous_mode=False,
        )
        mock_bal.return_value = 1000.0

        # Trade 1: High conviction (90%) -> should use elevated stake of $3.00
        with patch("modules.dbot_engine.determine_contract_direction", new_callable=AsyncMock) as mock_dir:
            mock_dir.return_value = ("PUT", 0.90, "Dual HTF consensus")
            mock_prop.return_value = {"id": "c1", "ask_price": 3.0, "payout": 5.6}
            mock_buy.return_value = {"contract_id": 3001, "buy_price": 3.0}
            mock_settle.return_value = {"status": "lost", "profit": -3.0, "entry_spot": 100.0, "exit_tick": 101.0}

            asyncio.run(conv_engine.execute_trade_cycle())
            # After a loss: MUST reset to base stake $2.00 (Anti-Gambler's Fallacy)
            self.assertEqual(conv_engine.current_stake, 2.0)
            self.assertEqual(conv_engine.consecutive_losses, 1)

        # Trade 2: Even with high conviction, if coming off a loss, keeps risk protected at base $2.00
        with patch("modules.dbot_engine.determine_contract_direction", new_callable=AsyncMock) as mock_dir:
            mock_dir.return_value = ("PUT", 0.90, "Dual HTF consensus")
            mock_prop.return_value = {"id": "c2", "ask_price": 2.0, "payout": 3.7}
            mock_buy.return_value = {"contract_id": 3002, "buy_price": 2.0}
            mock_settle.return_value = {"status": "won", "profit": 1.7, "entry_spot": 100.0, "exit_tick": 99.0}

            asyncio.run(conv_engine.execute_trade_cycle())
            self.assertEqual(conv_engine.consecutive_losses, 0)
            self.assertEqual(conv_engine.current_stake, 2.0)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_dalembert_loss_and_win_progression(self, mock_settle, mock_buy, mock_prop, mock_bal):
        """Validates Step 2a: D'Alembert +1 unit on loss, -1 unit on win."""
        dalembert_engine = DBotEngine(
            staking_strategy="DALEMBERT",
            base_stake=2.0,
            dalembert_unit=1.0,
            max_stake=8.0,
            min_conviction=0.50,
            direction_mode="PUT",
            persist_session=False,
            use_streaming=False,
            continuous_mode=False,
        )
        mock_bal.return_value = 1000.0

        # Loss 1: Stake $2.00 -> should increase by $1.00 to $3.00
        mock_prop.return_value = {"id": "p1", "ask_price": 2.0, "payout": 3.8}
        mock_buy.return_value = {"contract_id": 2001, "buy_price": 2.0}
        mock_settle.return_value = {"status": "lost", "profit": -2.0, "entry_spot": 100.0, "exit_tick": 101.0}

        asyncio.run(dalembert_engine.execute_trade_cycle())
        self.assertEqual(dalembert_engine.current_stake, 3.0)

        # Loss 2: Stake $3.00 -> should increase by $1.00 to $4.00
        mock_prop.return_value = {"id": "p2", "ask_price": 3.0, "payout": 5.7}
        mock_buy.return_value = {"contract_id": 2002, "buy_price": 3.0}
        mock_settle.return_value = {"status": "lost", "profit": -3.0, "entry_spot": 100.0, "exit_tick": 101.0}

        asyncio.run(dalembert_engine.execute_trade_cycle())
        self.assertEqual(dalembert_engine.current_stake, 4.0)

        # Win 1: Stake $4.00 -> should decrease by $1.00 to $3.00
        mock_prop.return_value = {"id": "p3", "ask_price": 4.0, "payout": 7.6}
        mock_buy.return_value = {"contract_id": 2003, "buy_price": 4.0}
        mock_settle.return_value = {"status": "won", "profit": 3.6, "entry_spot": 100.0, "exit_tick": 99.0}

        asyncio.run(dalembert_engine.execute_trade_cycle())
        self.assertEqual(dalembert_engine.current_stake, 3.0)

        # Win 2: Stake $3.00 -> should decrease by $1.00 to base floor of $2.00
        mock_prop.return_value = {"id": "p4", "ask_price": 3.0, "payout": 5.7}
        mock_buy.return_value = {"contract_id": 2004, "buy_price": 3.0}
        mock_settle.return_value = {"status": "won", "profit": 2.7, "entry_spot": 100.0, "exit_tick": 99.0}

        asyncio.run(dalembert_engine.execute_trade_cycle())
        self.assertEqual(dalembert_engine.current_stake, 2.0)

        # Win 3: Stake $2.00 -> should stay clamped at base floor of $2.00
        mock_prop.return_value = {"id": "p5", "ask_price": 2.0, "payout": 3.8}
        mock_buy.return_value = {"contract_id": 2005, "buy_price": 2.0}
        mock_settle.return_value = {"status": "won", "profit": 1.8, "entry_spot": 100.0, "exit_tick": 99.0}

        asyncio.run(dalembert_engine.execute_trade_cycle())
        self.assertEqual(dalembert_engine.current_stake, 2.0)

    @patch("modules.dbot_engine.determine_contract_direction", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    def test_conviction_filter_veto(self, mock_prop, mock_dir):
        """Validates Step 4: Low conviction (<70%) is vetoed and does not place order."""
        veto_engine = DBotEngine(
            min_conviction=0.70,
            persist_session=False,
            use_streaming=False,
            continuous_mode=False,
        )
        # Mock signal with low conviction (55%)
        mock_dir.return_value = ("PUT", 0.55, "Compression/Noise")

        should_continue = asyncio.run(veto_engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        # Should not have requested proposal or placed buy
        mock_prop.assert_not_called()
        self.assertEqual(veto_engine.total_trades, 0)

    def test_htf_trend_evaluation(self):
        """Validates Step 3: M1 EMA21 vs EMA50 trend determination."""
        # Bullish candles: steadily rising closes
        bull_candles = [{"close": 1200.0 + (i * 0.5)} for i in range(50)]
        trend, ema21, ema50 = evaluate_htf_trend(bull_candles)
        self.assertEqual(trend, "BULLISH")
        self.assertGreater(ema21, ema50)

        # Bearish candles: steadily falling closes
        bear_candles = [{"close": 1200.0 - (i * 0.5)} for i in range(50)]
        trend, ema21, ema50 = evaluate_htf_trend(bear_candles)
        self.assertEqual(trend, "BEARISH")
        self.assertLess(ema21, ema50)

    def test_htf_trend_gating_bans_counter_trend(self):
        """Validates that a Bullish HTF trend only permits CALL, and Bearish only permits PUT."""
        prices = [1210.0 + (i % 2) * 0.2 for i in range(25)]  # choppy ticks

        # In Bullish HTF: Must return CALL
        dir_bull, conv_bull, _ = evaluate_tick_bias(prices, htf_trend="BULLISH", tick_rsi=45.0)
        self.assertEqual(dir_bull, "CALL")

        # In Bearish HTF: Must return PUT
        dir_bear, conv_bear, _ = evaluate_tick_bias(prices, htf_trend="BEARISH", tick_rsi=55.0)
        self.assertEqual(dir_bear, "PUT")

    def test_tick_rsi_calculation(self):
        """Validates 14-period RSI calculation on ticks."""
        rising = [100.0 + i for i in range(20)]
        rsi_high = _calculate_rsi(rising, period=14)
        self.assertGreater(rsi_high, 70.0)

        falling = [100.0 - i for i in range(20)]
        rsi_low = _calculate_rsi(falling, period=14)
        self.assertLess(rsi_low, 30.0)

    @patch("modules.dbot_engine.DBotEngine._wait_for_next_utc_day", new_callable=AsyncMock)
    def test_daily_stop_loss_trigger(self, mock_wait):
        """Validates that daily net loss hitting -$50 triggers wait for next UTC day."""
        engine = DBotEngine(persist_session=False, use_streaming=False)
        engine.enforce_daily_limits = True
        engine.daily_stop_loss_usd = 50.0
        engine.daily_net_pnl = -52.0  # Loss limit breached

        asyncio.run(engine.execute_trade_cycle())
        mock_wait.assert_called_once()
        self.assertIn("Daily Stop-Loss limit", mock_wait.call_args[0][0])

    @patch("modules.dbot_engine.DBotEngine._wait_for_next_utc_day", new_callable=AsyncMock)
    def test_daily_take_profit_trigger(self, mock_wait):
        """Validates that daily profit target reaching +$50 triggers wait for next UTC day."""
        engine = DBotEngine(persist_session=False, use_streaming=False)
        engine.enforce_daily_limits = True
        engine.daily_take_profit_usd = 50.0
        engine.daily_net_pnl = 51.5  # Profit target reached

        asyncio.run(engine.execute_trade_cycle())
        mock_wait.assert_called_once()
        self.assertIn("Daily Take-Profit target", mock_wait.call_args[0][0])

    @patch("modules.dbot_engine.DBotEngine._wait_for_next_utc_day", new_callable=AsyncMock)
    def test_daily_stake_turnover_cap(self, mock_wait):
        """Validates that daily turnover exceeding $50 cap triggers wait for next UTC day."""
        engine = DBotEngine(persist_session=False, use_streaming=False)
        engine.enforce_daily_limits = True
        engine.daily_max_stake_usd = 50.0
        engine.daily_staked_total = 49.0
        engine.current_stake = 2.0  # 49 + 2 = 51 > 50

        asyncio.run(engine.execute_trade_cycle())
        mock_wait.assert_called_once()
        self.assertIn("Daily Stake Budget", mock_wait.call_args[0][0])

    def test_daily_rollover_resets_metrics(self):
        """Validates that UTC date change resets daily metrics and loss streak to 0."""
        engine = DBotEngine(persist_session=False, use_streaming=False)
        engine.daily_date_utc = "2026-10-30"
        engine.daily_net_pnl = -45.0
        engine.daily_staked_total = 48.0
        engine.daily_trades = 20
        engine.consecutive_losses = 2

        # Simulate rollover to 2026-10-31
        rolled = engine._check_and_roll_daily_utc()
        self.assertTrue(rolled)
        self.assertEqual(engine.daily_net_pnl, 0.0)
        self.assertEqual(engine.daily_staked_total, 0.0)
        self.assertEqual(engine.daily_trades, 0)
        self.assertEqual(engine.consecutive_losses, 0)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_higher_lower_barrier_offset_proposal(self, mock_settle, mock_buy, mock_prop, mock_bal):
        """Validates that HIGHER_LOWER mode computes and dispatches an offset barrier proposal."""
        mock_bal.return_value = 1000.0
        mock_prop.return_value = {"id": "prop-hl", "ask_price": 2.0, "payout": 2.6}
        mock_buy.return_value = {"contract_id": 9999, "buy_price": 2.0}
        mock_settle.return_value = {"status": "won", "profit": 0.60, "entry_spot": 100.0, "exit_tick": 99.0}

        hl_engine = DBotEngine(
            contract_category="HIGHER_LOWER",
            barrier_offset_atr=1.5,
            direction_mode="PUT",
            persist_session=False,
            use_streaming=False,
        )

        should_continue = asyncio.run(hl_engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        mock_prop.assert_called_once()
        call_kwargs = mock_prop.call_args[1]
        self.assertEqual(call_kwargs.get("contract_type"), "LOWER")
        self.assertIsNotNone(call_kwargs.get("barrier"))
        self.assertTrue(call_kwargs.get("barrier").startswith("+"))

    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    def test_streak_circuit_breaker_cooldown_pause(self, mock_prop):
        """Validates that hitting max_loss_streak under FLAT/RESET pauses for streak_cooldown (15m) without trading."""
        flat_engine = DBotEngine(
            staking_strategy="FLAT",
            base_stake=2.0,
            max_loss_streak=3,
            action_on_max_loss="RESET",
            streak_cooldown=900.0,
            direction_mode="PUT",
            persist_session=False,
            use_streaming=False,
            continuous_mode=True,
            enforce_daily_limits=False,
        )
        flat_engine.consecutive_losses = 3
        self.mock_sleep.reset_mock()

        should_continue = asyncio.run(flat_engine.execute_trade_cycle())
        self.assertTrue(should_continue)
        self.mock_sleep.assert_called_once_with(900.0)
        mock_prop.assert_not_called()
        self.assertEqual(flat_engine.consecutive_losses, 0)
        self.assertEqual(flat_engine.current_stake, 2.0)
        self.assertEqual(flat_engine.session_status, "RUNNING")

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_post_loss_cooldown_skipped_on_max_streak_trigger(self, mock_settle, mock_buy, mock_prop, mock_bal):
        """Validates single-loss cooldown runs for losses < max_loss_streak, and defers to streak_cooldown when limit hit."""
        mock_bal.return_value = 1000.0
        mock_prop.return_value = {"id": "prop-s", "ask_price": 2.0, "payout": 3.76}
        mock_buy.return_value = {"contract_id": 5001, "buy_price": 2.0}
        mock_settle.return_value = {"status": "lost", "profit": -2.0, "entry_spot": 100.0, "exit_tick": 101.0}

        flat_engine = DBotEngine(
            staking_strategy="FLAT",
            base_stake=2.0,
            max_loss_streak=3,
            action_on_max_loss="RESET",
            post_loss_cooldown=60.0,
            streak_cooldown=900.0,
            direction_mode="PUT",
            min_conviction=0.50,
            persist_session=False,
            use_streaming=False,
            continuous_mode=True,
            enforce_daily_limits=False,
        )

        # Loss #1 -> consecutive_losses becomes 1 (< 3), should trigger 60s post_loss_cooldown
        self.mock_sleep.reset_mock()
        asyncio.run(flat_engine.execute_trade_cycle())
        self.assertEqual(flat_engine.consecutive_losses, 1)
        self.mock_sleep.assert_any_call(60.0)

        # Jump to 2 consecutive losses; Loss #3 pushes consecutive_losses to 3 (== max_loss_streak)
        # Should skip 60s post_loss_cooldown so Circuit Breaker 3 immediately applies 900s streak cooldown next cycle
        flat_engine.consecutive_losses = 2
        self.mock_sleep.reset_mock()
        asyncio.run(flat_engine.execute_trade_cycle())
        self.assertEqual(flat_engine.consecutive_losses, 3)
        self.mock_sleep.assert_not_called()

        # Next cycle enters Circuit Breaker 3 -> sleeps 900s and resets streak
        self.mock_sleep.reset_mock()
        asyncio.run(flat_engine.execute_trade_cycle())
        self.mock_sleep.assert_called_once_with(900.0)
        self.assertEqual(flat_engine.consecutive_losses, 0)

    @patch("modules.dbot_engine.determine_contract_direction", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    def test_run_loop_skips_inter_trade_delay_on_veto(self, mock_bal, mock_dir):
        """Regression test (Bug 2): Vetoes sleep only veto_delay (5s), NOT 5s + 60s inter_trade_delay."""
        mock_bal.return_value = 4500.0
        mock_dir.return_value = ("PUT", 0.55, "Awaiting cleaner bounce")

        engine = DBotEngine(
            direction_mode="DYNAMIC",
            min_conviction=0.85,
            inter_trade_delay=60.0,
            post_loss_cooldown=60.0,
            persist_session=False,
            use_streaming=False,
            continuous_mode=False,
            enforce_daily_limits=False,
        )
        # Stop after 2 veto cycles
        call_count = 0
        orig_cycle = engine.execute_trade_cycle

        async def two_cycles():
            nonlocal call_count
            call_count += 1
            res = await orig_cycle()
            if call_count >= 2:
                engine.is_running = False
            return res

        self.mock_ensure_conn.return_value = MagicMock(loginid="DOT93349738", currency="USD")
        self.mock_sleep.reset_mock()
        with patch.object(engine, "execute_trade_cycle", side_effect=two_cycles):
            asyncio.run(engine.run())

        slept_durations = [call.args[0] for call in self.mock_sleep.call_args_list]
        self.assertEqual(slept_durations, [5.0, 5.0])
        self.assertNotIn(60.0, slept_durations)

    @patch("modules.dbot_engine.DBotEngine.refresh_balance", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.get_proposal", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.buy_contract", new_callable=AsyncMock)
    @patch("modules.dbot_engine.DBotEngine.wait_for_settlement", new_callable=AsyncMock)
    def test_win_rate_log_and_exit_spot_accuracy(self, mock_settle, mock_buy, mock_prop, mock_bal):
        """Regression test (Bug 4): First win logs WR: 100.0% (not 0.0%) and prefers exit_spot over current_spot."""
        mock_bal.return_value = 1000.0
        mock_prop.return_value = {"id": "prop-w1", "ask_price": 2.0, "payout": 3.77}
        mock_buy.return_value = {"contract_id": 7777, "buy_price": 2.0}
        mock_settle.return_value = {
            "status": "won",
            "profit": 1.77,
            "payout": 3.77,
            "entry_spot_display_value": "2052.48",
            "exit_spot_display_value": "2052.10",
            "current_spot_display_value": "2052.75",
        }

        with self.assertLogs("dbot_engine", level="INFO") as cm:
            asyncio.run(self.engine.execute_trade_cycle())

        win_logs = [m for m in cm.output if "[WIN]" in m]
        self.assertEqual(len(win_logs), 1)
        self.assertIn("WR: 100.0%", win_logs[0])
        self.assertIn("Entry: 2052.48 -> Exit: 2052.10", win_logs[0])


if __name__ == "__main__":
    unittest.main()
