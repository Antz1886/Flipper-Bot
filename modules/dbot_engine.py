"""
modules/dbot_engine.py — Institutional Deriv Bot (DBot) Execution Engine
Quant Upgrade:
  - Dynamic Direction Edge: Real-time tick momentum & micro-trend evaluation (PUT vs CALL)
  - Real-Time WebSocket Streaming: Event-driven settlement tracking (zero polling lag)
  - Atomic Session Persistence: Resilient state across reboots (P&L, streaks, Martingale tier)
  - Institutional Circuit Breakers: Take profit, stop loss, max loss streak, balance pre-check
"""

import asyncio
import csv
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

import config
from modules import connector
from modules.direction_engine import determine_contract_direction
from modules.session_state import SessionStateManager
from modules.ai_trade_filter import get_ai_trade_filter
from modules.email_notifier import get_email_notifier

log = logging.getLogger("dbot_engine")


class DBotEngine:
    def __init__(
        self,
        symbol: str = getattr(config, "DBOT_SYMBOL", "1HZ100V"),
        direction_mode: str = getattr(config, "DBOT_DIRECTION_MODE", "DYNAMIC"),
        contract_type: str = getattr(config, "DBOT_CONTRACT_TYPE", "PUT"),
        duration: int = getattr(config, "DBOT_DURATION", 5),
        duration_unit: str = getattr(config, "DBOT_DURATION_UNIT", "t"),
        staking_strategy: str = getattr(config, "DBOT_STAKING_STRATEGY", "FLAT"),
        base_stake: float = getattr(config, "DBOT_BASE_STAKE", 2.0),
        dalembert_unit: float = getattr(config, "DBOT_DALEMBERT_UNIT", 1.0),
        martingale_multiplier: float = getattr(config, "DBOT_MARTINGALE_MULTIPLIER", 2.0),
        max_loss_streak: int = getattr(config, "DBOT_MAX_LOSS_STREAK", 3),
        action_on_max_loss: str = getattr(config, "DBOT_ACTION_ON_MAX_LOSS", "RESET"),
        max_stake: float = getattr(config, "DBOT_MAX_STAKE", 5.0),
        take_profit_usd: float = getattr(config, "DBOT_TAKE_PROFIT_USD", 30.0),
        stop_loss_usd: float = getattr(config, "DBOT_STOP_LOSS_USD", 30.0),
        inter_trade_delay: float = getattr(config, "DBOT_INTER_TRADE_DELAY_S", 45.0),
        post_loss_cooldown: float = getattr(config, "DBOT_POST_LOSS_COOLDOWN_S", 60.0),
        streak_cooldown: float = getattr(config, "DBOT_STREAK_COOLDOWN_S", 900.0),
        min_conviction: float = getattr(config, "DBOT_MIN_CONVICTION", 0.82),
        conviction_high_stake: float = getattr(config, "DBOT_CONVICTION_HIGH_STAKE", 3.0),
        conviction_threshold_high: float = getattr(config, "DBOT_CONVICTION_THRESHOLD_HIGH", 0.90),
        persist_session: bool = getattr(config, "DBOT_PERSIST_SESSION", True),
        use_streaming: bool = getattr(config, "DBOT_USE_STREAMING", True),
        continuous_mode: bool = getattr(config, "DBOT_CONTINUOUS_MODE", True),
        enforce_daily_limits: bool = getattr(config, "DBOT_ENFORCE_DAILY_LIMITS", False),
        daily_max_stake_usd: float = getattr(config, "DBOT_DAILY_MAX_STAKE_USD", 0.0),
        daily_stop_loss_usd: float = getattr(config, "DBOT_DAILY_STOP_LOSS_USD", 0.0),
        daily_take_profit_usd: float = getattr(config, "DBOT_DAILY_TAKE_PROFIT_USD", 0.0),
        contract_category: str = getattr(config, "DBOT_CONTRACT_CATEGORY", "RISE_FALL"),
        barrier_offset_atr: float = getattr(config, "DBOT_BARRIER_OFFSET_ATR", 1.5),
        adaptive_duration: bool = getattr(config, "DBOT_ADAPTIVE_DURATION", True),
        htf_duration: int = getattr(config, "DBOT_HTF_DURATION", 30),
    ):
        self.symbol = symbol
        self.direction_mode = direction_mode.upper()
        self.contract_type = contract_type.upper()
        self.contract_category = contract_category.upper()
        self.barrier_offset_atr = float(barrier_offset_atr)
        self.adaptive_duration = bool(adaptive_duration)
        self.htf_duration = int(htf_duration)
        self.duration = duration
        self.duration_unit = duration_unit
        self.staking_strategy = staking_strategy.upper()
        self.base_stake = float(base_stake)
        self.conviction_high_stake = float(conviction_high_stake)
        self.conviction_threshold_high = float(conviction_threshold_high)
        self.dalembert_unit = float(dalembert_unit)
        self.martingale_multiplier = float(martingale_multiplier)
        self.max_loss_streak = int(max_loss_streak)
        self.action_on_max_loss = action_on_max_loss.upper()
        self.max_stake = float(max_stake)
        self.take_profit_usd = float(take_profit_usd)
        self.stop_loss_usd = float(stop_loss_usd)
        self.inter_trade_delay = float(inter_trade_delay)
        self.post_loss_cooldown = float(post_loss_cooldown)
        self.streak_cooldown = float(streak_cooldown)
        self.min_conviction = float(min_conviction)
        self.persist_session = persist_session
        self.use_streaming = use_streaming
        self.continuous_mode = continuous_mode
        self.ai_filter = get_ai_trade_filter()
        self.cycle_count: int = 1

        # Institutional Daily Risk Governor (Optional Daily Cap; Disabled by Default for Unlimited Trading)
        self.enforce_daily_limits: bool = bool(enforce_daily_limits)
        self.daily_max_stake_usd: float = float(daily_max_stake_usd)
        self.daily_stop_loss_usd: float = float(daily_stop_loss_usd)
        self.daily_take_profit_usd: float = float(daily_take_profit_usd)

        # Intraday Tracking
        self.daily_date_utc: str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.daily_net_pnl: float = 0.0
        self.daily_staked_total: float = 0.0
        self.daily_trades: int = 0
        self.daily_wins: int = 0
        self.daily_losses: int = 0

        self.session_id: str = uuid.uuid4().hex[:12]
        self.current_stake: float = self.base_stake
        self.consecutive_losses: int = 0
        self.consecutive_wins: int = 0
        self.total_trades: int = 0
        self.total_wins: int = 0
        self.total_losses: int = 0
        self.session_pnl: float = 0.0
        self.session_status: str = "RUNNING"

        self.start_balance: float | None = None
        self.current_balance: float | None = None
        self.is_running: bool = False
        self._last_cycle_traded: bool = False
        self._last_cycle_slept_cooldown: bool = False
        self._last_veto_log_ts: float = 0.0
        self._last_veto_key: str = ""
        self.notifier = get_email_notifier()
        self._bg_tasks: set = set()

        self.state_mgr = SessionStateManager()
        reset_requested = (
            "--reset-session" in sys.argv
            or os.getenv("DBOT_RESET_SESSION", "false").lower() == "true"
        )
        if reset_requested:
            log.info("🔄 [SESSION RESET] Reset requested by user. Starting fresh session.")
            self.state_mgr.clear()
        elif self.persist_session:
            self._restore_persisted_state()

    def _restore_persisted_state(self):
        """Restore active session metrics from disk if available."""
        saved = self.state_mgr.load_active_session()
        if saved:
            self.session_id = saved.get("session_id", self.session_id)
            self.total_trades = saved.get("total_trades", 0)
            self.total_wins = saved.get("total_wins", 0)
            self.total_losses = saved.get("total_losses", 0)
            self.consecutive_wins = saved.get("consecutive_wins", 0)
            self.consecutive_losses = saved.get("consecutive_losses", 0)
            self.current_stake = float(saved.get("current_stake", self.base_stake))
            self.session_pnl = float(saved.get("session_pnl", 0.0))
            self.session_status = saved.get("status", "RUNNING")

            today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            saved_date = saved.get("date_utc")
            if saved_date == today_utc:
                self.daily_date_utc = saved_date
                self.daily_net_pnl = float(saved.get("daily_net_pnl", 0.0))
                self.daily_staked_total = float(saved.get("daily_staked_total", 0.0))
                self.daily_trades = int(saved.get("daily_trades", 0))
                self.daily_wins = int(saved.get("daily_wins", 0))
                self.daily_losses = int(saved.get("daily_losses", 0))
            else:
                self._reset_daily_metrics(today_utc, notify=False)

    def _spawn_bg(self, coro):
        """Fire-and-forget a background coroutine (keeps a strong ref so it isn't GC'd mid-flight)."""
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()
            return None
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _engine_snapshot(self) -> dict:
        return {
            "session_pnl": self.session_pnl,
            "consecutive_losses": self.consecutive_losses,
            "total_wins": self.total_wins,
            "total_losses": self.total_losses,
            "daily_net_pnl": self.daily_net_pnl,
            "daily_trades": self.daily_trades,
        }

    async def _send_daily_report(self, date_utc: str, snapshot: dict):
        try:
            api = await self._ensure_connection()
            await self.notifier.send_daily_report(api, date_utc, engine_snapshot=snapshot)
        except Exception as e:
            log.error(f"📧 Daily report task failed for {date_utc}: {e}")

    def _alert(self, key: str, subject: str, body: str, throttle_s: float = 1800.0):
        if self.notifier.enabled:
            self._spawn_bg(self.notifier.send_alert(key, subject, body, throttle_s=throttle_s))

    def _reset_daily_metrics(self, new_date_utc: str, notify: bool = True):
        """Reset intraday metrics and loss streak when UTC calendar day rolls over midnight."""
        log.info(f"🌅 [DAILY ROLLOVER] Resetting daily metrics and loss streak for fresh UTC day: {new_date_utc}")
        prev_date = self.daily_date_utc
        if notify and self.notifier.enabled and prev_date and prev_date != new_date_utc:
            self._spawn_bg(self._send_daily_report(prev_date, self._engine_snapshot()))
        self.daily_date_utc = new_date_utc
        self.daily_net_pnl = 0.0
        self.daily_staked_total = 0.0
        self.daily_trades = 0
        self.daily_wins = 0
        self.daily_losses = 0
        self.consecutive_losses = 0

    def _check_and_roll_daily_utc(self) -> bool:
        """Check if UTC date has changed and reset metrics if rolled over."""
        current_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if current_utc != self.daily_date_utc:
            self._reset_daily_metrics(current_utc)
            return True
        return False

    async def _wait_for_next_utc_day(self, reason: str):
        """Wait until 00:00 UTC rollover when daily limits are triggered."""
        log.warning("=" * 80)
        log.warning(f"🛑 [DAILY LIMIT REACHED] {reason}")
        log.warning(
            f"   Daily Net P&L: ${self.daily_net_pnl:+.2f} | Total Staked: ${self.daily_staked_total:.2f} "
            f"({self.daily_wins}W/{self.daily_losses}L in {self.daily_trades} trades)"
        )
        log.warning("   Trading halted until 00:00 UTC to protect capital.")
        log.warning("=" * 80)
        self._save_current_state(status="DAILY_LIMIT_HALT")
        self._alert(
            f"daily_limit_{self.daily_date_utc}",
            f"Daily limit reached — trading halted until 00:00 UTC",
            f"{reason}\n\nDaily Net P&L: ${self.daily_net_pnl:+.2f}\n"
            f"Staked today: ${self.daily_staked_total:.2f}\n"
            f"Record: {self.daily_wins}W / {self.daily_losses}L in {self.daily_trades} trades\n"
            f"Balance: ${self.current_balance or 0.0:,.2f}",
            throttle_s=86400.0,
        )

        while self.is_running:
            current_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if current_utc != self.daily_date_utc:
                log.info(f"🌅 New UTC day ({current_utc}) detected! Re-opening trading.")
                self._reset_daily_metrics(current_utc)
                self.session_pnl = 0.0
                self.current_stake = self.base_stake
                self.consecutive_losses = 0
                self._save_current_state(status="RUNNING")
                break
            await asyncio.sleep(20.0)

    def _save_current_state(self, status: str = "RUNNING"):
        """Save active state to disk."""
        self.session_status = status
        if self.persist_session:
            self.state_mgr.save_session(
                session_id=self.session_id,
                total_trades=self.total_trades,
                total_wins=self.total_wins,
                total_losses=self.total_losses,
                consecutive_wins=self.consecutive_wins,
                consecutive_losses=self.consecutive_losses,
                current_stake=self.current_stake,
                session_pnl=self.session_pnl,
                status=status,
                daily_net_pnl=self.daily_net_pnl,
                daily_staked_total=self.daily_staked_total,
                daily_trades=self.daily_trades,
                daily_wins=self.daily_wins,
                daily_losses=self.daily_losses,
                daily_date_utc=self.daily_date_utc,
            )

    def log_header(self):
        """Print institutional launch banner for Deriv Bot Mode."""
        log.info("=" * 80)
        log.info("   INSTITUTIONAL DERIV BOT (DBOT) ENGINE — QUANT EDITION")
        log.info("=" * 80)
        log.info(f"   Asset Symbol        : {self.symbol}")
        log.info(f"   Direction Mode      : {self.direction_mode} (Dynamic Tick Momentum + HTF M1 Filter)")
        log.info(f"   Default Contract    : {self.contract_type} ({'Fall' if self.contract_type == 'PUT' else 'Rise'})")
        log.info(f"   Contract Category   : {self.contract_category} ({'High Win-Rate Barrier Offset (>=74%)' if self.contract_category == 'HIGHER_LOWER' else 'Standard Binary (Rise/Fall: ~95% payout, P_be=51.3%)'})")
        if self.contract_category == "HIGHER_LOWER":
            log.info(f"   Barrier Offset ATR  : {self.barrier_offset_atr:.1f}x ATR (Statistical Clearance Buffer)")
        log.info(f"   Duration            : {self.duration} {self.duration_unit} (ticks/seconds)")
        log.info(f"   Adaptive Duration   : {'Active (' + str(self.htf_duration) + 's on HTF setups)' if self.adaptive_duration else 'Disabled'}")
        log.info(f"   Hurst Regime Filter : {'Active (H > ' + str(getattr(config, 'DBOT_HURST_TREND_THRESHOLD', 0.52)) + ')' if getattr(config, 'DBOT_USE_HURST_FILTER', True) else 'Disabled'}")
        log.info(f"   Tick Feed Watchdog  : Active (Auto-reconnect on stagnant buffer)")
        log.info(f"   Staking Strategy    : {self.staking_strategy}")
        log.info(f"   Base Stake          : ${self.base_stake:.2f} USD")
        if self.staking_strategy == "DALEMBERT":
            log.info(f"   D'Alembert Unit     : +${self.dalembert_unit:.2f} on loss / -${self.dalembert_unit:.2f} on win")
        elif self.staking_strategy == "MARTINGALE":
            log.info(f"   Martingale Ratio    : {self.martingale_multiplier:.1f}x (on loss)")
        log.info(f"   Max Stake Cap       : ${self.max_stake:.2f} USD")
        log.info(f"   Min Conviction Gate : {self.min_conviction*100:.0f}%")
        log.info(f"   Max Loss Streak     : {self.max_loss_streak} (Action: {self.action_on_max_loss}, Regime Cooldown: {self.streak_cooldown:.0f}s)")
        log.info(f"   Cycle Take Profit   : +${self.take_profit_usd:.2f} USD")
        log.info(f"   Cycle Stop Loss     : -${self.stop_loss_usd:.2f} USD")
        if self.enforce_daily_limits:
            log.info(f"   Daily Stake Cap     : ${self.daily_max_stake_usd:.2f} USD (Prevents Over-Trading Churn)")
            log.info(f"   Daily Stop Loss     : -${self.daily_stop_loss_usd:.2f} USD (Hard Daily Loss Ceiling)")
            log.info(f"   Daily Take Profit   : +${self.daily_take_profit_usd:.2f} USD (Daily Profit Locked)")
            log.info(f"   Daily Progress      : ${self.daily_net_pnl:+.2f} USD (${self.daily_staked_total:.2f} staked)")
        else:
            log.info("   Daily Limits        : Disabled (Unlimited Trading Active)")
        log.info(f"   Streaming Execution : {'Real-Time WebSocket' if self.use_streaming else 'Polling (0.8s)'}")
        log.info(f"   Session Persistence : {'Active (data/dbot_session.json)' if self.persist_session else 'Disabled'}")
        log.info(f"   Inter-Trade Delay   : {self.inter_trade_delay}s")
        log.info(f"   Execution Mode      : {'Continuous Testing (Auto-Roll Cycles)' if self.continuous_mode else 'Standard Session (Halts on Target)'}")
        log.info(f"   AI Gatekeeper       : {'Active (' + getattr(config, 'AI_FILTER_MODEL', 'gemini-2.5-flash') + ')' if getattr(config, 'AI_TRADE_FILTER_ENABLED', False) else 'Disabled'}")
        log.info(f"   Account Mode        : {'DEMO' if getattr(config, 'DEMO_MODE', True) else 'REAL'}")
        log.info("=" * 80)

    async def _ensure_connection(self):
        """Verify API is connected and authorized; reconnect if necessary with persistent retries."""
        for attempt in range(1, 10):
            api = connector.get_api()
            if api and api.is_active and api.authorized:
                return api
            log.warning(f"Deriv API session disconnected or unauthorized. Re-establishing connection (attempt {attempt}/10)...")
            success = await connector.ensure_connected()
            if not success:
                success = await connector.reconnect()
            if success:
                api = connector.get_api()
                if api and api.is_active and api.authorized:
                    return api
            await asyncio.sleep(min(attempt * 3.0, 30.0))
        raise ConnectionError("Failed to reconnect to Deriv WebSocket API after 10 attempts.")

    async def refresh_balance(self) -> float:
        """Fetch current balance from Deriv."""
        try:
            api = await self._ensure_connection()
            resp = await api.send({"balance": 1})
            bal = float(resp.get("balance", {}).get("balance", 0.0))
            self.current_balance = bal
            if self.start_balance is None:
                self.start_balance = bal
            return bal
        except Exception as e:
            log.warning(f"Failed to fetch balance: {e}")
            return self.current_balance or 0.0

    async def get_proposal(
        self,
        stake: float,
        contract_type: str,
        barrier: str | None = None,
        duration: int | None = None,
    ) -> dict | None:
        """Request price proposal for binary options / barrier offset contract."""
        api = await self._ensure_connection()
        symbol_key = "underlying_symbol" if getattr(api, "using_otp_ws", False) else "symbol"
        use_duration = duration if duration is not None else self.duration
        payload = {
            "proposal": 1,
            "amount": round(stake, 2),
            "basis": "stake",
            "contract_type": contract_type,
            "currency": api.currency or "USD",
            "duration": use_duration,
            "duration_unit": self.duration_unit,
            symbol_key: self.symbol,
        }
        if barrier:
            payload["barrier"] = barrier

        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                resp = await api.send(payload)
                prop = resp.get("proposal")
                if prop and "id" in prop:
                    return prop
                error = resp.get("error")
                if error:
                    log.error(f"Proposal error: {error.get('message', error)}")
                    return None
            except Exception as e:
                log.warning(f"Proposal request attempt {attempt} failed: {e}")
                await asyncio.sleep(config.RETRY_DELAY_S)
        return None

    async def buy_contract(self, proposal_id: str, ask_price: float) -> dict | None:
        """Purchase contract via proposal id."""
        api = await self._ensure_connection()
        payload = {
            "buy": proposal_id,
            "price": ask_price,
        }
        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                resp = await api.send(payload)
                buy_data = resp.get("buy")
                if buy_data and "contract_id" in buy_data:
                    return buy_data
                error = resp.get("error")
                if error:
                    log.error(f"Buy execution error: {error.get('message', error)}")
                    return None
            except Exception as e:
                log.warning(f"Buy request attempt {attempt} failed: {e}")
                await asyncio.sleep(config.RETRY_DELAY_S)
        return None

    async def wait_for_settlement(self, contract_id: int, timeout_s: float | None = None) -> dict | None:
        """
        Wait for contract settlement.
        Uses Real-Time WebSocket Streaming subscription for zero-lag notification,
        with seamless fallback to polling if subscription stream drops.
        """
        if timeout_s is None:
            # Dynamic timeout based on contract duration + 25s buffer (account for adaptive HTF duration)
            effective_dur = max(self.duration, self.htf_duration) if self.adaptive_duration else self.duration
            duration_s = effective_dur if self.duration_unit in ("s", "t") else effective_dur * 60
            timeout_s = max(duration_s + 25.0, 30.0)
        api = await self._ensure_connection()

        if self.use_streaming:
            settled_data: dict = {}
            event = asyncio.Event()

            async def on_contract_update(poc: dict):
                try:
                    cid = int(poc.get("contract_id", 0))
                    if cid == contract_id:
                        if poc.get("is_sold") or poc.get("status") in ("won", "lost"):
                            settled_data.update(poc)
                            event.set()
                except Exception as ex:
                    log.debug(f"Error handling streaming contract update: {ex}")

            api.add_contract_handler(on_contract_update)
            sub_id = None
            try:
                # Subscribe to contract stream
                sub_resp = await api.send({
                    "proposal_open_contract": 1,
                    "contract_id": contract_id,
                    "subscribe": 1,
                })
                sub_id = sub_resp.get("subscription", {}).get("id")

                # Check if it was already settled in initial snapshot
                init_poc = sub_resp.get("proposal_open_contract", {})
                if init_poc.get("is_sold") or init_poc.get("status") in ("won", "lost"):
                    return init_poc

                await asyncio.wait_for(event.wait(), timeout=timeout_s)
                if settled_data:
                    return settled_data
            except asyncio.TimeoutError:
                log.warning(f"Streaming settlement timed out for #{contract_id}. Falling back to polling query.")
            except Exception as e:
                log.warning(f"Streaming subscription encountered error: {e}. Falling back to polling.")
            finally:
                api.remove_contract_handler(on_contract_update)
                if sub_id:
                    try:
                        await api.send({"forget": sub_id})
                    except Exception:
                        pass

        # Fallback Polling Loop
        start_t = time.time()
        while time.time() - start_t < timeout_s:
            try:
                resp = await api.send({"proposal_open_contract": 1, "contract_id": contract_id})
                poc = resp.get("proposal_open_contract")
                if poc and (poc.get("is_sold") or poc.get("status") in ("won", "lost")):
                    return poc
            except Exception as e:
                log.warning(f"Polling settlement error: {e}")
            await asyncio.sleep(0.8)

        log.warning(f"Contract {contract_id} settlement timed out after {timeout_s}s.")
        return None

    def record_trade_csv(
        self,
        contract_id: int,
        contract_type: str,
        stake: float,
        payout: float,
        profit: float,
        status: str,
        entry_spot: str | float,
        exit_tick: str | float,
    ):
        """Append trade details to trades.csv."""
        try:
            os.makedirs("logs", exist_ok=True)
            file_exists = os.path.exists(config.TRADE_LOG_CSV)
            with open(config.TRADE_LOG_CSV, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "timestamp", "symbol", "contract_type", "contract_id",
                        "stake", "payout", "profit", "status", "entry_spot",
                        "exit_tick", "session_pnl", "balance",
                    ])
                writer.writerow([
                    datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    self.symbol,
                    contract_type,
                    contract_id,
                    round(stake, 2),
                    round(payout, 2),
                    round(profit, 2),
                    status.upper(),
                    entry_spot,
                    exit_tick,
                    round(self.session_pnl, 2),
                    round(self.current_balance or 0.0, 2),
                ])
        except Exception as e:
            log.error(f"Failed to record trade in CSV: {e}")

    async def execute_trade_cycle(self) -> bool:
        """
        Execute an institutional DBot trade cycle:
          1. Ensure active WebSocket connection.
          2. Circuit breaker checks (TP, SL, Max Loss Streak).
          3. Dynamic direction & micro-momentum evaluation (PUT vs CALL).
          4. Sizing clamp to max_stake ceiling.
          5. Get proposal & buy contract.
          6. Real-time streaming settlement.
          7. Martingale scaling or win reset.
          8. Atomic session persistence.
        """
        self._last_cycle_traded = False
        self._last_cycle_slept_cooldown = False

        # Ensure WebSocket session is active and healthy before evaluating trades
        try:
            await self._ensure_connection()
        except Exception as e:
            log.warning(f"Connection check failed in execute_trade_cycle: {e}. Retrying in 5s...")
            await asyncio.sleep(5.0)
            return True

        # Daily UTC Rollover Check
        self._check_and_roll_daily_utc()

        # Institutional Daily Risk Governor Checks (Optional, Disabled for Unlimited Trading)
        if self.enforce_daily_limits:
            if self.daily_net_pnl <= -self.daily_stop_loss_usd and self.daily_stop_loss_usd > 0:
                await self._wait_for_next_utc_day(
                    f"Daily Stop-Loss limit (-${self.daily_stop_loss_usd:.2f}) reached."
                )
                return True

            if self.daily_net_pnl >= self.daily_take_profit_usd and self.daily_take_profit_usd > 0:
                await self._wait_for_next_utc_day(
                    f"Daily Take-Profit target (+${self.daily_take_profit_usd:.2f}) secured!"
                )
                return True

            estimated_stake = min(round(self.current_stake, 2), self.max_stake)
            if self.daily_max_stake_usd > 0 and (self.daily_staked_total + estimated_stake > self.daily_max_stake_usd):
                await self._wait_for_next_utc_day(
                    f"Daily Stake Budget (${self.daily_max_stake_usd:.2f}) reached. Total staked today: ${self.daily_staked_total:.2f}."
                )
                return True

        # Circuit Breaker 1: Take Profit Target Hit (Per-Cycle)
        if self.session_pnl >= self.take_profit_usd and self.take_profit_usd > 0:
            if self.continuous_mode:
                log.info("=" * 80)
                log.info(
                    f"🎉 [CYCLE #{self.cycle_count} COMPLETE: +${self.session_pnl:.2f} USD] "
                    f"Target reached! (Wins: {self.total_wins}/{self.total_trades}). "
                    f"Archiving cycle and rolling over to Cycle #{self.cycle_count + 1}..."
                )
                log.info("=" * 80)
                self._save_current_state(status="TP_HIT")
                self.state_mgr.archive_active_file()
                self.cycle_count += 1
                self.total_trades = 0
                self.total_wins = 0
                self.total_losses = 0
                self.consecutive_wins = 0
                self.consecutive_losses = 0
                self.current_stake = self.base_stake
                self.session_pnl = 0.0
                self.session_status = "RUNNING"
                self.session_id = uuid.uuid4().hex[:12]
                self._save_current_state(status="RUNNING")
                await asyncio.sleep(2.0)
                return True
            else:
                log.info(
                    f"🎯 [TAKE PROFIT REACHED] Session target of +${self.take_profit_usd:.2f} achieved! "
                    f"Current Session P&L: +${self.session_pnl:.2f}. Halting bot."
                )
                self._save_current_state(status="TP_HIT")
                return False

        # Circuit Breaker 2: Stop Loss Limit Hit
        if self.session_pnl <= -self.stop_loss_usd and self.stop_loss_usd > 0:
            if self.continuous_mode:
                log.warning("=" * 80)
                log.warning(
                    f"🛑 [CYCLE #{self.cycle_count} DRAWDOWN: ${self.session_pnl:.2f} USD] "
                    f"Resetting stake to base (${self.base_stake:.2f}) and pausing 30s before Cycle #{self.cycle_count + 1}..."
                )
                log.warning("=" * 80)
                self._save_current_state(status="SL_HIT")
                self.state_mgr.archive_active_file()
                self.cycle_count += 1
                self.total_trades = 0
                self.total_wins = 0
                self.total_losses = 0
                self.consecutive_wins = 0
                self.consecutive_losses = 0
                self.current_stake = self.base_stake
                self.session_pnl = 0.0
                self.session_status = "RUNNING"
                self.session_id = uuid.uuid4().hex[:12]
                self._save_current_state(status="RUNNING")
                await asyncio.sleep(30.0)
                return True
            else:
                log.error(
                    f"🛑 [STOP LOSS TRIGGERED] Maximum session drawdown of -${self.stop_loss_usd:.2f} reached! "
                    f"Current Session P&L: ${self.session_pnl:.2f}. Halting bot to preserve capital."
                )
                self._save_current_state(status="SL_HIT")
                return False

        # Circuit Breaker 3: Max Loss Streak Reached
        if self.consecutive_losses >= self.max_loss_streak:
            if self.action_on_max_loss == "HALT" and not self.continuous_mode:
                log.error(
                    f"⚠️ [CIRCUIT BREAKER] Max consecutive loss streak of {self.max_loss_streak} reached! "
                    f"Halting bot to prevent Martingale drawdown bleed."
                )
                self._save_current_state(status="MAX_STREAK_HALT")
                return False
            else:
                if self.streak_cooldown > 0:
                    mins = self.streak_cooldown / 60.0
                    log.warning("=" * 80)
                    log.warning(
                        f"🧊 [STREAK CIRCUIT BREAKER] {self.consecutive_losses} consecutive losses reached "
                        f"(limit: {self.max_loss_streak}). Pausing trading for {self.streak_cooldown:.0f}s ({mins:.1f}m) "
                        f"to allow whipsaw/chop regime to clear before resetting to base stake (${self.base_stake:.2f})..."
                    )
                    log.warning("=" * 80)
                    self._save_current_state(status="STREAK_COOLDOWN")
                    self._alert(
                        "streak_breaker",
                        f"{self.consecutive_losses} consecutive losses — {mins:.0f}m cooldown",
                        f"Streak circuit breaker tripped ({self.consecutive_losses} losses in a row).\n"
                        f"Trading paused for {mins:.0f} minutes.\n\n"
                        f"Daily Net P&L: ${self.daily_net_pnl:+.2f} ({self.daily_wins}W / {self.daily_losses}L)\n"
                        f"Cycle P&L: ${self.session_pnl:+.2f}\n"
                        f"Balance: ${self.current_balance or 0.0:,.2f}",
                    )
                    await asyncio.sleep(self.streak_cooldown)
                    self.current_stake = self.base_stake
                    self.consecutive_losses = 0
                    self._save_current_state(status="RUNNING")
                    log.info(
                        f"▶️ [STREAK COOLDOWN COMPLETE] Regime pause finished. "
                        f"Reset stake to ${self.base_stake:.2f} and streak to 0. Re-evaluating fresh market structure..."
                    )
                    return True
                else:
                    log.warning(
                        f"⚠️ [STREAK RECOVERY] Max consecutive loss streak of {self.max_loss_streak} reached. "
                        f"Resetting stake to base stake (${self.base_stake:.2f})."
                    )
                    self.current_stake = self.base_stake
                    self.consecutive_losses = 0
                    self._save_current_state(status="RUNNING")

        # Dynamic Direction Determination
        chosen_dir, conviction, rationale = await determine_contract_direction(
            symbol=self.symbol,
            direction_mode=self.direction_mode,
            preferred_default=self.contract_type,
            consecutive_losses=self.consecutive_losses,
        )

        # Strict Entry Conviction Filter (Prevents churning low-probability noise)
        if conviction < self.min_conviction:
            now_ts = time.time()
            veto_key = f"{conviction:.2f}:{rationale.split('(')[0].strip()}"
            if (now_ts - self._last_veto_log_ts) >= 30.0 or veto_key != self._last_veto_key:
                log.info(
                    f"⏳ [FILTER VETO] Signal conviction ({conviction*100:.0f}%) < threshold ({self.min_conviction*100:.0f}%). "
                    f"Setup: {rationale}. Waiting for high-probability trigger..."
                )
                self._last_veto_log_ts = now_ts
                self._last_veto_key = veto_key
            veto_delay = getattr(config, "DBOT_VETO_RETRY_DELAY_S", 5.0)
            if veto_delay > 0:
                await asyncio.sleep(veto_delay)
            return True

        # Determine stake sizing based on strategy
        if self.staking_strategy == "CONVICTION":
            if conviction >= self.conviction_threshold_high and self.consecutive_losses == 0:
                stake_to_use = min(self.conviction_high_stake, self.max_stake)
                sizing_label = f"CONVICTION-HIGH (${stake_to_use:.2f})"
            else:
                stake_to_use = self.base_stake
                sizing_label = f"CONVICTION-BASE (${stake_to_use:.2f})"
            self.current_stake = stake_to_use
        else:
            stake_to_use = min(round(self.current_stake, 2), self.max_stake)
            sizing_label = self.staking_strategy

        # Multi-Agent AI Pre-Trade Gatekeeper (Optional)
        if getattr(config, "AI_TRADE_FILTER_ENABLED", False):
            ctx = {
                "rationale": rationale,
                "htf_trend": "BULLISH" if "Bullish" in rationale else ("BEARISH" if "Bearish" in rationale else "NEUTRAL"),
                "dual_htf_aligned": "Dual HTF" in rationale,
            }
            ai_approved, ai_conf, ai_reason = await self.ai_filter.validate_trade(
                symbol=self.symbol,
                proposed_direction=chosen_dir,
                conviction=conviction,
                context=ctx,
                stake=stake_to_use,
            )
            if not ai_approved:
                log.warning(
                    f"🛡️ [AI GATEKEEPER VETO] {self.symbol} {chosen_dir} ({conviction*100:.0f}% quant) blocked. "
                    f"Reason: {ai_reason}"
                )
                veto_delay = getattr(config, "DBOT_VETO_RETRY_DELAY_S", 5.0)
                if veto_delay > 0:
                    await asyncio.sleep(veto_delay)
                return True
            else:
                log.info(
                    f"🤖 [AI GATEKEEPER APPROVED] {self.symbol} {chosen_dir} "
                    f"({ai_conf*100:.0f}% AI conf) | {ai_reason}"
                )

        # Pre-execution balance sufficiency check
        current_bal = await self.refresh_balance()
        if current_bal < stake_to_use:
            log.error(
                f"🛑 Insufficient account balance (${current_bal:.2f}) for next stake (${stake_to_use:.2f}). "
                f"Trading halted."
            )
            self._save_current_state(status="INSUFFICIENT_FUNDS")
            if self.notifier.enabled:
                await self.notifier.send_alert(
                    "insufficient_funds",
                    "Insufficient balance — bot HALTED",
                    f"Balance ${current_bal:.2f} is below next stake ${stake_to_use:.2f}. Trading stopped.",
                    throttle_s=0.0,
                )
            return False

        self.total_trades += 1
        trade_num = self.total_trades

        log.info(
            f"─── Trade #{trade_num} | Sizing: ${stake_to_use:.2f} ({sizing_label}) | "
            f"Direction: {chosen_dir} ({conviction*100:.0f}% conv) | Streak: {self.consecutive_losses}L ───"
        )
        log.info(f"    Edge Rationale: {rationale}")

        # Determine trade duration & contract parameters
        trade_duration = self.duration
        if self.adaptive_duration and ("Dual HTF" in rationale or "HTF" in rationale):
            trade_duration = max(self.duration, self.htf_duration)

        barrier = None
        target_contract = chosen_dir
        if self.contract_category == "HIGHER_LOWER":
            # Dynamic Barrier Sizing (Statistical clearance buffer for >=74% win probability)
            from modules.direction_engine import _last_seen_ticks, _calculate_atr
            curr_atr = _calculate_atr(_last_seen_ticks, period=14) if len(_last_seen_ticks) >= 5 else 0.80
            if curr_atr <= 0:
                curr_atr = 0.80
            offset_val = round(max(curr_atr * self.barrier_offset_atr, 0.40), 2)
            if chosen_dir == "CALL":
                target_contract = "HIGHER"
                barrier = f"-{offset_val:.2f}"
            else:
                target_contract = "LOWER"
                barrier = f"+{offset_val:.2f}"

        # 1. Obtain Proposal
        proposal = await self.get_proposal(
            stake_to_use,
            contract_type=target_contract,
            barrier=barrier,
            duration=trade_duration,
        )
        if not proposal:
            log.error("Unable to obtain valid Deriv price proposal. Waiting before retry...")
            await asyncio.sleep(3.0)
            return True

        prop_id = proposal["id"]
        ask_price = float(proposal["ask_price"])
        expected_payout = float(proposal.get("payout", 0.0))

        # 2. Buy Contract
        buy_data = await self.buy_contract(prop_id, ask_price)
        if not buy_data:
            log.error("Failed to execute buy order. Waiting before retry...")
            await asyncio.sleep(3.0)
            return True

        self._last_cycle_traded = True
        contract_id = int(buy_data["contract_id"])
        contract_tag = f"{target_contract} [{barrier}]" if barrier else target_contract
        log.info(
            f"Contract #{contract_id} OPEN | {contract_tag} | {trade_duration}{self.duration_unit} | "
            f"Stake: ${ask_price:.2f} | Expected Payout: ${expected_payout:.2f} | Streaming settlement..."
        )

        # 3. Real-Time Streaming Settlement
        poc = await self.wait_for_settlement(contract_id)
        if not poc:
            log.warning(f"Could not confirm settlement for contract #{contract_id}. Fetching updated balance...")
            await self.refresh_balance()
            return True

        # 4. Parse Outcome
        status = str(poc.get("status", "lost")).lower()
        profit = float(poc.get("profit", -ask_price))
        payout = float(poc.get("payout", 0.0))
        entry_spot = poc.get("entry_spot_display_value") or poc.get("entry_spot", "N/A")
        exit_tick = (
            poc.get("exit_tick_display_value")
            or poc.get("exit_spot_display_value")
            or poc.get("exit_tick")
            or poc.get("exit_spot")
            or poc.get("current_spot_display_value")
            or poc.get("current_spot", "N/A")
        )

        self.session_pnl += profit
        await self.refresh_balance()

        # Update Institutional Daily Tracking
        self.daily_trades += 1
        self.daily_staked_total += ask_price
        self.daily_net_pnl += profit

        if status == "won" or profit > 0:
            self.total_wins += 1
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            self.daily_wins += 1
            win_rate = (self.total_wins / self.total_trades) * 100 if self.total_trades > 0 else 0.0

            if self.staking_strategy == "DALEMBERT":
                # D'Alembert: decrease stake by 1 unit on win (floor: base_stake)
                self.current_stake = max(round(self.current_stake - self.dalembert_unit, 2), self.base_stake)
            elif self.staking_strategy in ("FLAT", "CONVICTION"):
                self.current_stake = self.base_stake
            else:
                # Martingale: reset to base stake
                self.current_stake = self.base_stake

            daily_info = f" | Daily: ${self.daily_net_pnl:+.2f} (${self.daily_staked_total:.2f}/${self.daily_max_stake_usd:.2f} staked)" if self.enforce_daily_limits else ""
            bench_info = f" [Benchmark: {self.total_trades}/66, Target WR: 74%]" if self.total_trades <= 66 else ""
            log.info(
                f"✅ [WIN] #{trade_num} Contract #{contract_id} | Entry: {entry_spot} -> Exit: {exit_tick} | "
                f"Profit: +${profit:.2f} | Session PnL: ${self.session_pnl:+.2f} "
                f"(Wins: {self.total_wins}/{self.total_trades}, WR: {win_rate:.1f}%){bench_info}{daily_info} | "
                f"Next Stake ({self.staking_strategy}): ${self.current_stake:.2f}"
            )
        else:
            self.total_losses += 1
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            self.daily_losses += 1
            win_rate = (self.total_wins / self.total_trades) * 100 if self.total_trades > 0 else 0.0

            if self.staking_strategy == "DALEMBERT":
                # D'Alembert: increase stake by 1 unit on loss (ceiling: max_stake)
                self.current_stake = min(round(self.current_stake + self.dalembert_unit, 2), self.max_stake)
                sizing_desc = f"+${self.dalembert_unit:.2f}"
            elif self.staking_strategy == "CONVICTION":
                # Anti-Gambler's Fallacy: Never scale up after a loss; reset to base stake
                self.current_stake = self.base_stake
                sizing_desc = "flat-reset"
            elif self.staking_strategy == "FLAT":
                self.current_stake = self.base_stake
                sizing_desc = "flat"
            else:
                next_stake = round(stake_to_use * self.martingale_multiplier, 2)
                self.current_stake = min(next_stake, self.max_stake)
                sizing_desc = f"x{self.martingale_multiplier:.1f}"

            daily_info = f" | Daily: ${self.daily_net_pnl:+.2f} (${self.daily_staked_total:.2f}/${self.daily_max_stake_usd:.2f} staked)" if self.enforce_daily_limits else ""
            bench_info = f" [Benchmark: {self.total_trades}/66, Target WR: 74%]" if self.total_trades <= 66 else ""
            log.info(
                f"❌ [LOSS] #{trade_num} Contract #{contract_id} | Entry: {entry_spot} -> Exit: {exit_tick} | "
                f"Loss: -${abs(profit):.2f} | Session PnL: ${self.session_pnl:+.2f} "
                f"(Losses: {self.total_losses}/{self.total_trades}, WR: {win_rate:.1f}%){bench_info}{daily_info} | "
                f"Next Stake ({sizing_desc}): ${self.current_stake:.2f} (Streak: {self.consecutive_losses})"
            )

        self._save_current_state(status="RUNNING")

        self.record_trade_csv(
            contract_id=contract_id,
            contract_type=chosen_dir,
            stake=ask_price,
            payout=payout,
            profit=profit,
            status=status,
            entry_spot=entry_spot,
            exit_tick=exit_tick,
        )

        # Sniper Post-Loss Cooldown: Halt immediately after single loss to let toxic regime clear
        # (Skip if max_loss_streak was just reached; Circuit Breaker 3 will enforce streak_cooldown/halt)
        if (
            (status != "won" and profit <= 0)
            and self.post_loss_cooldown > 0
            and self.consecutive_losses < self.max_loss_streak
        ):
            log.info(
                f"⏳ [SNIPER POST-LOSS COOLDOWN] Cooling off for {self.post_loss_cooldown:.0f}s to allow toxic microstructure regime to clear..."
            )
            self._last_cycle_slept_cooldown = True
            await asyncio.sleep(self.post_loss_cooldown)

        return True

    async def run(self):
        """Main DBot trading loop with crash-resilient persistence."""
        self.is_running = True
        self.log_header()

        api = await self._ensure_connection()
        start_bal = await self.refresh_balance()
        log.info(f"Authorized on Account {api.loginid} | Starting Balance: ${start_bal:.2f} {api.currency}")

        if self.session_status in ("TP_HIT", "SL_HIT", "MAX_STREAK_HALT"):
            if self.continuous_mode:
                log.info(
                    f"🔄 [CONTINUOUS MODE] Previous cycle completed with status: '{self.session_status}' "
                    f"(Cycle P&L: ${self.session_pnl:+.2f}). Archiving cycle and rolling into new cycle for forward-testing..."
                )
                self.state_mgr.archive_active_file()
                self.cycle_count += 1
                self.total_trades = 0
                self.total_wins = 0
                self.total_losses = 0
                self.consecutive_wins = 0
                self.consecutive_losses = 0
                self.current_stake = self.base_stake
                self.session_pnl = 0.0
                self.session_status = "RUNNING"
                self.session_id = uuid.uuid4().hex[:12]
                self._save_current_state(status="RUNNING")
            else:
                log.warning(
                    f"⚠️ Today's session was already finalized with status: '{self.session_status}' "
                    f"(PnL: ${self.session_pnl:+.2f}). Halting execution to prevent over-trading."
                )
                return

        # Catch-up: if the container was down at 00:00 UTC, send yesterday's report on startup (deduped)
        if self.notifier.enabled:
            yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
            if not self.notifier.already_sent(yesterday):
                log.info(f"📧 Daily report for {yesterday} not yet sent — queuing catch-up email.")
                self._spawn_bg(self._send_daily_report(yesterday, self._engine_snapshot()))
            log.info(f"📧 Email alerts active → {', '.join(self.notifier.recipients)}")

        try:
            while self.is_running:
                should_continue = await self.execute_trade_cycle()
                if not should_continue:
                    break
                # Only apply inter-trade delay when a trade actually executed (not on 5s filter vetoes or cooldowns),
                # and don't double-sleep on top of post_loss_cooldown or delay entering max_loss_streak circuit breaker.
                if (
                    self._last_cycle_traded
                    and self.inter_trade_delay > 0
                    and self.consecutive_losses < self.max_loss_streak
                ):
                    remaining_delay = (
                        max(0.0, self.inter_trade_delay - self.post_loss_cooldown)
                        if self._last_cycle_slept_cooldown
                        else self.inter_trade_delay
                    )
                    if remaining_delay > 0:
                        await asyncio.sleep(remaining_delay)

        except asyncio.CancelledError:
            log.info("DBot trading loop cancelled.")
        except Exception as e:
            log.error(f"Unexpected error in DBot execution loop: {e}", exc_info=True)
            if self.notifier.enabled:
                await self.notifier.send_alert(
                    "engine_crash",
                    "Engine crashed — container will auto-restart",
                    f"{type(e).__name__}: {e}\n\nDocker restart policy 'always' should relaunch the bot. "
                    f"Check: docker compose logs --tail=100 flipper-bot",
                    throttle_s=600.0,
                )
        finally:
            # Let any in-flight emails finish before shutdown
            if self._bg_tasks:
                await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self.is_running = False
            final_bal = await self.refresh_balance()
            win_rate = (self.total_wins / self.total_trades * 100) if self.total_trades > 0 else 0.0
            log.info("=" * 80)
            log.info("   DBOT SESSION SUMMARY")
            log.info("=" * 80)
            log.info(f"   Total Trades Taken  : {self.total_trades}")
            log.info(f"   Wins / Losses       : {self.total_wins} W / {self.total_losses} L (Win Rate: {win_rate:.1f}%)")
            log.info(f"   Net Session Profit  : ${self.session_pnl:+.2f} USD")
            log.info(f"   Final Balance       : ${final_bal:.2f} USD")
            log.info(f"   Final Status        : {self.session_status}")
            log.info("=" * 80)

    def stop(self):
        """Halt trading loop."""
        self.is_running = False
