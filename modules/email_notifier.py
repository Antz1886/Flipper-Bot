"""
modules/email_notifier.py — Daily Performance Reports & Instant Risk Alerts via SMTP

Configuration (.env):
  ALERT_EMAIL_ENABLED=true
  SMTP_HOST=smtp.gmail.com
  SMTP_PORT=587
  SMTP_USER=you@gmail.com
  SMTP_APP_PASSWORD=xxxxxxxxxxxxxxxx      # Gmail App Password (NOT your normal password)
  ALERT_EMAIL_TO=you@gmail.com            # Comma-separated list allowed
  ALERT_EMAIL_INSTANT=true                # Circuit-breaker / daily-limit / crash alerts

Design guarantees:
  - Never raises into the trading loop (all failures are logged and swallowed).
  - SMTP I/O runs in a worker thread (asyncio.to_thread) so tick scanning is never blocked.
  - Daily report de-duplicated via data/email_state.json (survives container restarts).

Manual test (inside the container):
  docker compose exec flipper-bot python -m modules.email_notifier --test
"""

import asyncio
import json
import logging
import os
import smtplib
import ssl
import sys
import time
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

log = logging.getLogger("email_notifier")

STATE_FILE = os.path.join("data", "email_state.json")
BREAKEVEN_WR_DEFAULT = 53.05  # $2.00 stake -> $3.77 payout on 1HZ100V RISE_FALL


def _env_bool(key: str, default: str = "false") -> bool:
    return os.getenv(key, default).strip().lower() in ("1", "true", "yes", "on")


# ─── Ledger Parsing & Stats ──────────────────────────────────────────────────

def parse_statement_transactions(transactions: list[dict]) -> list[dict]:
    """Pair Deriv statement buy/sell rows into settled trades with duration & direction."""
    contracts: dict = {}
    for t in transactions:
        cid = t.get("contract_id")
        if not cid:
            continue
        c = contracts.setdefault(cid, {"buy": None, "payout": None, "time": None, "short": "", "bal": None})
        act = t.get("action_type")
        amt = float(t.get("amount", 0.0) or 0.0)
        ts = datetime.fromtimestamp(int(t.get("transaction_time", 0) or 0), timezone.utc)
        if act == "buy":
            c["buy"] = abs(amt)
            c["time"] = ts
            c["short"] = t.get("shortcode", "") or c["short"]
        elif act == "sell":
            c["payout"] = amt
            c["bal"] = float(t.get("balance_after", 0.0) or 0.0)
            c["time"] = c["time"] or ts
            c["short"] = c["short"] or t.get("shortcode", "")

    trades = []
    for cid, c in contracts.items():
        if c["buy"] is None or c["payout"] is None:
            continue
        short = str(c["short"])
        parts = short.split("_")
        dur = None
        if len(parts) >= 5 and parts[3].isdigit() and parts[4].isdigit():
            dur = int(parts[4]) - int(parts[3])
        direction = "CALL" if short.startswith("CALL") else ("PUT" if short.startswith("PUT") else "OTHER")
        profit = round(c["payout"] - c["buy"], 2)
        trades.append({
            "cid": cid, "time": c["time"], "dur": dur, "dir": direction,
            "stake": c["buy"], "payout": c["payout"], "profit": profit,
            "won": profit > 0, "bal": c["bal"],
        })
    trades.sort(key=lambda x: x["time"])
    return trades


def compute_stats(trades: list[dict]) -> dict:
    n = len(trades)
    wins = sum(1 for t in trades if t["won"])
    net = round(sum(t["profit"] for t in trades), 2)
    staked = round(sum(t["stake"] for t in trades), 2)
    gw = sum(t["profit"] for t in trades if t["profit"] > 0)
    gl = abs(sum(t["profit"] for t in trades if t["profit"] < 0))
    win_payouts = [t["payout"] for t in trades if t["won"]]
    avg_stake = (staked / n) if n else 2.0
    be_wr = (avg_stake / (sum(win_payouts) / len(win_payouts)) * 100.0) if win_payouts else BREAKEVEN_WR_DEFAULT

    cum = peak = max_dd = 0.0
    max_ls = cur = 0
    for t in trades:
        cum += t["profit"]
        peak = max(peak, cum)
        max_dd = min(max_dd, cum - peak)
        cur = 0 if t["won"] else cur + 1
        max_ls = max(max_ls, cur)

    return {
        "trades": n, "wins": wins, "losses": n - wins,
        "win_rate": (wins / n * 100.0) if n else 0.0,
        "breakeven_wr": be_wr, "net": net, "staked": staked,
        "profit_factor": (gw / gl) if gl > 0 else (float("inf") if gw > 0 else 0.0),
        "max_dd": round(max_dd, 2), "max_loss_streak": max_ls,
        "end_balance": trades[-1]["bal"] if trades else None,
    }


def _segment(trades: list[dict], key: str) -> dict:
    groups: dict = {}
    for t in trades:
        groups.setdefault(t[key], []).append(t)
    return {k: compute_stats(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


# ─── Report Rendering ────────────────────────────────────────────────────────

def build_daily_report(
    date_utc: str,
    trades: list[dict],
    balance: float | None,
    engine_snapshot: dict | None = None,
) -> tuple[str, str, str]:
    """Return (subject, plain_text, html) for the daily performance email."""
    s = compute_stats(trades)
    snap = engine_snapshot or {}
    pf = "∞" if s["profit_factor"] == float("inf") else f"{s['profit_factor']:.2f}"
    emoji = "🟢" if s["net"] > 0 else ("🔴" if s["net"] < 0 else "⚪")
    bal_str = f"${balance:,.2f}" if balance is not None else "N/A"

    subject = (
        f"{emoji} Flipper-Bot Daily {date_utc}: {s['net']:+.2f} USD | "
        f"{s['wins']}W/{s['losses']}L ({s['win_rate']:.1f}%) | Bal {bal_str}"
    )

    by_dur = _segment(trades, "dur")
    by_dir = _segment(trades, "dir")

    def seg_rows_text(seg: dict, label_fmt) -> str:
        return "\n".join(
            f"  {label_fmt(k):<10} {v['trades']:>3} trades | {v['wins']}W/{v['losses']}L | "
            f"WR {v['win_rate']:5.1f}% | P&L {v['net']:+.2f}"
            for k, v in seg.items()
        ) or "  (no trades)"

    trade_lines = "\n".join(
        f"  {t['time'].strftime('%H:%M:%S')} | {str(t['dur']) + 's':>4} | {t['dir']:<4} | "
        f"${t['stake']:.2f} -> ${t['payout']:.2f} | {t['profit']:+.2f} | {'WIN' if t['won'] else 'LOSS'}"
        for t in trades
    ) or "  (no trades today — bot stayed flat / filters vetoed all setups)"

    text = f"""FLIPPER-BOT DAILY PERFORMANCE — {date_utc} (UTC)

Account Balance : {bal_str}
Trades          : {s['trades']} ({s['wins']}W / {s['losses']}L)
Win Rate        : {s['win_rate']:.1f}%  (breakeven {s['breakeven_wr']:.2f}%)
Net P&L         : {s['net']:+.2f} USD  (staked ${s['staked']:.2f})
Profit Factor   : {pf}
Max Drawdown    : {s['max_dd']:.2f} USD | Max Loss Streak: {s['max_loss_streak']}

By Duration:
{seg_rows_text(by_dur, lambda k: f'{k}s')}

By Direction:
{seg_rows_text(by_dir, str)}

Engine State at Rollover:
  Cycle P&L       : {snap.get('session_pnl', 0.0):+.2f} USD
  Current Streak  : {snap.get('consecutive_losses', 0)}L
  Lifetime Cycle  : {snap.get('total_wins', 0)}W / {snap.get('total_losses', 0)}L

Trades:
{trade_lines}
"""

    def seg_rows_html(seg: dict, label_fmt) -> str:
        if not seg:
            return "<tr><td colspan='5' style='color:#888'>No trades</td></tr>"
        rows = []
        for k, v in seg.items():
            color = "#16a34a" if v["net"] > 0 else ("#dc2626" if v["net"] < 0 else "#555")
            rows.append(
                f"<tr><td>{label_fmt(k)}</td><td>{v['trades']}</td><td>{v['wins']}W / {v['losses']}L</td>"
                f"<td>{v['win_rate']:.1f}%</td><td style='color:{color};font-weight:600'>{v['net']:+.2f}</td></tr>"
            )
        return "".join(rows)

    trade_rows_html = "".join(
        f"<tr><td>{t['time'].strftime('%H:%M:%S')}</td><td>{t['dur']}s</td><td>{t['dir']}</td>"
        f"<td>${t['stake']:.2f}</td><td style='color:{'#16a34a' if t['won'] else '#dc2626'};font-weight:600'>"
        f"{t['profit']:+.2f}</td></tr>"
        for t in trades
    ) or "<tr><td colspan='5' style='color:#888'>No trades today — filters vetoed all setups.</td></tr>"

    net_color = "#16a34a" if s["net"] > 0 else ("#dc2626" if s["net"] < 0 else "#555")
    tbl = "width:100%;border-collapse:collapse;font-size:13px;margin:6px 0 18px"
    th = "<tr style='background:#f1f5f9;text-align:left'>"
    html = f"""<html><body style="font-family:Segoe UI,Arial,sans-serif;color:#1e293b;max-width:640px">
<h2 style="margin-bottom:4px">Flipper-Bot Daily Report</h2>
<div style="color:#64748b;margin-bottom:16px">{date_utc} (UTC) · 1HZ100V · DEMO</div>
<table style="{tbl}">
<tr><td>Balance</td><td><b>{bal_str}</b></td></tr>
<tr><td>Net P&amp;L</td><td style="color:{net_color};font-weight:700">{s['net']:+.2f} USD</td></tr>
<tr><td>Trades</td><td>{s['trades']} ({s['wins']}W / {s['losses']}L)</td></tr>
<tr><td>Win Rate</td><td>{s['win_rate']:.1f}% <span style="color:#64748b">(breakeven {s['breakeven_wr']:.2f}%)</span></td></tr>
<tr><td>Profit Factor</td><td>{pf}</td></tr>
<tr><td>Max Drawdown</td><td>{s['max_dd']:.2f} USD · max loss streak {s['max_loss_streak']}</td></tr>
<tr><td>Engine Streak</td><td>{snap.get('consecutive_losses', 0)}L · cycle P&amp;L {snap.get('session_pnl', 0.0):+.2f}</td></tr>
</table>
<h3>By Duration</h3>
<table style="{tbl}">{th}<th>Dur</th><th>Trades</th><th>W/L</th><th>WR</th><th>P&amp;L</th></tr>
{seg_rows_html(by_dur, lambda k: f'{k}s')}</table>
<h3>By Direction</h3>
<table style="{tbl}">{th}<th>Dir</th><th>Trades</th><th>W/L</th><th>WR</th><th>P&amp;L</th></tr>
{seg_rows_html(by_dir, str)}</table>
<h3>Trades</h3>
<table style="{tbl}">{th}<th>Time</th><th>Dur</th><th>Dir</th><th>Stake</th><th>Profit</th></tr>
{trade_rows_html}</table>
<div style="color:#94a3b8;font-size:11px">Source: Deriv settlement ledger (statement API). Automated message from Flipper-Bot.</div>
</body></html>"""
    return subject, text, html


# ─── Notifier ────────────────────────────────────────────────────────────────

class EmailNotifier:
    def __init__(self):
        self.enabled = _env_bool("ALERT_EMAIL_ENABLED")
        self.instant_enabled = _env_bool("ALERT_EMAIL_INSTANT", "true")
        self.host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
        self.port = int(os.getenv("SMTP_PORT", "587") or 587)
        self.user = os.getenv("SMTP_USER", "").strip()
        self.password = os.getenv("SMTP_APP_PASSWORD", "").replace(" ", "").strip()
        self.recipients = [r.strip() for r in os.getenv("ALERT_EMAIL_TO", self.user).split(",") if r.strip()]
        self._last_alert_ts: dict[str, float] = {}

        if self.enabled and not (self.user and self.password and self.recipients):
            log.warning(
                "📧 ALERT_EMAIL_ENABLED=true but SMTP_USER / SMTP_APP_PASSWORD / ALERT_EMAIL_TO incomplete. "
                "Email alerts disabled."
            )
            self.enabled = False

    # --- Transport ---
    def _send_sync(self, subject: str, text: str, html: str | None) -> bool:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = self.user
        msg["To"] = ", ".join(self.recipients)
        msg.attach(MIMEText(text, "plain", "utf-8"))
        if html:
            msg.attach(MIMEText(html, "html", "utf-8"))
        ctx = ssl.create_default_context()
        if self.port == 465:
            with smtplib.SMTP_SSL(self.host, self.port, context=ctx, timeout=20) as s:
                s.login(self.user, self.password)
                s.sendmail(self.user, self.recipients, msg.as_string())
        else:
            with smtplib.SMTP(self.host, self.port, timeout=20) as s:
                s.starttls(context=ctx)
                s.login(self.user, self.password)
                s.sendmail(self.user, self.recipients, msg.as_string())
        return True

    async def send(self, subject: str, text: str, html: str | None = None) -> bool:
        if not self.enabled:
            return False
        try:
            await asyncio.to_thread(self._send_sync, subject, text, html)
            log.info(f"📧 Email sent: {subject}")
            return True
        except Exception as e:
            log.error(f"📧 Email send failed ({type(e).__name__}): {e}")
            return False

    async def send_alert(self, key: str, subject: str, body: str, throttle_s: float = 1800.0) -> bool:
        """Instant alert with per-key throttling (default: max once per 30 min per alert type)."""
        if not (self.enabled and self.instant_enabled):
            return False
        now = time.time()
        if now - self._last_alert_ts.get(key, 0.0) < throttle_s:
            return False
        self._last_alert_ts[key] = now
        return await self.send(f"⚠️ Flipper-Bot: {subject}", body)

    # --- Daily report de-duplication ---
    @staticmethod
    def _load_state() -> dict:
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @staticmethod
    def _save_state(state: dict):
        try:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            tmp = STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f)
            os.replace(tmp, STATE_FILE)
        except Exception as e:
            log.warning(f"📧 Could not persist email state: {e}")

    def already_sent(self, date_utc: str) -> bool:
        return self._load_state().get("last_daily_report_date", "") >= date_utc

    def mark_sent(self, date_utc: str):
        state = self._load_state()
        state["last_daily_report_date"] = date_utc
        self._save_state(state)

    async def send_daily_report(
        self, api, date_utc: str, engine_snapshot: dict | None = None, force: bool = False
    ) -> bool:
        """Fetch the UTC day's settled trades from Deriv and email the report (once per day)."""
        if not self.enabled:
            return False
        if not force and self.already_sent(date_utc):
            log.info(f"📧 Daily report for {date_utc} already sent; skipping.")
            return False
        try:
            day_start = datetime.strptime(date_utc, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            date_from = int(day_start.timestamp())
            date_to = int((day_start + timedelta(days=1)).timestamp()) - 1

            txs: list[dict] = []
            offset = 0
            while offset < 2000:
                resp = await api.send({
                    "statement": 1, "description": 1, "limit": 100, "offset": offset,
                    "date_from": date_from, "date_to": date_to,
                })
                batch = resp.get("statement", {}).get("transactions", [])
                if not batch:
                    break
                txs.extend(batch)
                if len(batch) < 100:
                    break
                offset += len(batch)

            trades = parse_statement_transactions(txs)
            bal_resp = await api.send({"balance": 1})
            balance = bal_resp.get("balance", {}).get("balance")
            balance = float(balance) if balance is not None else None

            subject, text, html = build_daily_report(date_utc, trades, balance, engine_snapshot)
            ok = await self.send(subject, text, html)
            if ok:
                self.mark_sent(date_utc)
            return ok
        except Exception as e:
            log.error(f"📧 Failed to build/send daily report for {date_utc}: {e}", exc_info=True)
            return False


_notifier: EmailNotifier | None = None


def get_email_notifier() -> EmailNotifier:
    global _notifier
    if _notifier is None:
        _notifier = EmailNotifier()
    return _notifier


# ─── CLI: python -m modules.email_notifier --test | --report YYYY-MM-DD ──────

async def _cli(argv: list[str]):
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    notifier = EmailNotifier()
    if not notifier.enabled:
        print("Email disabled or misconfigured. Set ALERT_EMAIL_ENABLED=true, SMTP_USER, SMTP_APP_PASSWORD, ALERT_EMAIL_TO.")
        sys.exit(1)

    if "--report" in argv:
        idx = argv.index("--report")
        date_utc = argv[idx + 1] if len(argv) > idx + 1 else (
            datetime.now(timezone.utc) - timedelta(days=1)
        ).strftime("%Y-%m-%d")
        from modules import connector
        await connector.ensure_connected()
        ok = await notifier.send_daily_report(connector.get_api(), date_utc, force=True)
    else:
        ok = await notifier.send(
            "✅ Flipper-Bot email alerts are configured",
            f"Test message sent {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC.\n"
            f"Daily reports will arrive shortly after 00:00 UTC.",
        )
    print("SENT" if ok else "FAILED — check logs above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(_cli(sys.argv[1:]))
