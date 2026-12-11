"""
modules/direction_engine.py — Micro-Structure & Statistical Direction Engine (Quant Edition)
Targeting >=60% Win Rate on Deriv Synthetics:
  - Dual Higher-Timeframe (HTF) M1/M5 Trend Gating: Strictly aligns trades with macro EMA21/EMA50 trend.
  - Multi-Factor Statistical Confluence:
      * Kaufman Efficiency Ratio (ER): Distinguishes true directional momentum from choppy Brownian noise.
      * Rolling Z-Score & Bollinger Bands: Identifies true statistical extremes (Z >= +1.8 / Z <= -1.8).
      * Structural Pullback Gating: In trends, only enters on deep pullbacks into support/resistance.
      * Micro-Tick Reversal Confirmation: Validates that the tick direction has reversed before buying.
  - Streak Mitigation: Progressively raises conviction hurdle following losses.
"""

import asyncio
import logging
import math
import time
from typing import Tuple

import config
from modules import connector

log = logging.getLogger("direction_engine")

# Stale tick watchdog internal state
_last_seen_ticks: list[float] = []
_stale_ticks_count: int = 0
_last_tick_fetch_time: float = 0.0


def _calculate_ema(values: list[float], period: int) -> float:
    """Calculate Exponential Moving Average over numeric series."""
    if not values:
        return 0.0
    k = 2.0 / (period + 1.0)
    ema = values[0]
    for val in values[1:]:
        ema = (val * k) + (ema * (1.0 - k))
    return ema


def _calculate_rsi(prices: list[float], period: int = 14) -> float:
    """Calculate Relative Strength Index (RSI) over numeric series."""
    if len(prices) < period + 1:
        return 50.0
    gains = []
    losses = []
    for i in range(1, len(prices)):
        delta = prices[i] - prices[i - 1]
        if delta > 0:
            gains.append(delta)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(delta))

    recent_gains = gains[-period:]
    recent_losses = losses[-period:]
    avg_gain = sum(recent_gains) / period
    avg_loss = sum(recent_losses) / period

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _calculate_atr(prices: list[float], period: int = 14) -> float:
    """Calculate Average True Range (ATR) over tick price series."""
    if len(prices) < period + 1:
        return 0.0
    ranges = [abs(prices[i] - prices[i - 1]) for i in range(1, len(prices))]
    if not ranges:
        return 0.0
    recent = ranges[-period:]
    return sum(recent) / len(recent)


def _calculate_zscore(prices: list[float], period: int = 20) -> Tuple[float, float, float]:
    """
    Calculate rolling Z-score of current price relative to moving average and standard deviation.
    Returns: (z_score: float, mean: float, std_dev: float)
    """
    if len(prices) < max(period, 5):
        curr = prices[-1] if prices else 0.0
        return 0.0, curr, 0.0
    window = prices[-period:]
    n = len(window)
    mean = sum(window) / n
    variance = sum((x - mean) ** 2 for x in window) / max(n - 1, 1)
    std_dev = variance ** 0.5
    if std_dev < 1e-6:
        return 0.0, mean, 0.0
    z_score = (prices[-1] - mean) / std_dev
    return z_score, mean, std_dev


def _calculate_efficiency_ratio(prices: list[float], period: int = 15) -> float:
    """
    Calculate Kaufman Efficiency Ratio (ER) over tick price series.
    ER = |Net Directional Change| / Total Absolute Path Traveled.
    Ranges from 0.0 (pure random walk / chop) to 1.0 (pure straight-line trend).
    """
    if len(prices) < period + 1:
        return 0.50
    window = prices[-(period + 1):]
    net_change = abs(window[-1] - window[0])
    path_volatility = sum(abs(window[i] - window[i - 1]) for i in range(1, len(window)))
    if path_volatility < 1e-6:
        return 0.0
    return min(1.0, net_change / path_volatility)


def _calculate_bollinger_bands(
    prices: list[float], period: int = 20, num_std: float = 2.0
) -> Tuple[float, float, float]:
    """Calculate Bollinger Bands (upper: float, mean: float, lower: float)."""
    _, mean, std_dev = _calculate_zscore(prices, period)
    upper = mean + (num_std * std_dev)
    lower = mean - (num_std * std_dev)
    return upper, mean, lower


def _expected_rs_white_noise(n: int) -> float:
    """Anis-Lloyd (1976) expected E[R/S] for i.i.d. Gaussian white noise of length n."""
    if n <= 1:
        return 1.0
    if n <= 340:
        coeff = math.gamma((n - 1) / 2.0) / (math.sqrt(math.pi) * math.gamma(n / 2.0))
    else:
        coeff = 1.0 / math.sqrt(n * math.pi / 2.0)
    return coeff * sum(math.sqrt((n - r) / r) for r in range(1, n))


def _calculate_hurst_exponent(prices: list[float], max_lag: int = 64) -> float:
    """
    Calculate Hurst Exponent (H) over rolling tick returns using multi-lag Rescaled Range (R/S)
    analysis with non-overlapping chunk averaging and Anis-Lloyd finite-sample bias correction:
    - H < 0.48: Mean-reverting regime (reversal/fade setups have statistical edge).
    - 0.48 <= H <= 0.52: Geometric Brownian motion / random walk (no directional edge).
    - H > 0.52: Persistent / trending regime (only continuation setups have edge; fading is banned).
    """
    if len(prices) < 17:
        return 0.50

    # R/S analysis MUST be computed on stationary increments (returns), not integrated price levels
    returns = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    n_total = len(returns)

    mean_all = sum(returns) / n_total
    var_all = sum((x - mean_all) ** 2 for x in returns) / max(n_total - 1, 1)
    if var_all < 1e-12:
        # Constant nonzero drift = maximally persistent trend; zero drift = flat
        return 0.95 if abs(mean_all) > 1e-9 else 0.50

    candidate_lags = [8, 12, 16, 24, 32, 48, 64]
    lags = [lag for lag in candidate_lags if lag <= min(max_lag, n_total)]
    if len(lags) < 2:
        lags = sorted(set([min(8, n_total), n_total]))

    log_lags = []
    log_rs = []
    for lag in lags:
        n_chunks = n_total // lag
        if n_chunks < 1:
            continue
        rs_vals = []
        for k in range(n_chunks):
            # Slice from the end so the most recent ticks are always included
            end = n_total - (k * lag)
            start = end - lag
            sub = returns[start:end]
            mean_s = sum(sub) / lag
            var_s = sum((x - mean_s) ** 2 for x in sub) / max(lag - 1, 1)
            std_s = math.sqrt(var_s)
            if std_s < 1e-9:
                continue
            c = 0.0
            c_min = 0.0
            c_max = 0.0
            for x in sub:
                c += (x - mean_s)
                if c < c_min:
                    c_min = c
                if c > c_max:
                    c_max = c
            rs_vals.append((c_max - c_min) / std_s)

        if not rs_vals:
            continue
        avg_rs = sum(rs_vals) / len(rs_vals)
        exp_rs = _expected_rs_white_noise(lag)
        # Anis-Lloyd bias-corrected log(R/S): centers pure random walk at H = 0.50
        adj_log_rs = math.log(max(avg_rs, 1e-6)) - math.log(max(exp_rs, 1e-6)) + 0.5 * math.log(float(lag))
        log_lags.append(math.log(float(lag)))
        log_rs.append(adj_log_rs)

    if len(log_lags) < 2:
        return 0.50

    n_pts = len(log_lags)
    mean_x = sum(log_lags) / n_pts
    mean_y = sum(log_rs) / n_pts
    denom = sum((x - mean_x) ** 2 for x in log_lags)
    if denom < 1e-12:
        return 0.50
    numer = sum((log_lags[i] - mean_x) * (log_rs[i] - mean_y) for i in range(n_pts))
    h = numer / denom
    return max(0.05, min(0.95, h))


async def fetch_recent_ticks(symbol: str, count: int | None = None) -> list[float]:
    """Fetch recent tick price sequence directly from Deriv WebSocket with retries and stale watchdog."""
    global _last_seen_ticks, _stale_ticks_count, _last_tick_fetch_time

    if count is None:
        count = getattr(config, "DBOT_TICK_BUFFER_COUNT", 150)

    api = connector.get_api()
    if not api or not api.is_active or not api.authorized:
        try:
            await connector.ensure_connected()
            api = connector.get_api()
        except Exception as e:
            log.warning(f"Failed to auto-reconnect in fetch_recent_ticks: {e}")

    if not api or not api.is_active:
        log.warning(f"get_api() is None or not active (api={api})")
        return []

    for attempt in range(1, 4):
        try:
            resp = await api.send({
                "ticks_history": symbol,
                "end": "latest",
                "count": count,
                "style": "ticks",
            })
            history = resp.get("history", {})
            prices = history.get("prices", [])
            if prices:
                parsed_prices = [float(p) for p in prices]

                # Watchdog check: detect frozen/stagnant tick feed
                now = time.time()
                if _last_seen_ticks and parsed_prices == _last_seen_ticks and (now - _last_tick_fetch_time) > 2.0:
                    _stale_ticks_count += 1
                    if _stale_ticks_count >= 3:
                        log.warning(
                            f"⚠️ [TICK WATCHDOG] Stale price feed detected ({_stale_ticks_count} consecutive "
                            f"identical tick buffers)! Forcing Deriv WebSocket reconnection."
                        )
                        try:
                            api.is_active = False
                            await connector.ensure_connected()
                        except Exception as rec_err:
                            log.warning(f"Watchdog auto-reconnect failed: {rec_err}")
                        _stale_ticks_count = 0
                else:
                    _last_seen_ticks = list(parsed_prices)
                    _stale_ticks_count = 0
                    _last_tick_fetch_time = now

                return parsed_prices

            error = resp.get("error")
            if error:
                log.warning(f"Deriv ticks_history error for {symbol}: {error}")
        except Exception as e:
            log.warning(f"Could not retrieve tick history for {symbol} (attempt {attempt}): {e}")
        await asyncio.sleep(0.5)

    return []


async def fetch_htf_candles(symbol: str, count: int = 60, granularity: int = 60) -> list[dict]:
    """Fetch higher-timeframe candles (default: M1 / 60s) for macroscopic trend gating with retries."""
    api = connector.get_api()
    if not api or not api.is_active or not api.authorized:
        try:
            await connector.ensure_connected()
            api = connector.get_api()
        except Exception as e:
            log.warning(f"Failed to auto-reconnect in fetch_htf_candles: {e}")

    if not api or not api.is_active:
        return []

    for attempt in range(1, 4):
        try:
            resp = await api.send({
                "ticks_history": symbol,
                "end": "latest",
                "count": count,
                "granularity": granularity,
                "style": "candles",
            })
            candles = resp.get("candles", [])
            if candles:
                return candles
        except Exception as e:
            log.warning(f"Could not retrieve HTF candles for {symbol} (attempt {attempt}): {e}")
        await asyncio.sleep(0.5)

    return []


def evaluate_htf_trend(candles: list[dict]) -> Tuple[str, float, float]:
    """
    Evaluates Higher-Timeframe trend from M1 candles using EMA21 and EMA50.
    Returns:
      (trend: 'BULLISH'|'BEARISH'|'NEUTRAL', ema21: float, ema50: float)
    """
    if len(candles) < 20:
        return "NEUTRAL", 0.0, 0.0

    closes = [float(c.get("close", 0.0)) for c in candles]
    ema21 = _calculate_ema(closes, min(21, len(closes)))
    ema50 = _calculate_ema(closes, min(50, len(closes)))
    curr_close = closes[-1]

    if ema21 > ema50 and curr_close >= ema50:
        return "BULLISH", ema21, ema50
    elif ema21 < ema50 and curr_close <= ema50:
        return "BEARISH", ema21, ema50
    else:
        return "NEUTRAL", ema21, ema50


def _apply_streak_dampening(
    direction: str, conviction: float, rationale: str, consecutive_losses: int
) -> Tuple[str, float, str]:
    """Progressively dampen conviction across ALL signal paths following consecutive losses.

    Uses -2% per loss (capped at -4% before the 3L 15m circuit breaker triggers) so marginal
    single-HTF setups (86%) are filtered out on a streak while strong Dual-HTF setups (90%-94%)
    still clear the 85% conviction gate without causing a 2L trading deadlock.
    """
    if consecutive_losses >= 1 and conviction > 0.45:
        required_boost = min(0.02 * consecutive_losses, 0.04)
        conviction = max(0.40, round(conviction - required_boost, 4))
        rationale += f" [STREAK DAMPENED: {consecutive_losses}L (-{required_boost*100:.0f}% penalty)]"
    return direction, conviction, rationale


def evaluate_tick_bias(
    prices: list[float],
    consecutive_losses: int = 0,
    preferred_default: str = "PUT",
    htf_trend: str = "NEUTRAL",
    tick_rsi: float = 50.0,
    dual_htf_aligned: bool = False,
) -> Tuple[str, float, str]:
    """
    Evaluates statistical edge targeting >=60% win rate on Deriv synthetics:
      1. Volatility Squeeze / Chop Gate (ATR ratio defense).
      2. Statistical Z-score & Bollinger Bands over rolling tick window.
      3. Kaufman Efficiency Ratio (ER) regime classifier (Trend vs Random Walk).
      4. Regime 1 (HTF Trend): Pullback into structural discount/premium + reversal tick confirmation.
      5. Regime 2 (HTF Neutral): Statistical Extreme Fade (Z >= 1.8 / Z <= -1.8 + reversal confirmation).
      6. Streak Mitigation: Progressively raises conviction hurdle following losses across all regimes.
    Returns:
      (direction: 'PUT'|'CALL', conviction: 0.0-1.0, rationale: str)
    """
    if len(prices) < 15:
        return preferred_default, 0.50, "Insufficient tick depth; falling back to default direction"

    current_price = prices[-1]
    ema_fast = _calculate_ema(prices, 5)
    ema_slow = _calculate_ema(prices, 15)

    # 1. Micro-Trend: Fast EMA vs Slow EMA
    is_downtrend = ema_fast < ema_slow and current_price < ema_slow
    is_uptrend = ema_fast > ema_slow and current_price > ema_slow

    # 2. Structural price action over multi-tick window (15-20 ticks)
    recent_ticks = prices[-4:]
    tick_deltas = [recent_ticks[i] - recent_ticks[i - 1] for i in range(1, len(recent_ticks))]
    down_ticks = sum(1 for d in tick_deltas if d < 0)
    up_ticks = sum(1 for d in tick_deltas if d > 0)
    last_tick_up = (prices[-1] > prices[-2]) if len(prices) >= 2 else False
    last_tick_down = (prices[-1] < prices[-2]) if len(prices) >= 2 else False

    # If RSI not explicitly provided, calculate from price sequence
    if tick_rsi == 50.0 and len(prices) >= 15:
        tick_rsi = _calculate_rsi(prices, period=14)

    # 3. Statistical Normalization: Z-Score & Bollinger Bands
    z_score, mean_p, std_p = _calculate_zscore(prices, period=getattr(config, "DBOT_ZSCORE_PERIOD", 20))
    er = _calculate_efficiency_ratio(prices, period=15)
    er_threshold = getattr(config, "DBOT_ER_TREND_THRESHOLD", 0.42)
    upper_bb, mid_bb, lower_bb = _calculate_bollinger_bands(prices, period=20, num_std=1.8)

    # 4. Volatility Regime / Chop Filter (ATR Squeeze Protection)
    chop_ratio = getattr(config, "DBOT_CHOP_RATIO", 0.75)
    if len(prices) >= 20:
        atr_fast = _calculate_atr(prices, period=7)
        atr_slow = _calculate_atr(prices, period=20)
        # If volatility has collapsed by > (1 - chop_ratio), market is in flat squeeze/chop
        if atr_slow > 0 and (atr_fast / atr_slow) < chop_ratio:
            return (
                preferred_default,
                0.40,
                f"Volatility Squeeze / Dead Chop (ATR7 {atr_fast:.3f} < {chop_ratio*100:.0f}% of ATR20 {atr_slow:.3f}). Sitting out.",
            )

    # 4B. Hurst Exponent Regime Filter (Trend Persistence vs Mean-Reversion vs Random Walk)
    hurst = _calculate_hurst_exponent(prices, max_lag=64) if getattr(config, "DBOT_USE_HURST_FILTER", True) else 0.50
    h_trend_thresh = getattr(config, "DBOT_HURST_TREND_THRESHOLD", 0.52)
    h_mean_rev_thresh = getattr(config, "DBOT_HURST_MEAN_REV_THRESHOLD", 0.48)
    is_persistent_trend = hurst > h_trend_thresh
    is_mean_reverting = hurst < h_mean_rev_thresh
    direction_bias = getattr(config, "DBOT_DIRECTION_BIAS", "PUT_PREFERRED").upper()

    # 5. Macro Trend Gating (Dual HTF / M1 EMA Alignment) with Structural Pullback Requirements
    if htf_trend == "BULLISH":
        if direction_bias == "PUT_ONLY":
            return (
                preferred_default,
                0.40,
                "Bullish HTF setup suppressed by DBOT_DIRECTION_BIAS=PUT_ONLY mandate",
            )
        # In a bullish HTF trend: ONLY allow CALL options (ban counter-trend PUTs)
        align_desc = "Dual HTF (M5+M1) Consensus" if dual_htf_aligned else "Bullish HTF (M1)"
        if tick_rsi > 68.0 or z_score > 1.8:
            return (
                "CALL",
                0.45,
                f"{align_desc}, but overextended (RSI {tick_rsi:.1f}, Z {z_score:+.2f}). Waiting for dip.",
            )
        if tick_rsi < 35.0 or z_score < -1.35:
            return (
                "CALL",
                0.45,
                f"{align_desc} dip collapsing with runaway downward momentum (RSI {tick_rsi:.1f}, Z {z_score:+.2f}). Awaiting exhaustion.",
            )
        if direction_bias == "PUT_PREFERRED" and not dual_htf_aligned:
            return _apply_streak_dampening(
                "CALL",
                0.75,
                f"{align_desc} bias requires Dual HTF (M5+M1) alignment under PUT_PREFERRED mandate (RSI {tick_rsi:.1f}, Z {z_score:+.2f})",
                consecutive_losses,
            )

        # Persistent Trend Continuation: When H > threshold and momentum is in bullish half (50-65)
        if is_persistent_trend and is_uptrend and last_tick_up and er >= er_threshold and 50.0 <= tick_rsi <= 65.0:
            conv = 0.94 if dual_htf_aligned else 0.88
            return _apply_streak_dampening(
                "CALL",
                conv,
                f"{align_desc} persistent impulse continuation (H {hurst:.2f} > {h_trend_thresh}, ER {er:.2f}, EMA5 > EMA15)",
                consecutive_losses,
            )

        # High-conviction structural pullback: Discount + Confirmed tick bounce + Directional efficiency
        is_discount = (-1.35 <= z_score <= -0.4) or (35.0 <= tick_rsi <= 52.0) or (current_price <= lower_bb and z_score >= -1.35)
        is_reversal_confirmed = last_tick_up and (down_ticks >= 1)
        if is_discount and is_reversal_confirmed and er >= er_threshold:
            conv = 0.94 if dual_htf_aligned else 0.86
            return _apply_streak_dampening(
                "CALL",
                conv,
                f"{align_desc} + Deep dip structural entry (Z {z_score:+.2f}, RSI {tick_rsi:.1f}, up-reversal confirmed)",
                consecutive_losses,
            )
        elif dual_htf_aligned and is_uptrend and last_tick_up and er >= 0.45 and 45.0 <= tick_rsi <= 58.0:
            return _apply_streak_dampening(
                "CALL",
                0.90,
                f"{align_desc} continuation (ER {er:.2f}, EMA5 > EMA15, RSI {tick_rsi:.1f})",
                consecutive_losses,
            )
        else:
            return (
                "CALL",
                0.55,
                f"{align_desc} bias but awaiting cleaner dip (RSI {tick_rsi:.1f}, Z {z_score:+.2f})",
            )

    elif htf_trend == "BEARISH":
        # In a bearish HTF trend: ONLY allow PUT options (ban counter-trend CALLs)
        align_desc = "Dual HTF (M5+M1) Consensus" if dual_htf_aligned else "Bearish HTF (M1)"
        if tick_rsi < 32.0 or z_score < -1.8:
            return (
                "PUT",
                0.45,
                f"{align_desc}, but oversold (RSI {tick_rsi:.1f}, Z {z_score:+.2f}). Waiting for bounce.",
            )
        if tick_rsi > 65.0 or z_score > 1.35:
            return (
                "PUT",
                0.45,
                f"{align_desc} bounce overextended with runaway momentum (RSI {tick_rsi:.1f}, Z {z_score:+.2f}). Awaiting exhaustion.",
            )

        # Persistent Trend Continuation: When H > threshold and momentum is in bearish half (35-50)
        if is_persistent_trend and is_downtrend and last_tick_down and er >= er_threshold and 35.0 <= tick_rsi <= 50.0:
            conv = 0.94 if dual_htf_aligned else 0.88
            return _apply_streak_dampening(
                "PUT",
                conv,
                f"{align_desc} persistent impulse continuation (H {hurst:.2f} > {h_trend_thresh}, ER {er:.2f}, EMA5 < EMA15)",
                consecutive_losses,
            )

        # High-conviction structural bounce fade: Premium + Confirmed tick rejection + Directional efficiency
        is_premium = (0.4 <= z_score <= 1.35) or (48.0 <= tick_rsi <= 65.0) or (current_price >= upper_bb and z_score <= 1.35)
        is_reversal_confirmed = last_tick_down and (up_ticks >= 1)
        if is_premium and is_reversal_confirmed and er >= er_threshold:
            conv = 0.94 if dual_htf_aligned else 0.86
            return _apply_streak_dampening(
                "PUT",
                conv,
                f"{align_desc} + Bounce fade structural entry (Z {z_score:+.2f}, RSI {tick_rsi:.1f}, down-reversal confirmed)",
                consecutive_losses,
            )
        elif dual_htf_aligned and is_downtrend and last_tick_down and er >= 0.45 and 42.0 <= tick_rsi <= 55.0:
            return _apply_streak_dampening(
                "PUT",
                0.90,
                f"{align_desc} continuation (ER {er:.2f}, EMA5 < EMA15, RSI {tick_rsi:.1f})",
                consecutive_losses,
            )
        else:
            return (
                "PUT",
                0.55,
                f"{align_desc} bias but awaiting cleaner bounce (RSI {tick_rsi:.1f}, Z {z_score:+.2f})",
            )

    # 6. Neutral HTF Mode: Statistical Mean-Reversion Extremes Only
    # Require confirmed mean-reversion regime (H < 0.48) AND ER >= 0.45 on overbought PUT fades
    # to eliminate unconditioned 15s spike-fades that bleed in random-walk/breakout regimes.
    if (
        is_mean_reverting
        and er >= 0.45
        and (z_score >= 2.0 or (current_price >= upper_bb and z_score >= 1.8))
        and tick_rsi >= 68.0
        and last_tick_down
        and up_ticks >= 1
    ):
        return _apply_streak_dampening(
            "PUT",
            0.90,
            f"Overbought confirmed statistical reversal (Z {z_score:+.2f} >= 2.0, RSI {tick_rsi:.1f}, H {hurst:.2f}, ER {er:.2f}, tick reversal confirmed)",
            consecutive_losses,
        )
    elif not is_persistent_trend and (z_score <= -2.0 or (current_price <= lower_bb and z_score <= -1.8)) and tick_rsi <= 32.0 and last_tick_up and down_ticks >= 1:
        if direction_bias == "PUT_ONLY":
            return (
                "PUT",
                0.40,
                "Oversold CALL bounce vetoed by DBOT_DIRECTION_BIAS=PUT_ONLY mandate",
            )
        conv = 0.92 if is_mean_reverting else 0.86
        if direction_bias == "PUT_PREFERRED" and er < 0.45:
            conv = 0.75
        return _apply_streak_dampening(
            "CALL",
            conv,
            f"Oversold confirmed statistical reversal (Z {z_score:+.2f} <= -2.0, RSI {tick_rsi:.1f}, H {hurst:.2f}, tick reversal confirmed)",
            consecutive_losses,
        )

    # If regime is Brownian noise with low efficiency, sit out
    if not is_persistent_trend and not is_mean_reverting and er < 0.35:
        return (
            preferred_default,
            0.35,
            f"Brownian Random Walk noise (H {hurst:.2f}, ER {er:.2f}); sitting out (no statistical edge)",
        )

    # 6B. Exhaustion Pullbacks & Impulses in Micro-Trend (Sub-threshold in Neutral/Conflicting HTF)
    is_bearish_exhaustion = is_downtrend and up_ticks >= 2 and last_tick_down
    is_bearish_impulse = is_downtrend and down_ticks >= 2 and er >= er_threshold
    is_bullish_exhaustion = is_uptrend and down_ticks >= 2 and last_tick_up
    is_bullish_impulse = is_uptrend and up_ticks >= 2 and er >= er_threshold

    if is_bearish_exhaustion:
        direction = "PUT"
        # Capped below 85% conviction gate in Neutral/Conflicting HTF to prevent unfiltered 15s PUT noise leaks
        conviction = 0.75
        rationale = f"Bearish micro-trend (EMA5 {ema_fast:.2f} < EMA15 {ema_slow:.2f}) with exhaustion pullback ({up_ticks} up ticks + down reversal)"
    elif is_bearish_impulse:
        direction = "PUT"
        conviction = 0.80
        rationale = f"Bearish impulse continuation (EMA5 < EMA15, {down_ticks}/3 down ticks, ER {er:.2f} >= {er_threshold})"
    elif is_bullish_exhaustion:
        if direction_bias == "PUT_ONLY":
            direction = "PUT"
            conviction = 0.40
            rationale = "Bullish exhaustion CALL vetoed by DBOT_DIRECTION_BIAS=PUT_ONLY mandate"
        else:
            direction = "CALL"
            conviction = 0.75
            rationale = f"Bullish micro-trend (EMA5 {ema_fast:.2f} > EMA15 {ema_slow:.2f}) with exhaustion pullback ({down_ticks} down ticks + up reversal)"
    elif is_bullish_impulse:
        if direction_bias == "PUT_ONLY":
            direction = "PUT"
            conviction = 0.40
            rationale = "Bullish impulse CALL vetoed by DBOT_DIRECTION_BIAS=PUT_ONLY mandate"
        else:
            direction = "CALL"
            conviction = 0.80 if (dual_htf_aligned or direction_bias != "PUT_PREFERRED") else 0.70
            rationale = f"Bullish impulse continuation (EMA5 > EMA15, {up_ticks}/3 up ticks, ER {er:.2f} >= {er_threshold})"
    elif tick_rsi < 30.0:
        direction = "CALL"
        conviction = 0.50
        rationale = f"Oversold bounce watch (RSI {tick_rsi:.1f} < 30); awaiting structural confirmation"
    elif tick_rsi > 70.0:
        direction = "PUT"
        conviction = 0.50
        rationale = f"Overbought fade watch (RSI {tick_rsi:.1f} > 70); awaiting structural confirmation"
    elif is_downtrend:
        direction = "PUT"
        conviction = 0.60
        rationale = "Bearish EMA alignment (EMA5 < EMA15); awaiting pullback entry"
    elif is_uptrend:
        direction = "CALL"
        conviction = 0.60
        rationale = "Bullish EMA alignment (EMA5 > EMA15); awaiting dip entry"
    else:
        direction = preferred_default
        conviction = 0.30
        rationale = f"Compression/Range-bound noise (RSI {tick_rsi:.1f}, ER {er:.2f}); sitting out (no trend edge)"

    return _apply_streak_dampening(direction, conviction, rationale, consecutive_losses)


async def determine_contract_direction(
    symbol: str,
    direction_mode: str = "DYNAMIC",
    preferred_default: str = "PUT",
    consecutive_losses: int = 0,
) -> Tuple[str, float, str]:
    """
    Main entry point for DBot direction determination.
    Modes:
      - 'DYNAMIC': Algorithmic selection between PUT and CALL based on HTF trend & ticks.
      - 'TREND_FOLLOW': Strictly follows EMA trend.
      - 'PUT': Fixed Fall option.
      - 'CALL': Fixed Rise option.
    """
    mode = direction_mode.upper()
    if mode == "PUT":
        return "PUT", 1.0, "Static user configuration: PUT (Fall)"
    if mode == "CALL":
        return "CALL", 1.0, "Static user configuration: CALL (Rise)"

    tick_buffer_depth = getattr(config, "DBOT_TICK_BUFFER_COUNT", 150)
    ticks = await fetch_recent_ticks(symbol, count=tick_buffer_depth)
    if not ticks:
        return preferred_default, 0.50, f"Tick feed unavailable; using fallback default {preferred_default}"

    # Fetch Higher-Timeframe trend if enabled
    htf_trend = "NEUTRAL"
    dual_htf_aligned = False
    if getattr(config, "DBOT_USE_HTF_FILTER", True):
        candles_m1 = await fetch_htf_candles(
            symbol,
            count=60,
            granularity=getattr(config, "DBOT_HTF_TIMEFRAME_S", 60),
        )
        if candles_m1:
            m1_trend, _, _ = evaluate_htf_trend(candles_m1)
            htf_trend = m1_trend

            # Dual-HTF Consensus check (M1 + M5 macro trend)
            if getattr(config, "DBOT_USE_DUAL_HTF", True):
                candles_m5 = await fetch_htf_candles(
                    symbol,
                    count=40,
                    granularity=getattr(config, "DBOT_MACRO_TIMEFRAME_S", 300),
                )
                if candles_m5:
                    m5_trend, _, _ = evaluate_htf_trend(candles_m5)
                    if m1_trend == "BULLISH" and m5_trend == "BULLISH":
                        htf_trend = "BULLISH"
                        dual_htf_aligned = True
                    elif m1_trend == "BEARISH" and m5_trend == "BEARISH":
                        htf_trend = "BEARISH"
                        dual_htf_aligned = True
                    elif m1_trend != m5_trend and m5_trend != "NEUTRAL":
                        # M1 and M5 in active conflict: neutralize to prevent trap entries
                        htf_trend = "NEUTRAL"
                        dual_htf_aligned = False

    # Compute Tick RSI
    tick_rsi = _calculate_rsi(ticks, period=getattr(config, "DBOT_RSI_PERIOD", 14))

    return evaluate_tick_bias(
        prices=ticks,
        consecutive_losses=consecutive_losses,
        preferred_default=preferred_default,
        htf_trend=htf_trend,
        tick_rsi=tick_rsi,
        dual_htf_aligned=dual_htf_aligned,
    )
