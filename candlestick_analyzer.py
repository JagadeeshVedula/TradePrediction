from typing import Dict, Any, Optional, Tuple
import pandas as pd


def _scalar(val: Any) -> float:
    """Convert scalar / Series / numpy value cleanly to float."""
    if hasattr(val, "iloc"):
        val = val.iloc[0]
    return float(val)


def compute_candle_anatomy(open_p: float, high_p: float, low_p: float, close_p: float) -> Dict[str, Any]:
    """
    Break down OHLC candlestick anatomy and buyer/seller control psychology:
    - Body size & body_ratio (Momentum vs Reversal vs Indecision)
    - Upper & lower wick/shadow ratios (rejection pressure)
    - close_position in [0, 1] (near 1.0 = Buyers in control; near 0.0 = Sellers in control)
    - Single-candle category: MOMENTUM, REVERSAL, or INDECISION
    """
    total_range = max(high_p - low_p, 1e-9)
    body = abs(close_p - open_p)
    upper_wick = max(0.0, high_p - max(open_p, close_p))
    lower_wick = max(0.0, min(open_p, close_p) - low_p)

    body_ratio = body / total_range
    upper_wick_ratio = upper_wick / total_range
    lower_wick_ratio = lower_wick / total_range
    close_position = (close_p - low_p) / total_range
    is_bullish = close_p > open_p
    is_bearish = close_p < open_p

    # Categorize candlestick based on buyer/seller psychology & behavior
    if body_ratio >= 0.65 and max(upper_wick_ratio, lower_wick_ratio) <= 0.22:
        category = "MOMENTUM"
        candle_type = "BULLISH_MOMENTUM" if is_bullish else ("BEARISH_MOMENTUM" if is_bearish else "FLAT_MOMENTUM")
    elif body_ratio <= 0.38 and lower_wick_ratio >= 0.55 and upper_wick_ratio <= 0.22:
        category = "REVERSAL"
        candle_type = "HAMMER"
    elif body_ratio <= 0.38 and upper_wick_ratio >= 0.55 and lower_wick_ratio <= 0.22:
        category = "REVERSAL"
        candle_type = "SHOOTING_STAR"
    elif body_ratio <= 0.25 and upper_wick_ratio >= 0.20 and lower_wick_ratio >= 0.20:
        category = "INDECISION"
        candle_type = "DOJI" if body_ratio <= 0.10 else "SPINNING_TOP"
    else:
        # Moderate directional body
        if is_bullish and close_position >= 0.70:
            category = "MOMENTUM"
            candle_type = "BULLISH_CLOSE_HIGH"
        elif is_bearish and close_position <= 0.30:
            category = "MOMENTUM"
            candle_type = "BEARISH_CLOSE_LOW"
        else:
            category = "INDECISION"
            candle_type = "MIXED"

    if close_position >= 0.70 and close_p >= open_p:
        control = "BUYERS"
    elif close_position <= 0.30 and close_p <= open_p:
        control = "SELLERS"
    else:
        control = "CONTESTED"

    return {
        "open": round(open_p, 2),
        "high": round(high_p, 2),
        "low": round(low_p, 2),
        "close": round(close_p, 2),
        "body_ratio": round(body_ratio, 3),
        "upper_wick_ratio": round(upper_wick_ratio, 3),
        "lower_wick_ratio": round(lower_wick_ratio, 3),
        "close_position": round(close_position, 3),
        "is_bullish": is_bullish,
        "is_bearish": is_bearish,
        "category": category,
        "candle_type": candle_type,
        "control": control,
    }


def compute_support_resistance_levels(df: pd.DataFrame, lookback: int = 20) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute key context Support & Resistance zones from recent historical swing lows/highs
    and prior completed session bounds (excluding partial current bar if needed).
    """
    if df is None or df.empty or len(df) < 3:
        return None, None

    # Use prior completed bars (excluding the active bar where applicable) so breakout detection works
    ref_df = df.iloc[-(lookback + 1):-1] if len(df) > 3 else df.iloc[:-1]
    if ref_df.empty:
        ref_df = df

    swing_low = round(float(ref_df["Low"].min()), 2)
    swing_high = round(float(ref_df["High"].max()), 2)
    prev_low = round(_scalar(ref_df["Low"].iloc[-1]), 2)
    prev_high = round(_scalar(ref_df["High"].iloc[-1]), 2)

    # Primary active S/R focuses on recent swing boundaries + prior session extremes
    curr_close = _scalar(df["Close"].iloc[-1])
    support_candidates = [v for v in [swing_low, prev_low] if v <= curr_close * 1.02]
    resistance_candidates = [v for v in [swing_high, prev_high] if v >= curr_close * 0.98]

    support = round(max(support_candidates), 2) if support_candidates else swing_low
    resistance = round(min(resistance_candidates), 2) if resistance_candidates else swing_high
    return support, resistance


def resample_intraday_candles(df_1m: pd.DataFrame, timeframe: str = "5min") -> pd.DataFrame:
    """Resample 1-minute intraday bars into 5m or 15m OHLCV candlesticks."""
    if df_1m is None or df_1m.empty:
        return pd.DataFrame()
    df = df_1m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    resampled = df.resample(timeframe).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
    return resampled


def analyze_candlestick_price_action(
    df: pd.DataFrame,
    df_intraday_1m: Optional[pd.DataFrame] = None,
    vwap: Optional[float] = None,
    lookback: int = 20,
) -> Dict[str, Any]:
    """
    Evaluate multi-candle confirmation, support/resistance context, and buyer/seller psychology.
    Enforces:
    1. Wait for Confirmation (never boost an unconfirmed single reversal candle or Doji)
    2. Context Matters (reversal reliability at Support/Resistance vs random mid-range)
    3. Multi-Candle Patterns (Morning Star, Bullish Engulfing, Confirmed Hammer, Evening Star, Bearish Engulfing)
    4. Optional live 5m intraday confirmation during trading hours
    """
    if df is None or df.empty:
        return {
            "candle_pattern": "NO_DATA",
            "candle_category": "INDECISION",
            "control": "CONTESTED",
            "close_position": 0.5,
            "confirmed": False,
            "at_support": False,
            "at_resistance": False,
            "support_level": None,
            "resistance_level": None,
            "intraday_5m_signal": None,
            "price_action_bias": "NEUTRAL",
            "score_adjustment": 0.0,
            "summary": "Insufficient candle data",
        }

    # Build last up to 3 completed candles (c1 newest, c2 prev, c3 two bars back)
    bars = df.tail(3)
    c_list = [
        compute_candle_anatomy(
            _scalar(row["Open"]),
            _scalar(row["High"]),
            _scalar(row["Low"]),
            _scalar(row["Close"]),
        )
        for _, row in bars.iterrows()
    ]
    c1 = c_list[-1]
    c2 = c_list[-2] if len(c_list) >= 2 else None
    c3 = c_list[-3] if len(c_list) >= 3 else None

    support_level, resistance_level = compute_support_resistance_levels(df, lookback=lookback)
    curr_low = c1["low"]
    curr_high = c1["high"]
    curr_close = c1["close"]

    # Context check: Near Support (or VWAP support) vs Stalling at Resistance
    at_support = False
    if support_level and support_level > 0:
        min_low = min(curr_low, c2["low"] if c2 else curr_low)
        if abs(min_low - support_level) / support_level <= 0.012 or abs(curr_close - support_level) / support_level <= 0.012:
            at_support = True
    if vwap and vwap > 0 and curr_close >= vwap and (curr_close - vwap) / vwap <= 0.008 and c1["is_bullish"]:
        at_support = True

    breakout_above_resistance = bool(resistance_level and curr_close > resistance_level * 1.002 and c1["is_bullish"])
    at_resistance = False
    if resistance_level and resistance_level > 0 and not breakout_above_resistance:
        max_high = max(curr_high, c2["high"] if c2 else curr_high)
        if abs(max_high - resistance_level) / resistance_level <= 0.010 and curr_close <= resistance_level * 1.002:
            at_resistance = True

    # Multi-candle pattern & confirmation detection
    pattern = c1["candle_type"]
    confirmed = False
    bias = "NEUTRAL"
    score_adj = 0.0

    # 1. Three-candle Morning Star (bearish c3 -> small/hammer c2 -> strong bullish c1 above c3 midpoint)
    c3_mid = ((c3["open"] + c3["close"]) / 2.0) if c3 else 0.0
    if (
        c3 is not None and c2 is not None
        and c3["is_bearish"] and c3["body_ratio"] >= 0.45
        and c2["body_ratio"] <= 0.35
        and c1["is_bullish"] and c1["close"] >= c3_mid and c1["close_position"] >= 0.60
    ):
        pattern = "MORNING_STAR"
        confirmed = True
        bias = "BULLISH"
        score_adj += 6.0 if at_support else 4.0

    # 2. Three-candle Evening Star (bullish c3 -> small/shooting-star c2 -> bearish c1 below c3 midpoint)
    elif (
        c3 is not None and c2 is not None
        and c3["is_bullish"] and c3["body_ratio"] >= 0.45
        and c2["body_ratio"] <= 0.35
        and c1["is_bearish"] and c1["close"] <= c3_mid and c1["close_position"] <= 0.40
    ):
        pattern = "EVENING_STAR"
        confirmed = True
        bias = "BEARISH"
        score_adj -= 9.0

    # 3. Bullish Engulfing (2 candles: c2 bearish, c1 bullish body engulfs c2 body and closes near high)
    elif (
        c2 is not None
        and c2["is_bearish"] and c1["is_bullish"]
        and c1["open"] <= c2["close"] * 1.002
        and c1["close"] >= c2["open"]
        and c1["close_position"] >= 0.65
    ):
        pattern = "BULLISH_ENGULFING"
        confirmed = True
        bias = "BULLISH"
        score_adj += 5.5 if at_support else 3.5

    # 4. Bearish Engulfing (2 candles: c2 bullish, c1 bearish body engulfs c2 body)
    elif (
        c2 is not None
        and c2["is_bullish"] and c1["is_bearish"]
        and c1["open"] >= c2["close"] * 0.998
        and c1["close"] <= c2["open"]
        and c1["close_position"] <= 0.35
    ):
        pattern = "BEARISH_ENGULFING"
        confirmed = True
        bias = "BEARISH"
        score_adj -= 9.0

    # 5. Confirmed Hammer (c2 was Hammer reversal AND c1 confirms by closing bullish above c2 close/high)
    elif (
        c2 is not None
        and c2["candle_type"] == "HAMMER"
        and c1["is_bullish"] and c1["close"] > c2["close"] and c1["close_position"] >= 0.60
    ):
        pattern = "CONFIRMED_HAMMER_AT_SUPPORT" if at_support else "CONFIRMED_HAMMER"
        confirmed = True
        bias = "BULLISH"
        score_adj += 6.0 if at_support else 3.0

    # 6. Confirmed Shooting Star / Bearish Rejection at Resistance
    elif (
        c2 is not None
        and c2["candle_type"] == "SHOOTING_STAR"
        and c1["is_bearish"] and c1["close"] < c2["close"]
    ):
        pattern = "CONFIRMED_SHOOTING_STAR_AT_RESISTANCE" if at_resistance else "CONFIRMED_SHOOTING_STAR"
        confirmed = True
        bias = "BEARISH"
        score_adj -= 9.0

    # 7. Bullish Momentum Candle (Marubozu / strong buyer close following constructive setup)
    elif c1["candle_type"] in ("BULLISH_MOMENTUM", "BULLISH_CLOSE_HIGH"):
        prior_bullish_ok = (c2 is None) or (c1["close"] >= c2["close"])
        pattern = "BREAKOUT_MOMENTUM" if breakout_above_resistance else c1["candle_type"]
        confirmed = bool(prior_bullish_ok and c1["close_position"] >= 0.70)
        bias = "BULLISH"
        if confirmed:
            score_adj += 4.5 if (breakout_above_resistance or at_support) else 3.0
        else:
            score_adj += 1.0

    # 8. Unconfirmed Single Reversal / Indecision / Bearish Momentum
    elif c1["candle_type"] == "HAMMER":
        # Video rule: "Never enter a trade based on a single candle. Always wait for confirmation."
        pattern = "UNCONFIRMED_HAMMER"
        confirmed = False
        bias = "WAIT_FOR_CONFIRMATION"
        score_adj -= 2.0  # Do not chase before next confirmation candle
    elif c1["candle_type"] == "SHOOTING_STAR":
        pattern = "SHOOTING_STAR_AT_RESISTANCE" if at_resistance else "SHOOTING_STAR_REJECTION"
        confirmed = False
        bias = "BEARISH"
        score_adj -= 7.5 if at_resistance else 5.0
    elif c1["category"] == "INDECISION":
        pattern = c1["candle_type"]
        confirmed = False
        bias = "INDECISION"
        score_adj -= 3.5
    elif c1["candle_type"] in ("BEARISH_MOMENTUM", "BEARISH_CLOSE_LOW"):
        pattern = c1["candle_type"]
        confirmed = True
        bias = "BEARISH"
        score_adj -= 8.0

    # Context check: Stalling right under resistance without breakout
    if at_resistance and bias != "BEARISH" and not breakout_above_resistance:
        score_adj -= 2.5

    # Intraday 5-minute multi-candle confirmation (during live trading hours)
    intraday_5m_signal = None
    if df_intraday_1m is not None and not df_intraday_1m.empty:
        df_5m = resample_intraday_candles(df_intraday_1m, "5min")
        if len(df_5m) >= 2:
            b1 = df_5m.iloc[-1]
            b2 = df_5m.iloc[-2]
            a1 = compute_candle_anatomy(_scalar(b1["Open"]), _scalar(b1["High"]), _scalar(b1["Low"]), _scalar(b1["Close"]))
            a2 = compute_candle_anatomy(_scalar(b2["Open"]), _scalar(b2["High"]), _scalar(b2["Low"]), _scalar(b2["Close"]))
            if a1["control"] == "BUYERS" and a1["close"] >= a2["close"]:
                intraday_5m_signal = f"5m {a1['candle_type']} (Buyers {int(a1['close_position']*100)}%)"
                score_adj += 1.5
            elif a1["control"] == "SELLERS" or a1["candle_type"] == "SHOOTING_STAR":
                intraday_5m_signal = f"5m {a1['candle_type']} (Sellers Pressure)"
                score_adj -= 4.0
                if bias == "BULLISH":
                    confirmed = False  # Live 5m candle shows sellers stepping in
            else:
                intraday_5m_signal = f"5m {a1['candle_type']} (Indecision)"

    score_adj = round(max(-12.0, min(8.0, score_adj)), 1)

    ctx_notes = []
    if at_support and support_level:
        ctx_notes.append(f"At Support ₹{support_level:.2f}")
    if breakout_above_resistance and resistance_level:
        ctx_notes.append(f"Breakout > ₹{resistance_level:.2f}")
    elif at_resistance and resistance_level:
        ctx_notes.append(f"Near Resistance ₹{resistance_level:.2f}")
    conf_label = "Confirmed" if confirmed else "Wait Confirmation"
    ctrl_pct = int(round(c1["close_position"] * 100))
    summary = f"{pattern} ({conf_label} | {c1['control']} {ctrl_pct}% Close-Pos)"
    if ctx_notes:
        summary += " | " + ", ".join(ctx_notes)
    if intraday_5m_signal:
        summary += f" | {intraday_5m_signal}"

    return {
        "candle_pattern": pattern,
        "candle_category": c1["category"],
        "control": c1["control"],
        "close_position": c1["close_position"],
        "body_ratio": c1["body_ratio"],
        "upper_wick_ratio": c1["upper_wick_ratio"],
        "lower_wick_ratio": c1["lower_wick_ratio"],
        "confirmed": confirmed,
        "at_support": at_support,
        "at_resistance": at_resistance,
        "breakout_above_resistance": breakout_above_resistance,
        "support_level": support_level,
        "resistance_level": resistance_level,
        "intraday_5m_signal": intraday_5m_signal,
        "price_action_bias": bias,
        "score_adjustment": score_adj,
        "summary": summary,
    }


def evaluate_candlestick_entry_signal(
    df_1m: pd.DataFrame,
    support_level: Optional[float] = None,
    resistance_level: Optional[float] = None,
    max_intraday_chase_pct: float = 1.8,
) -> Dict[str, Any]:
    """
    Determine the exact optimal intraday entry point & whether to place the Buy order NOW
    based on completed 5-minute candlestick confirmation, buyer control, and S/R/VWAP context.

    Returns:
      - should_enter (bool): True only when a confirmed bullish setup closes at optimal point
      - entry_price (float|None): Exact order execution price when should_enter=True
      - entry_time (str|None): IST HH:MM timestamp of confirming candle close
      - ideal_entry_price (float|None): Target trigger level to watch while waiting
      - entry_pattern (str): Detected candle pattern state
      - entry_reason (str): Human-readable justification for Telegram & reports
    """
    if df_1m is None or df_1m.empty:
        return {
            "should_enter": False,
            "entry_price": None,
            "entry_time": None,
            "ideal_entry_price": None,
            "entry_pattern": "NO_INTRADAY_BARS",
            "entry_reason": "Waiting for live intraday market candles to form before placing order",
        }

    df = df_1m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    day_open = _scalar(df["Open"].iloc[0])
    day_low = float(df["Low"].min())
    last_ts = df.index[-1]
    last_close = _scalar(df["Close"].iloc[-1])

    # Compute intraday VWAP
    if "Volume" in df.columns and float(df["Volume"].sum()) > 0:
        vwap = float((df["Close"] * df["Volume"]).sum() / float(df["Volume"].sum()))
    else:
        vwap = day_open

    df_5m = resample_intraday_candles(df, "5min")
    # Exclude currently forming partial 5-minute candle in live 1m stream (wait for candle close!)
    if len(df_5m) >= 3 and len(df) >= 2:
        step_secs = (df.index[-1] - df.index[-2]).total_seconds()
        since_bucket_secs = (df.index[-1] - df_5m.index[-1]).total_seconds()
        if step_secs <= 120 and df.index[-1].minute % 5 != 4 and since_bucket_secs < 240:
            df_5m = df_5m.iloc[:-1]

    if len(df_5m) < 2:
        # Never enter on a single incomplete opening candle
        cur_high = round(float(df["High"].max()), 2)
        return {
            "should_enter": False,
            "entry_price": None,
            "entry_time": None,
            "ideal_entry_price": round(max(cur_high, vwap), 2),
            "entry_pattern": "WAIT_MULTI_CANDLE",
            "entry_reason": f"Waiting for at least 2 completed 5m candles to confirm trend above ₹{max(cur_high, vwap):.2f}",
        }

    bars = df_5m.tail(3)
    c_list = [
        compute_candle_anatomy(_scalar(r["Open"]), _scalar(r["High"]), _scalar(r["Low"]), _scalar(r["Close"]))
        for _, r in bars.iterrows()
    ]
    c1 = c_list[-1]
    c2 = c_list[-2]
    c3 = c_list[-3] if len(c_list) >= 3 else None

    exec_price = round(c1["close"], 2)
    # Use exact timestamp of confirming bar end (bucket start + 4m or last_ts)
    if len(df_1m) >= 2 and (df.index[-1] - df.index[-2]).total_seconds() <= 120:
        bucket_end_bars = df[df.index >= df_5m.index[-1]]
        bucket_end_bars = bucket_end_bars[bucket_end_bars.index < df_5m.index[-1] + pd.Timedelta(minutes=5)]
        confirm_ts = bucket_end_bars.index[-1] if not bucket_end_bars.empty else last_ts
    else:
        confirm_ts = df_5m.index[-1]
    entry_time_str = confirm_ts.strftime("%H:%M") if hasattr(confirm_ts, "strftime") else None

    gain_from_open_pct = ((exec_price - day_open) / day_open * 100.0) if day_open > 0 else 0.0
    above_vwap = exec_price >= vwap * 0.999
    not_chasing = gain_from_open_pct <= max_intraday_chase_pct

    # Anchor proximity to Support / VWAP / Session Low
    anchors = [vwap, day_low]
    if support_level and support_level > 0:
        anchors.append(support_level)
    near_support = any(abs(c2["low"] - a) / a <= 0.008 or abs(c1["low"] - a) / a <= 0.008 for a in anchors if a > 0)

    # Check immediate overhead resistance stall (reject entering right below resistance unless closing above it)
    blocked_at_resistance = bool(
        resistance_level
        and resistance_level > exec_price >= resistance_level * 0.9985
    )

    ideal_trigger = round(max(c1["high"], vwap), 2)

    if blocked_at_resistance:
        return {
            "should_enter": False,
            "entry_price": None,
            "entry_time": None,
            "ideal_entry_price": round(resistance_level * 1.001, 2),
            "entry_pattern": "WAIT_RESISTANCE_BREAKOUT",
            "entry_reason": f"Price stalling right below Resistance ₹{resistance_level:.2f}; waiting for confirmed breakout close above ₹{resistance_level:.2f}",
        }

    # Case 1: Confirmed Hammer Reversal (c2 Hammer/long lower rejection + c1 bullish close above c2 & VWAP)
    c2_hammer_like = c2["candle_type"] == "HAMMER" or (c2["lower_wick_ratio"] >= 0.50 and c2["body_ratio"] <= 0.40)
    if c2_hammer_like and c1["is_bullish"] and c1["close"] > c2["close"] and c1["close_position"] >= 0.65 and above_vwap and not_chasing:
        ctx = "at Support/VWAP" if near_support else "above VWAP"
        return {
            "should_enter": True,
            "entry_price": exec_price,
            "entry_time": entry_time_str,
            "ideal_entry_price": exec_price,
            "entry_pattern": "5m_CONFIRMED_HAMMER",
            "entry_reason": f"Optimal Entry: 5m Hammer {ctx} confirmed by bullish close @ ₹{exec_price:.2f} (Buyers {int(c1['close_position']*100)}%)",
        }

    # Case 2: 3-Candle Morning Star Entry
    c3_mid = ((c3["open"] + c3["close"]) / 2.0) if c3 else 0.0
    if (
        c3 is not None and c3["is_bearish"] and c3["body_ratio"] >= 0.40
        and c2["body_ratio"] <= 0.38
        and c1["is_bullish"] and c1["close"] >= c3_mid and c1["close_position"] >= 0.60
        and above_vwap and not_chasing
    ):
        return {
            "should_enter": True,
            "entry_price": exec_price,
            "entry_time": entry_time_str,
            "ideal_entry_price": exec_price,
            "entry_pattern": "5m_MORNING_STAR",
            "entry_reason": f"Optimal Entry: 5m Morning Star reversal confirmed @ ₹{exec_price:.2f} above VWAP",
        }

    # Case 3: 2-Candle Bullish Engulfing Entry
    if (
        c2["is_bearish"] and c1["is_bullish"]
        and c1["open"] <= c2["close"] * 1.002 and c1["close"] >= c2["open"]
        and c1["close_position"] >= 0.65 and above_vwap and not_chasing
    ):
        return {
            "should_enter": True,
            "entry_price": exec_price,
            "entry_time": entry_time_str,
            "ideal_entry_price": exec_price,
            "entry_pattern": "5m_BULLISH_ENGULFING",
            "entry_reason": f"Optimal Entry: 5m Bullish Engulfing confirmed @ ₹{exec_price:.2f} (Buyers {int(c1['close_position']*100)}%)",
        }

    # Case 4: Confirmed Momentum Breakout Above Prior 5m High & VWAP (no chasing)
    if (
        c1["candle_type"] in ("BULLISH_MOMENTUM", "BULLISH_CLOSE_HIGH")
        and c1["close_position"] >= 0.70
        and c1["close"] > c2["high"]
        and above_vwap and not_chasing
    ):
        return {
            "should_enter": True,
            "entry_price": exec_price,
            "entry_time": entry_time_str,
            "ideal_entry_price": exec_price,
            "entry_pattern": "5m_MOMENTUM_CONFIRMATION",
            "entry_reason": f"Optimal Entry: 5m Bullish Momentum broke prior high ₹{c2['high']:.2f} ➔ ₹{exec_price:.2f} above VWAP",
        }

    # Not yet optimal — specify exact confirmation trigger to wait for
    if c1["candle_type"] == "HAMMER":
        reason = f"Unconfirmed 5m Hammer @ ₹{c1['close']:.2f} — wait for next 5m candle to close bullish above ₹{c1['high']:.2f}"
        pat = "WAIT_HAMMER_CONFIRMATION"
    elif c1["category"] == "INDECISION":
        reason = f"5m {c1['candle_type']} Indecision — wait for directional bullish close above ₹{ideal_trigger:.2f}"
        pat = f"WAIT_{c1['candle_type']}_CONFIRMATION"
    elif not above_vwap:
        reason = f"Below VWAP (₹{vwap:.2f}) — wait for buyer reclaim & 5m bullish close above ₹{ideal_trigger:.2f}"
        pat = "WAIT_VWAP_RECLAIM"
    elif not not_chasing:
        reason = f"Extended +{gain_from_open_pct:.2f}% from open — wait for pullback/support hold near VWAP ₹{vwap:.2f}"
        pat = "WAIT_PULLBACK_TO_VWAP"
        ideal_trigger = round(vwap, 2)
    else:
        reason = f"Wait for 5m bullish candle confirmation closing above ₹{c1['high']:.2f}"
        pat = "WAIT_CANDLE_CONFIRMATION"

    return {
        "should_enter": False,
        "entry_price": None,
        "entry_time": None,
        "ideal_entry_price": ideal_trigger,
        "entry_pattern": pat,
        "entry_reason": reason,
    }
