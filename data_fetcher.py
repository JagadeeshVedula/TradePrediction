import yfinance as yf
import pandas as pd
import numpy as np
import datetime
from zoneinfo import ZoneInfo
from typing import Dict, Any, Tuple, Optional
from config import (
    MAX_STOCK_PRICE,
    PROFIT_TARGET_INR,
    STOP_LOSS_INR,
    PRE_10AM_PROFIT_TARGET_INR,
    TRAILING_SL_PUSH_INR,
    TRAILING_SL_STEP_INR,
    PROFIT_TARGET_PCT,
    STOP_LOSS_PCT,
    PRE_10AM_DISASTER_STOP_PCT,
    ENTRY_CUTOFF_TIME_IST,
    compute_trade_risk_levels,
)

def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators and predictive feature set on stock dataframe."""
    df = df.copy()
    
    # Ensure correct column names from yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df['Close']
    high = df['High']
    low = df['Low']
    open_p = df['Open']
    volume = df['Volume']

    # 1. RSI (14)
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df['rsi_14'] = 100 - (100 / (1 + rs))

    # 2. MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # 3. Moving Averages
    df['ema_9_diff'] = (close - close.ewm(span=9, adjust=False).mean()) / close * 100
    df['ema_20_diff'] = (close - close.ewm(span=20, adjust=False).mean()) / close * 100
    df['sma_50_diff'] = (close - close.rolling(window=50).mean()) / close * 100

    # 4. Volatility & ATR
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr_pct'] = (tr.rolling(14).mean() / close) * 100

    # 5. Volume & liquidity indicators (20-day avg traded turnover in Rs. Crores)
    vol_sma20 = volume.rolling(window=20).mean()
    df['volume_ratio'] = volume / (vol_sma20 + 1e-9)
    df['avg_turnover_cr'] = (close * volume).rolling(window=20).mean() / 1e7

    # 6. Price Momentum
    df['momentum_1d'] = close.pct_change(1) * 100
    df['momentum_3d'] = close.pct_change(3) * 100
    df['momentum_5d'] = close.pct_change(5) * 100
    df['gap_pct'] = (open_p - close.shift(1)) / (close.shift(1) + 1e-9) * 100
    df['intraday_range'] = (high - low) / (low + 1e-9) * 100

    # Target variables for ML model training:
    # Align training label with intraday target-before-stop strategy (not just Open->Close)
    next_open = open_p.shift(-1)
    next_high_pct = ((high.shift(-1) - next_open) / (next_open + 1e-9)) * 100
    next_low_pct = ((low.shift(-1) - next_open) / (next_open + 1e-9)) * 100
    df['target_daily_gain'] = ((close.shift(-1) - next_open) / (next_open + 1e-9)) * 100
    df['target_max_gain'] = next_high_pct

    sl_pct = -(STOP_LOSS_PCT * 100.0)
    tgt_pct = PROFIT_TARGET_PCT * 100.0
    # Clean win (1.0) if target hit without initial SL breach; risk-adjusted gain otherwise
    df['target_clean_win'] = np.where((next_high_pct >= tgt_pct) & (next_low_pct > sl_pct), 1.0, 0.0)
    df['target_risk_adj_gain'] = np.where(
        (next_low_pct <= sl_pct) & (next_high_pct < tgt_pct),
        sl_pct,
        np.where(
            (next_low_pct <= sl_pct) & (next_high_pct >= tgt_pct),
            0.5 * tgt_pct + 0.5 * sl_pct,
            np.clip(next_high_pct, sl_pct, 3.5)
        )
    )

    return df

FEATURE_COLUMNS = [
    'rsi_14', 'macd', 'macd_signal', 'macd_hist',
    'ema_9_diff', 'ema_20_diff', 'sma_50_diff',
    'atr_pct', 'volume_ratio', 'momentum_1d',
    'momentum_3d', 'momentum_5d', 'gap_pct', 'intraday_range'
]

def normalize_ticker(ticker: str) -> str:
    """Ensure Indian stock tickers have proper NSE (.NS) or BSE (.BO) suffix."""
    ticker = ticker.strip().upper()
    if not (ticker.endswith('.NS') or ticker.endswith('.BO')):
        return f"{ticker}.NS"
    return ticker

def _to_scalar(val) -> float:
    """Safely convert pandas Series, numpy array, or scalar to float."""
    if hasattr(val, 'iloc'):
        val = val.iloc[0]
    elif isinstance(val, (np.ndarray, list)):
        val = val[0]
    return float(val)

def extract_entry_time_from_prediction(pred: Dict[str, Any], date_str: str) -> Optional[str]:
    """
    Extract effective IST entry time (HH:MM) for a trade from prediction metadata.
    Falls back cleanly to created_at converted to IST when created on the same date_str.
    """
    raw_et = pred.get('entry_time')
    if raw_et and isinstance(raw_et, str) and ":" in raw_et:
        clean_et = raw_et.strip()[:5]
        try:
            t_obj = datetime.datetime.strptime(clean_et, "%H:%M").time()
            # Clamp pre-market entry time to market open 09:15
            if t_obj < datetime.time(9, 15):
                return "09:15"
            return clean_et
        except ValueError:
            pass

    created_at = pred.get('created_at')
    if created_at and isinstance(created_at, str):
        try:
            ist = ZoneInfo("Asia/Kolkata")
            ts_str = created_at.strip().replace("Z", "+00:00")
            # Handle SQLite 'YYYY-MM-DD HH:MM:SS' (UTC) vs ISO timestamps
            if "T" not in ts_str and "+" not in ts_str and len(ts_str) == 19:
                dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
            else:
                dt = datetime.datetime.fromisoformat(ts_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.timezone.utc)
            dt_ist = dt.astimezone(ist)
            if dt_ist.strftime("%Y-%m-%d") == date_str:
                t_obj = dt_ist.time()
                if t_obj < datetime.time(9, 15):
                    return "09:15"
                if t_obj <= datetime.time(15, 30):
                    return dt_ist.strftime("%H:%M")
        except Exception:
            pass

    return None


_BATCH_DAILY_CACHE: Dict[str, pd.DataFrame] = {}
_BATCH_1M_CACHE: Dict[str, pd.DataFrame] = {}


def prefetch_universe_market_data(tickers: list) -> None:
    """
    Batch-download 6mo 1d and (during trading hours) 1d 1m bars for all candidate tickers
    so scanning 80+ sub-Rs. 500 stocks runs in ~5 seconds instead of 160 sequential requests.
    """
    global _BATCH_DAILY_CACHE, _BATCH_1M_CACHE
    _BATCH_DAILY_CACHE = {}
    _BATCH_1M_CACHE = {}
    if not tickers:
        return

    norm_tickers = list(dict.fromkeys(normalize_ticker(t) for t in tickers))
    ist = ZoneInfo("Asia/Kolkata")
    now_ist = datetime.datetime.now(ist)
    is_trading_hours = (
        now_ist.weekday() < 5
        and (now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 15))
        and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute <= 30))
    )

    try:
        bulk_1d = yf.download(norm_tickers, period="6mo", interval="1d", group_by="ticker", progress=False)
        eligible_for_1m = []
        if not bulk_1d.empty:
            for t in norm_tickers:
                try:
                    t_df = bulk_1d[t].dropna(how="all") if isinstance(bulk_1d.columns, pd.MultiIndex) else bulk_1d
                    if not t_df.empty and len(t_df) >= 35:
                        _BATCH_DAILY_CACHE[t] = t_df.copy()
                        last_c = _to_scalar(t_df["Close"].iloc[-1])
                        if MAX_STOCK_PRICE is None or pd.isna(last_c) or last_c < MAX_STOCK_PRICE * 1.15:
                            eligible_for_1m.append(t)
                except Exception:
                    continue

        if is_trading_hours and eligible_for_1m:
            bulk_1m = yf.download(eligible_for_1m, period="1d", interval="1m", group_by="ticker", progress=False)
            if not bulk_1m.empty:
                for t in eligible_for_1m:
                    try:
                        t_1m = bulk_1m[t].dropna(how="all") if isinstance(bulk_1m.columns, pd.MultiIndex) else bulk_1m
                        if not t_1m.empty:
                            _BATCH_1M_CACHE[t] = t_1m.copy()
                    except Exception:
                        continue
    except Exception:
        pass


def fetch_latest_ticker_features(ticker: str, lookback_days: int = 120) -> Optional[Dict[str, Any]]:
    """
    Fetch latest data for an Indian stock ticker and extract latest feature row + live buy price.
    During active NSE trading hours (09:15-15:30 IST), incorporates live 1-minute intraday bars up to
    the trigger time (e.g. 10:00 AM) so Buy Price is exact live market price (not day open) and
    partial intraday volume is projected to full-day pace for accurate volume surge detection.
    """
    ticker = normalize_ticker(ticker)
    ist = ZoneInfo("Asia/Kolkata")
    now_ist = datetime.datetime.now(ist)
    today_str = now_ist.strftime('%Y-%m-%d')
    is_trading_hours = (
        now_ist.weekday() < 5
        and (now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 15))
        and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute <= 30))
    )

    try:
        if ticker in _BATCH_DAILY_CACHE:
            df = _BATCH_DAILY_CACHE[ticker].copy()
        else:
            df = yf.download(ticker, period="6mo", interval="1d", progress=False)
        if df.empty or len(df) < 35:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        buy_price = None
        day_open = None
        day_high = None
        day_low = None
        intraday_gain_pct = None
        above_vwap = None
        vwap = None
        today_1m = pd.DataFrame()
        prelim_close = _to_scalar(df['Close'].iloc[-1])

        # Skip fetching 1m bars if stock is well above MAX_STOCK_PRICE (< Rs. 500)
        within_price_band = (MAX_STOCK_PRICE is None) or pd.isna(prelim_close) or (prelim_close < MAX_STOCK_PRICE * 1.15)
        if not within_price_band:
            return None

        # During live market hours, inspect 1m intraday bars
        if is_trading_hours:
            try:
                if ticker in _BATCH_1M_CACHE:
                    df_1m = _BATCH_1M_CACHE[ticker].copy()
                else:
                    df_1m = yf.download(ticker, period="1d", interval="1m", progress=False)
                if not df_1m.empty:
                    if isinstance(df_1m.columns, pd.MultiIndex):
                        df_1m.columns = df_1m.columns.get_level_values(0)
                    df_1m.index = pd.to_datetime(df_1m.index)
                    if df_1m.index.tz is None:
                        df_1m.index = df_1m.index.tz_localize(ist)
                    else:
                        df_1m.index = df_1m.index.tz_convert(ist)

                    today_1m = df_1m[df_1m.index.strftime('%Y-%m-%d') == today_str]
                    if not today_1m.empty:
                        buy_price = round(_to_scalar(today_1m['Close'].iloc[-1]), 2)
                        intraday_open = round(_to_scalar(today_1m['Open'].iloc[0]), 2)
                        intraday_high = round(float(today_1m['High'].max()), 2)
                        intraday_low = round(float(today_1m['Low'].min()), 2)
                        intraday_vol = float(today_1m['Volume'].sum()) if 'Volume' in today_1m.columns else 0.0

                        day_open = intraday_open
                        day_high = intraday_high
                        day_low = intraday_low

                        if intraday_open > 0:
                            intraday_gain_pct = round(((buy_price - intraday_open) / intraday_open) * 100, 2)

                        if 'Volume' in today_1m.columns and intraday_vol > 0:
                            vwap = float((today_1m['Close'] * today_1m['Volume']).sum() / intraday_vol)
                            above_vwap = bool(buy_price >= vwap)
                        else:
                            above_vwap = bool(buy_price >= intraday_open)

                        # Synchronize daily dataframe with live intraday state & capped projected volume pace
                        elapsed_mins = max(15.0, min(375.0, (now_ist.hour * 60 + now_ist.minute) - (9 * 60 + 15)))
                        scale_factor = min(4.0, 375.0 / elapsed_mins)
                        projected_vol = intraday_vol * scale_factor

                        df['Close'] = df['Close'].astype(float)
                        df['High'] = df['High'].astype(float)
                        df['Low'] = df['Low'].astype(float)
                        df['Volume'] = df['Volume'].astype(float)
                        df_idx_dates = pd.to_datetime(df.index).strftime('%Y-%m-%d')
                        if df_idx_dates[-1] == today_str:
                            last_idx = df.index[-1]
                            df.loc[last_idx, 'Close'] = float(buy_price)
                            day_high = round(float(max(_to_scalar(df.loc[last_idx, 'High']), intraday_high)), 2)
                            day_low = round(float(min(_to_scalar(df.loc[last_idx, 'Low']), intraday_low)), 2)
                            df.loc[last_idx, 'High'] = float(day_high)
                            df.loc[last_idx, 'Low'] = float(day_low)
                            raw_vol = _to_scalar(df.loc[last_idx, 'Volume'])
                            eff_vol = raw_vol * scale_factor if raw_vol > 0 else projected_vol
                            if eff_vol > 0:
                                df.loc[last_idx, 'Volume'] = float(eff_vol)
                        elif df_idx_dates[-1] < today_str and projected_vol > 0:
                            new_idx = pd.Timestamp(today_str)
                            if getattr(df.index, 'tz', None) is not None:
                                new_idx = new_idx.tz_localize(df.index.tz)
                            new_row = pd.DataFrame({
                                'Open': [intraday_open],
                                'High': [intraday_high],
                                'Low': [intraday_low],
                                'Close': [buy_price],
                                'Volume': [projected_vol]
                            }, index=[new_idx])
                            df = pd.concat([df, new_row])
            except Exception:
                pass

        # Fallback for buy_price: real-time fast_info last_price -> latest Close -> latest Open
        if not buy_price or buy_price <= 0:
            try:
                fast_p = getattr(yf.Ticker(ticker).fast_info, 'last_price', None)
                if fast_p and float(fast_p) > 0 and not pd.isna(fast_p):
                    buy_price = round(float(fast_p), 2)
            except Exception:
                pass

        if not buy_price or buy_price <= 0:
            close_p = _to_scalar(df['Close'].iloc[-1])
            if not pd.isna(close_p) and close_p > 0:
                buy_price = round(close_p, 2)
        if not buy_price or buy_price <= 0:
            buy_price = round(_to_scalar(df['Open'].iloc[-1]), 2)

        if day_open is None or day_open <= 0:
            open_p = _to_scalar(df['Open'].iloc[-1])
            day_open = round(open_p, 2) if (not pd.isna(open_p) and open_p > 0) else buy_price
        if day_high is None or day_high <= 0:
            high_p = _to_scalar(df['High'].iloc[-1])
            day_high = round(max(buy_price, high_p), 2) if (not pd.isna(high_p) and high_p > 0) else buy_price
        if day_low is None or day_low <= 0:
            low_p = _to_scalar(df['Low'].iloc[-1])
            day_low = round(min(buy_price, low_p), 2) if (not pd.isna(low_p) and low_p > 0) else buy_price

        df_ind = compute_technical_indicators(df)
        df_clean = df_ind.dropna(subset=FEATURE_COLUMNS)
        if df_clean.empty:
            return None

        latest_row = df_clean.iloc[-1]
        features = {col: _to_scalar(latest_row[col]) for col in FEATURE_COLUMNS}
        avg_turnover_cr = round(_to_scalar(latest_row['avg_turnover_cr']), 2) if 'avg_turnover_cr' in latest_row else None

        from candlestick_analyzer import analyze_candlestick_price_action, evaluate_candlestick_entry_signal
        price_action = analyze_candlestick_price_action(
            df,
            df_intraday_1m=today_1m if not today_1m.empty else None,
            vwap=vwap,
        )
        entry_candle_signal = (
            evaluate_candlestick_entry_signal(
                today_1m,
                support_level=price_action.get('support_level'),
                resistance_level=price_action.get('resistance_level'),
            )
            if not today_1m.empty
            else None
        )

        if is_trading_hours:
            entry_time = now_ist.strftime('%H:%M')
        elif now_ist.weekday() < 5 and (now_ist.hour < 9 or (now_ist.hour == 9 and now_ist.minute < 15)):
            entry_time = "09:15"
        else:
            entry_time = "15:30"

        return {
            'ticker': ticker,
            'starting_price': buy_price,
            'buy_price': buy_price,
            'day_open': day_open,
            'day_high': day_high,
            'day_low': day_low,
            'entry_time': entry_time,
            'intraday_gain_pct': intraday_gain_pct,
            'above_vwap': above_vwap,
            'avg_turnover_cr': avg_turnover_cr,
            'price_action': price_action,
            'entry_candle_signal': entry_candle_signal,
            'features': features,
            'date': str(latest_row.name.strftime('%Y-%m-%d')) if hasattr(latest_row.name, 'strftime') else today_str
        }
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def fetch_historical_training_dataset(tickers: list, period: str = "2y") -> Tuple[pd.DataFrame, pd.Series]:
    """Fetch multi-year historical dataset across Indian stock universe for training ML model."""
    all_features = []
    all_targets = []

    for raw_ticker in tickers:
        ticker = normalize_ticker(raw_ticker)
        try:
            df = yf.download(ticker, period=period, interval="1d", progress=False)
            if df.empty or len(df) < 50:
                continue
            
            df_ind = compute_technical_indicators(df)
            target_col = 'target_risk_adj_gain' if 'target_risk_adj_gain' in df_ind.columns else 'target_daily_gain'
            # Drop rows where feature columns or target column is NaN
            df_clean = df_ind.dropna(subset=FEATURE_COLUMNS + [target_col])

            if not df_clean.empty:
                X_part = df_clean[FEATURE_COLUMNS]
                y_part = df_clean[target_col]
                all_features.append(X_part)
                all_targets.append(y_part)
        except Exception as e:
            print(f"Failed loading training history for {ticker}: {e}")

    if not all_features:
        return pd.DataFrame(), pd.Series()

    X_train = pd.concat(all_features, ignore_index=True)
    y_train = pd.concat(all_targets, ignore_index=True)
    return X_train, y_train

def fetch_market_close_actuals(ticker: str, target_date_str: str) -> Optional[Dict[str, Any]]:
    """Fetch actual market close prices and calculate gain/loss for an Indian stock on target date."""
    ticker = normalize_ticker(ticker)
    try:
        df = yf.download(ticker, period="5d", interval="1d", progress=False)
        if df.empty:
            return None
            
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(subset=['Open', 'Close', 'High', 'Low'])
        if df.empty:
            return None

        df.index = pd.to_datetime(df.index)
        matching_rows = df[df.index.strftime('%Y-%m-%d') == target_date_str]

        today_str = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime('%Y-%m-%d')
        now = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))

        if matching_rows.empty:
            # If target date is today and market has not opened yet (before 09:15 AM), do not fallback to yesterday
            if target_date_str == today_str and (now.hour < 9 or (now.hour == 9 and now.minute < 15)):
                return None
            # Fallback to the latest available bar for past dates
            matching_rows = df.iloc[-1:]

        row = matching_rows.iloc[-1]
        open_price = _to_scalar(row['Open'])
        close_price = _to_scalar(row['Close'])
        high_price = _to_scalar(row['High'])
        low_price = _to_scalar(row['Low'])

        actual_gain_pct = round(((close_price - open_price) / open_price) * 100, 2)
        max_gain_pct = round(((high_price - open_price) / open_price) * 100, 2)

        status = "GAIN" if actual_gain_pct > 0 else "FALL"
        if max_gain_pct >= 2.0:
            status = "TARGET_MET"

        return {
            'ticker': ticker,
            'starting_price': round(open_price, 2),
            'close_price': round(close_price, 2),
            'high_price': round(high_price, 2),
            'low_price': round(low_price, 2),
            'actual_gain_pct': actual_gain_pct,
            'max_gain_pct': max_gain_pct,
            'status': status
        }
    except Exception as e:
        print(f"Error fetching market close actuals for {ticker}: {e}")
        return None

def fetch_intraday_1m_data(ticker: str) -> pd.DataFrame:
    """Fetch 1-minute interval intraday stock price bars for current trading session."""
    ticker = normalize_ticker(ticker)
    try:
        df = yf.download(ticker, period="1d", interval="1m", progress=False)
        if df.empty:
            df = yf.download(ticker, period="5d", interval="1m", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        print(f"Error fetching 1m intraday data for {ticker}: {e}")
        return pd.DataFrame()

def compute_trailing_sl_level(
    high_seen: float,
    target_price: float,
    initial_stop_loss: float,
    trailing_sl_push: float,
    trailing_sl_step: float
) -> Tuple[float, int, float]:
    """
    Unified Trailing Stop Loss calculator shared by live tracker and 1-minute evaluator.
    Returns (new_sl, trailing_steps, next_expected_price).
    """
    points_above_target = max(0.0, high_seen - target_price)
    trailing_steps = int(points_above_target / trailing_sl_step) if trailing_sl_step > 0 else 0
    new_sl = round(initial_stop_loss + trailing_sl_push + trailing_steps * trailing_sl_step, 2)
    next_expected = round(target_price + (trailing_steps + 1) * trailing_sl_step, 2)
    return new_sl, trailing_steps, next_expected


def evaluate_intraday_trade_1m(
    ticker: str,
    entry_price: float,
    target_date_str: str,
    target_rupees: float = PROFIT_TARGET_INR,
    stop_loss_rupees: float = STOP_LOSS_INR,
    pre_10am_target_rupees: float = PRE_10AM_PROFIT_TARGET_INR,
    trailing_sl_push: float = TRAILING_SL_PUSH_INR,
    trailing_sl_step: float = TRAILING_SL_STEP_INR,
    entry_time: Optional[str] = None,
    pre_10am_disaster_sl_rupees: Optional[float] = None,
    wait_for_candle_entry: bool = False,
    support_level: Optional[float] = None,
    resistance_level: Optional[float] = None,
    use_adaptive_levels_on_trigger: bool = False
) -> Dict[str, Any]:
    """
    Evaluate intraday price action minute-by-minute against hardened strategy rules:
    - Optional Candlestick Entry Mode (`wait_for_candle_entry=True` or `entry_time='WAIT_CANDLE'`):
      Waits for confirmed 5-minute bullish candlestick entry before placing buy order, then
      re-anchors Target, Stop Loss, and Trailing SL from the exact confirmed entry price & time.
    - Before 10:00 AM IST:
      * Early exit if price reaches pre_10am_target_rupees (EARLY_TARGET_MET).
      * Catastrophic opening-crash protection via pre-10am disaster stop loss (-1.5% / >=1.5x SL).
    - After 10:00 AM IST:
      * When stock reaches target/expected amount: SL pushes forward & steps monotonically with highs.
      * Gap-down stop fills use min(bar_open, current_stop_loss) for realistic slippage.
      * If stock does not reach target: Initial stop loss triggers.
    Returns exact exit price, exit timestamp, exit reason, and per-share P&L.
    """
    ticker = normalize_ticker(ticker)
    ist = ZoneInfo("Asia/Kolkata")
    target_price = round(entry_price + target_rupees, 2)
    early_target_price = round(entry_price + pre_10am_target_rupees, 2)
    initial_stop_loss = round(entry_price - stop_loss_rupees, 2)
    disaster_sl_rs = (
        float(pre_10am_disaster_sl_rupees)
        if pre_10am_disaster_sl_rupees is not None
        else round(max(stop_loss_rupees * 1.5, entry_price * PRE_10AM_DISASTER_STOP_PCT), 2)
    )
    pre10am_disaster_sl = round(entry_price - disaster_sl_rs, 2)
    current_stop_loss = initial_stop_loss
    target_hit = False

    now_ist = datetime.datetime.now(ist)
    today_str = now_ist.strftime('%Y-%m-%d')

    # If target date is today and market has not opened yet (before 09:15 AM IST)
    if target_date_str == today_str and (now_ist.hour < 9 or (now_ist.hour == 9 and now_ist.minute < 15)):
        return {
            'ticker': ticker,
            'entry_price': entry_price,
            'exit_price': entry_price,
            'high_price': entry_price,
            'low_price': entry_price,
            'close_price': entry_price,
            'exit_reason': "MARKET_NOT_OPEN_YET",
            'exit_time': "PENDING (Open @ 09:15)",
            'pnl_per_share': 0.0
        }

    df_1m = fetch_intraday_1m_data(ticker)
    
    # Filter 1m bars for target date (normalizing timestamps to Asia/Kolkata)
    day_bars = pd.DataFrame()
    if not df_1m.empty:
        df_1m.index = pd.to_datetime(df_1m.index)
        if df_1m.index.tz is None:
            df_1m.index = df_1m.index.tz_localize(ist)
        else:
            df_1m.index = df_1m.index.tz_convert(ist)
        day_bars = df_1m[df_1m.index.strftime('%Y-%m-%d') == target_date_str]
        matching_bars = day_bars
        # Only track price action at or after the exact entry/buy timestamp (e.g. 10:00 IST)
        if entry_time and not matching_bars.empty:
            try:
                entry_t_obj = datetime.datetime.strptime(entry_time.strip()[:5], "%H:%M").time()
                matching_bars = matching_bars[matching_bars.index.time >= entry_t_obj]
            except ValueError:
                pass
    else:
        matching_bars = pd.DataFrame()

    full_day_open = round(_to_scalar(day_bars['Open'].iloc[0]), 2) if (not day_bars.empty and 'Open' in day_bars.columns) else entry_price
    full_day_high = round(float(day_bars['High'].max()), 2) if not day_bars.empty else entry_price
    full_day_low = round(float(day_bars['Low'].min()), 2) if not day_bars.empty else entry_price

    needs_candle_wait = wait_for_candle_entry or (
        isinstance(entry_time, str) and entry_time.strip().upper().startswith("WAIT")
    )
    confirmed_entry_time = entry_time
    confirmed_entry_pattern = None

    if needs_candle_wait and not day_bars.empty:
        from candlestick_analyzer import evaluate_candlestick_entry_signal
        triggered_idx = None
        for i in range(len(day_bars)):
            ts_i = day_bars.index[i]
            t_str_i = ts_i.strftime("%H:%M") if hasattr(ts_i, "strftime") else "09:15"
            if t_str_i > ENTRY_CUTOFF_TIME_IST:
                break
            is_5m_close = (
                i == len(day_bars) - 1
                or (day_bars.index[i + 1].minute // 5 != ts_i.minute // 5)
                or (day_bars.index[i + 1].hour != ts_i.hour)
            )
            if not is_5m_close:
                continue
            sig = evaluate_candlestick_entry_signal(
                day_bars.iloc[:i + 1],
                support_level=support_level,
                resistance_level=resistance_level,
            )
            if sig.get("should_enter"):
                entry_price = float(sig["entry_price"])
                confirmed_entry_time = sig.get("entry_time") or t_str_i
                confirmed_entry_pattern = sig.get("entry_pattern")
                if use_adaptive_levels_on_trigger:
                    rl = compute_trade_risk_levels(entry_price)
                    target_rupees = rl["target_rupees"]
                    stop_loss_rupees = rl["stop_loss_rupees"]
                    pre_10am_target_rupees = rl["pre_10am_target_rupees"]
                    trailing_sl_push = rl["trailing_sl_push"]
                    trailing_sl_step = rl["trailing_sl_step"]
                    disaster_sl_rs = rl["pre_10am_disaster_sl_rupees"]
                target_price = round(entry_price + target_rupees, 2)
                early_target_price = round(entry_price + pre_10am_target_rupees, 2)
                initial_stop_loss = round(entry_price - stop_loss_rupees, 2)
                pre10am_disaster_sl = round(entry_price - disaster_sl_rs, 2)
                current_stop_loss = initial_stop_loss
                triggered_idx = i
                break

        if triggered_idx is None:
            close_p = round(_to_scalar(day_bars.iloc[-1]['Close']), 2)
            return {
                'ticker': ticker,
                'entry_price': entry_price,
                'open_price': full_day_open,
                'exit_price': entry_price,
                'high_price': full_day_high,
                'low_price': full_day_low,
                'close_price': close_p,
                'exit_reason': "ORDER_CANCELLED_NO_CONFIRMATION",
                'exit_time': ENTRY_CUTOFF_TIME_IST,
                'entry_time': "WAIT_CANDLE",
                'entry_pattern': None,
                'pnl_per_share': 0.0,
            }

        matching_bars = day_bars.iloc[triggered_idx + 1:]
        if matching_bars.empty:
            matching_bars = day_bars.iloc[triggered_idx:triggered_idx + 1]

    if matching_bars.empty:
        # Only fallback to daily actuals if date is in the past or today's market has closed (>= 15:30 IST)
        is_past_or_closed = (
            target_date_str < today_str
            or (target_date_str == today_str and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 30)))
        )
        daily_actuals = fetch_market_close_actuals(ticker, target_date_str) if is_past_or_closed else None
        if daily_actuals:
            open_p = daily_actuals.get('starting_price', entry_price)
            close_p = daily_actuals['close_price']
            high_p = daily_actuals['high_price']
            low_p = daily_actuals['low_price']

            if high_p >= early_target_price:
                exit_price = early_target_price
                exit_reason = f"EARLY_TARGET_MET (+₹{pre_10am_target_rupees:g})"
            elif high_p >= target_price:
                steps = int(max(0.0, high_p - target_price) / trailing_sl_step) if trailing_sl_step > 0 else 0
                trailing_sl = round(initial_stop_loss + trailing_sl_push + steps * trailing_sl_step, 2)
                # When target reached, position cannot exit below trailing stop loss
                exit_price = max(trailing_sl, close_p)
                pnl_s = round(exit_price - entry_price, 2)
                if exit_price == trailing_sl or close_p <= trailing_sl:
                    exit_reason = f"TARGET_MET_TRAILING_STOP (+₹{pnl_s:g})"
                else:
                    exit_reason = f"TARGET_MET_MARKET_CLOSE (+₹{pnl_s:g})"
            elif low_p <= initial_stop_loss:
                exit_price = initial_stop_loss
                exit_reason = f"STOP_LOSS_HIT (-₹{stop_loss_rupees:g})"
            else:
                exit_price = close_p
                exit_reason = "MARKET_CLOSE"

            pnl_per_share = round(exit_price - entry_price, 2)
            return {
                'ticker': ticker,
                'entry_price': entry_price,
                'open_price': open_p,
                'exit_price': exit_price,
                'high_price': high_p,
                'low_price': low_p,
                'close_price': close_p,
                'exit_reason': exit_reason,
                'exit_time': 'EOD',
                'pnl_per_share': pnl_per_share
            }
        else:
            # Session pending or no bars recorded yet
            return {
                'ticker': ticker,
                'entry_price': entry_price,
                'open_price': full_day_open,
                'exit_price': entry_price,
                'high_price': full_day_high,
                'low_price': full_day_low,
                'close_price': entry_price,
                'exit_reason': "SESSION_PENDING",
                'exit_time': "PENDING",
                'pnl_per_share': 0.0
            }

    exit_price = None
    exit_reason = "MARKET_CLOSE"
    exit_time = "15:30"
    high_seen = entry_price
    low_seen = entry_price

    for idx, row in matching_bars.iterrows():
        bar_open = _to_scalar(row['Open']) if 'Open' in row else _to_scalar(row['Close'])
        bar_high = _to_scalar(row['High'])
        bar_low = _to_scalar(row['Low'])
        bar_close = _to_scalar(row['Close'])
        
        # Convert index timestamp to IST
        idx_dt = idx
        if hasattr(idx, 'tz_convert'):
            if idx.tz is None:
                idx_dt = idx.tz_localize(ist)
            else:
                idx_dt = idx.tz_convert(ist)
        elif hasattr(idx, 'tz_localize'):
            idx_dt = idx.tz_localize('UTC').tz_convert(ist)

        bar_time_obj = idx_dt.time() if hasattr(idx_dt, 'time') else None
        time_str = idx_dt.strftime('%H:%M') if hasattr(idx_dt, 'strftime') else '15:30'

        if bar_high > high_seen:
            high_seen = bar_high
        if bar_low < low_seen:
            low_seen = bar_low

        is_before_10am = bar_time_obj is not None and bar_time_obj < datetime.time(10, 0)

        if is_before_10am:
            # Track if target reached before 10 AM so trailing stop loss is primed for post-10 AM
            if bar_high >= target_price:
                target_hit = True

            # Before 10:00 AM IST: Exit early if pre-10am target reached
            if bar_high >= early_target_price:
                exit_price = early_target_price
                exit_reason = f"EARLY_TARGET_MET (+₹{pre_10am_target_rupees:g})"
                exit_time = time_str
                break

            # Pre-10:00 AM catastrophic crash protection
            if bar_low <= pre10am_disaster_sl or bar_close <= pre10am_disaster_sl:
                exit_price = round(bar_open, 2) if bar_open < pre10am_disaster_sl else pre10am_disaster_sl
                pnl_d = round(exit_price - entry_price, 2)
                exit_reason = f"STOP_LOSS_HIT_PRE10AM (-₹{abs(pnl_d):g})"
                exit_time = time_str
                break
        else:
            # After 10:00 AM IST: Trailing Stop Loss Strategy
            sl_at_bar_start = current_stop_loss
            first_target_hit = False
            if bar_high >= target_price or target_hit:
                if not target_hit:
                    target_hit = True
                    first_target_hit = True

                new_sl, _, _ = compute_trailing_sl_level(
                    high_seen, target_price, initial_stop_loss, trailing_sl_push, trailing_sl_step
                )
                current_stop_loss = max(current_stop_loss, new_sl)

            # Gap-down fill applies when bar opens strictly below active stop loss at bar start
            fill_price = round(bar_open, 2) if bar_open < sl_at_bar_start else current_stop_loss

            # 2. Check Stop Loss Hit
            if target_hit:
                if first_target_hit:
                    if bar_close <= current_stop_loss:
                        exit_price = fill_price
                        pnl_s = round(exit_price - entry_price, 2)
                        exit_reason = f"TARGET_MET_TRAILING_STOP (+₹{pnl_s:g})" if pnl_s >= 0 else f"TARGET_MET_TRAILING_STOP (-₹{abs(pnl_s):g})"
                        exit_time = time_str
                        break
                else:
                    if bar_low <= current_stop_loss or bar_close <= current_stop_loss:
                        exit_price = fill_price
                        pnl_s = round(exit_price - entry_price, 2)
                        exit_reason = f"TARGET_MET_TRAILING_STOP (+₹{pnl_s:g})" if pnl_s >= 0 else f"TARGET_MET_TRAILING_STOP (-₹{abs(pnl_s):g})"
                        exit_time = time_str
                        break
            else:
                if bar_low <= current_stop_loss or bar_close <= current_stop_loss:
                    exit_price = fill_price
                    pnl_s = round(exit_price - entry_price, 2)
                    exit_reason = f"STOP_LOSS_HIT (-₹{abs(pnl_s):g})"
                    exit_time = time_str
                    break

    # If neither triggered during session, exit at final bar close
    if exit_price is None:
        last_row = matching_bars.iloc[-1]
        final_close = round(_to_scalar(last_row['Close']), 2)
        if target_hit and current_stop_loss > initial_stop_loss:
            # Stock reached target and trailed stop loss: cannot exit below trailed stop loss
            exit_price = max(current_stop_loss, final_close)
            pnl_s = round(exit_price - entry_price, 2)
            exit_reason = f"TARGET_MET_TRAILING_STOP (+₹{pnl_s:g})" if exit_price == current_stop_loss else f"TARGET_MET_MARKET_CLOSE (+₹{pnl_s:g})"
        else:
            exit_price = final_close
            pnl_s = round(exit_price - entry_price, 2)
            exit_reason = f"TARGET_MET_MARKET_CLOSE (+₹{pnl_s:g})" if target_hit else "MARKET_CLOSE"
        exit_time = "15:30"

    pnl_per_share = round(exit_price - entry_price, 2)

    return {
        'ticker': ticker,
        'entry_price': entry_price,
        'open_price': full_day_open,
        'exit_price': exit_price,
        'high_price': round(max(full_day_high, high_seen), 2),
        'low_price': round(min(full_day_low, low_seen), 2),
        'close_price': round(_to_scalar(day_bars.iloc[-1]['Close']), 2) if not day_bars.empty else round(_to_scalar(matching_bars.iloc[-1]['Close']), 2),
        'exit_reason': exit_reason,
        'exit_time': exit_time,
        'entry_time': confirmed_entry_time,
        'entry_pattern': confirmed_entry_pattern,
        'pnl_per_share': pnl_per_share
    }


