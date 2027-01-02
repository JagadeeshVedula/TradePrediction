import time
import datetime
import sys
from typing import Dict, Any, List, Optional
import pandas as pd

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from zoneinfo import ZoneInfo
from config import (
    INVESTMENT_PER_STOCK, PROFIT_TARGET_INR, STOP_LOSS_INR, PRE_10AM_PROFIT_TARGET_INR,
    TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR, ENTRY_CUTOFF_TIME_IST, compute_trade_risk_levels
)
from database import get_predictions_by_date, save_outcomes, get_outcomes_by_date, update_prediction_executed_entry
from data_fetcher import (
    fetch_intraday_1m_data, normalize_ticker, _to_scalar,
    evaluate_intraday_trade_1m, extract_entry_time_from_prediction,
    compute_trailing_sl_level
)
from candlestick_analyzer import evaluate_candlestick_entry_signal
from telegram_bot import send_telegram_message
from market_calendar import is_market_holiday, format_market_holiday_message

def fetch_live_tick_price(ticker: str) -> Optional[float]:
    """Lightweight live last-traded quote for continuous 1-second monitoring."""
    try:
        import yfinance as yf
        p = getattr(yf.Ticker(normalize_ticker(ticker)).fast_info, "last_price", None)
        if p is not None and not pd.isna(p) and float(p) > 0:
            return round(float(p), 2)
    except Exception:
        pass
    return None


def run_intraday_1m_tracker(
    date_str: str = None,
    interval_seconds: float = 1.0,
    single_pass: bool = False,
    max_minutes: Optional[float] = None
) -> str:
    """
    Continuous Real-Time Intraday Monitoring Service (default every 1 second):
    Checks live prices every second for Target, Trailing Stop Loss, Initial SL, Pre-10AM exits,
    and confirmed 5-minute candlestick order triggers, syncing state immediately on changes
    and refreshing full 1m/5m candle history periodically / at minute boundaries.
    """
    if not date_str:
        date_str = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")

    print(f"⏱️ Starting Continuous {interval_seconds:g}-Second Intraday Stock Tracker for {date_str}...")
    predictions = get_predictions_by_date(date_str)
    if not predictions:
        holiday, _ = is_market_holiday(date_str)
        if holiday:
            print(format_market_holiday_message(date_str))
            return "HOLIDAY"
        print(f"⚠️ No morning predictions found for date {date_str}. Please run morning mode first.")
        return "NO_PREDICTIONS"

    print(f"📌 Monitoring {len(predictions)} active stocks (< ₹500 | Allocation: ₹25,000/stock | Adaptive Trailing SL & Initial SL)")

    active_positions = {}
    for p in predictions:
        ticker = p['ticker']
        entry_price = p['starting_price']
        raw_et = str(p.get('entry_time') or '').strip()
        is_waiting_entry = raw_et.upper().startswith("WAIT")
        entry_time = "WAIT_CANDLE" if is_waiting_entry else extract_entry_time_from_prediction(p, date_str)
        qty = p.get('quantity') or max(1, int(INVESTMENT_PER_STOCK / entry_price))
        inv_amt = p.get('invested_amount') or round(qty * entry_price, 2)

        pa_meta = p.get('price_action') or {}
        atr_pct_val = p.get('atr_pct')
        risk_levels = compute_trade_risk_levels(entry_price, atr_pct=atr_pct_val)
        target_p = float(p.get('target_price') or round(entry_price + risk_levels['target_rupees'], 2))
        stop_l = float(p.get('stop_loss') or round(entry_price - risk_levels['stop_loss_rupees'], 2))
        sl_dist = max(0.5, round(entry_price - stop_l, 2))
        target_dist = max(0.5, round(target_p - entry_price, 2))

        active_positions[ticker] = {
            'ticker': ticker,
            'entry_price': entry_price,
            'atr_pct': atr_pct_val,
            'support_level': pa_meta.get('support_level'),
            'resistance_level': pa_meta.get('resistance_level'),
            'ideal_entry_price': p.get('ideal_entry_price'),
            'day_open': float(p.get('day_open') or entry_price),
            'day_high': float(p.get('day_high') or entry_price),
            'day_low': float(p.get('day_low') or entry_price),
            'entry_time': entry_time,
            'target_price': round(target_p, 2),
            'stop_loss_price': round(stop_l, 2),
            'initial_stop_loss': round(stop_l, 2),
            'target_rupees': target_dist,
            'stop_loss_rupees': sl_dist,
            'trailing_sl_push': risk_levels['trailing_sl_push'],
            'trailing_sl_step': risk_levels['trailing_sl_step'],
            'pre_10am_target_rupees': risk_levels['pre_10am_target_rupees'],
            'pre_10am_disaster_sl_rupees': risk_levels['pre_10am_disaster_sl_rupees'],
            'target_hit': False,
            'quantity': qty,
            'invested_amount': inv_amt,
            'status': 'WAIT_CANDLE' if is_waiting_entry else 'OPEN',
            'high_price': entry_price,
            'low_price': entry_price,
            'current_price': entry_price,
            'exit_price': None,
            'exit_reason': None,
            'exit_time': None
        }

    # Load any pre-existing exits for today (Skip pending states like MARKET_NOT_OPEN_YET or SESSION_PENDING)
    existing_outcomes = get_outcomes_by_date(date_str)
    for o in existing_outcomes:
        ticker = o['ticker']
        reason = o.get('exit_reason') or ''
        if ticker in active_positions:
            if reason == 'WAITING_CANDLE_ENTRY':
                continue
            elif reason and reason not in ['OPEN', 'MARKET_NOT_OPEN_YET', 'SESSION_PENDING']:
                active_positions[ticker]['status'] = 'CLOSED'
                active_positions[ticker]['exit_price'] = o['exit_price']
                active_positions[ticker]['exit_reason'] = o['exit_reason']
                active_positions[ticker]['exit_time'] = o['exit_time']
                active_positions[ticker]['day_high'] = max(active_positions[ticker]['day_high'], o.get('high_price', active_positions[ticker]['entry_price']))
                active_positions[ticker]['day_low'] = min(active_positions[ticker]['day_low'], o.get('low_price', active_positions[ticker]['entry_price']))
                active_positions[ticker]['high_price'] = max(active_positions[ticker]['high_price'], o.get('high_price', active_positions[ticker]['entry_price']))
                active_positions[ticker]['low_price'] = min(active_positions[ticker]['low_price'], o.get('low_price', active_positions[ticker]['entry_price']))
            else:
                # If already executed and open, restore live price & trailing stop loss
                if active_positions[ticker]['status'] == 'WAIT_CANDLE' and o.get('starting_price', 0) > 0:
                    active_positions[ticker]['status'] = 'OPEN'
                high_seen = o.get('high_price', active_positions[ticker]['entry_price'])
                if high_seen > active_positions[ticker]['high_price']:
                    active_positions[ticker]['high_price'] = high_seen
                if active_positions[ticker]['high_price'] >= active_positions[ticker]['target_price']:
                    active_positions[ticker]['target_hit'] = True
                    step_rs = active_positions[ticker]['trailing_sl_step']
                    push_rs = active_positions[ticker]['trailing_sl_push']
                    steps = int(max(0.0, active_positions[ticker]['high_price'] - active_positions[ticker]['target_price']) / step_rs) if step_rs > 0 else 0
                    new_sl = round(active_positions[ticker]['initial_stop_loss'] + push_rs + steps * step_rs, 2)
                    if datetime.datetime.now(ZoneInfo("Asia/Kolkata")).time() >= datetime.time(10, 0):
                        active_positions[ticker]['stop_loss_price'] = max(active_positions[ticker]['stop_loss_price'], new_sl)

    loop_start_monotonic = time.monotonic()
    bar_cache: Dict[str, pd.DataFrame] = {}
    last_bar_refresh: Dict[str, float] = {}
    last_bar_minute: Dict[str, int] = {}
    last_log_monotonic = 0.0
    last_db_sync_monotonic = 0.0
    bar_refresh_seconds = 15.0

    while True:
        tick_start = time.monotonic()
        now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
        time_str = now_ist.strftime('%H:%M')
        is_before_10am = now_ist.time() < datetime.time(10, 0)
        open_count = sum(1 for pos in active_positions.values() if pos['status'] == 'OPEN')
        wait_count = sum(1 for pos in active_positions.values() if pos['status'] == 'WAIT_CANDLE')

        state_changed = False
        should_log_heartbeat = (last_log_monotonic == 0.0) or ((tick_start - last_log_monotonic) >= 15.0) or (interval_seconds >= 15)
        if should_log_heartbeat:
            print(f"\n🔍 [{now_ist.strftime('%H:%M:%S IST')}] Continuous {interval_seconds:g}s Monitor ({open_count} OPEN, {wait_count} WAITING ENTRY / {len(active_positions)} total)...")

        for ticker, pos in list(active_positions.items()):
            if pos['status'] == 'CLOSED':
                continue

            need_bar_refresh = (
                ticker not in bar_cache
                or last_bar_minute.get(ticker) != now_ist.minute
                or (tick_start - last_bar_refresh.get(ticker, 0.0)) >= bar_refresh_seconds
            )
            if need_bar_refresh:
                fresh_1m = fetch_intraday_1m_data(ticker)
                if not fresh_1m.empty or ticker not in bar_cache:
                    bar_cache[ticker] = fresh_1m
                last_bar_refresh[ticker] = tick_start
                last_bar_minute[ticker] = now_ist.minute

            df_1m = bar_cache.get(ticker, pd.DataFrame()).copy()
            live_tick = fetch_live_tick_price(ticker)

            if df_1m.empty and live_tick is None:
                if should_log_heartbeat:
                    print(f"  • {ticker}: Waiting for live price / 1m bar data...")
                continue

            ist = ZoneInfo("Asia/Kolkata")
            full_today_bars = pd.DataFrame()
            if not df_1m.empty:
                df_1m.index = pd.to_datetime(df_1m.index)
                if df_1m.index.tz is None:
                    df_1m.index = df_1m.index.tz_localize(ist)
                else:
                    df_1m.index = df_1m.index.tz_convert(ist)
                full_today_bars = df_1m[df_1m.index.strftime('%Y-%m-%d') == date_str]
                if not full_today_bars.empty:
                    pos['day_open'] = round(_to_scalar(full_today_bars['Open'].iloc[0]), 2)
                    pos['day_high'] = max(pos['day_high'], round(float(full_today_bars['High'].max()), 2))
                    pos['day_low'] = min(pos['day_low'], round(float(full_today_bars['Low'].min()), 2))

            if live_tick is not None:
                pos['day_high'] = max(pos['day_high'], live_tick)
                pos['day_low'] = min(pos['day_low'], live_tick)

            # Phase A: For pending candle-entry picks, wait for optimal 5m confirmation before placing Buy order
            if pos['status'] == 'WAIT_CANDLE':
                if time_str > ENTRY_CUTOFF_TIME_IST:
                    pos['status'] = 'CLOSED'
                    pos['exit_price'] = pos['entry_price']
                    pos['exit_reason'] = 'ORDER_CANCELLED_NO_CONFIRMATION'
                    pos['exit_time'] = time_str
                    state_changed = True
                    msg = (
                        f"⏸️ *PENDING ORDER CANCELLED (NO CANDLE CONFIRMATION)* 🛡️\n"
                        f"Stock: *{ticker}*\n"
                        f"No confirmed 5m bullish candle triggered before {ENTRY_CUTOFF_TIME_IST} IST.\n"
                        f"💰 Capital preserved (₹0.00 P&L)."
                    )
                    print(f"  ⏸️ {msg.replace('*', '')}")
                    send_telegram_message(msg)
                    continue

                if full_today_bars.empty:
                    if should_log_heartbeat:
                        print(f"  • {ticker}: Waiting for intraday 5m candle confirmation on {date_str}...")
                    continue

                entry_sig = evaluate_candlestick_entry_signal(
                    full_today_bars,
                    support_level=pos.get('support_level'),
                    resistance_level=pos.get('resistance_level'),
                )
                if not entry_sig.get('should_enter'):
                    pos['current_price'] = live_tick if live_tick is not None else round(_to_scalar(full_today_bars['Close'].iloc[-1]), 2)
                    pos['ideal_entry_price'] = entry_sig.get('ideal_entry_price')
                    if should_log_heartbeat:
                        print(f"  ⏳ {ticker} [WAIT CANDLE]: Cur ₹{pos['current_price']:.2f} | Trigger ~₹{pos.get('ideal_entry_price') or pos['current_price']:.2f} | {entry_sig.get('entry_reason')}")
                    continue

                # Best candlestick entry point reached -> Place Buy order immediately at confirmed close price!
                exec_p = float(entry_sig['entry_price'])
                exec_t = entry_sig.get('entry_time') or time_str
                rl = compute_trade_risk_levels(exec_p, atr_pct=pos.get('atr_pct'))
                qty = max(1, int(INVESTMENT_PER_STOCK / exec_p))
                inv_amt = round(qty * exec_p, 2)
                target_p = round(exec_p + rl['target_rupees'], 2)
                stop_l = round(exec_p - rl['stop_loss_rupees'], 2)

                pos['status'] = 'OPEN'
                pos['entry_price'] = exec_p
                pos['entry_time'] = exec_t
                pos['target_price'] = target_p
                pos['stop_loss_price'] = stop_l
                pos['initial_stop_loss'] = stop_l
                pos['target_rupees'] = rl['target_rupees']
                pos['stop_loss_rupees'] = rl['stop_loss_rupees']
                pos['trailing_sl_push'] = rl['trailing_sl_push']
                pos['trailing_sl_step'] = rl['trailing_sl_step']
                pos['pre_10am_target_rupees'] = rl['pre_10am_target_rupees']
                pos['pre_10am_disaster_sl_rupees'] = rl['pre_10am_disaster_sl_rupees']
                pos['quantity'] = qty
                pos['invested_amount'] = inv_amt
                pos['high_price'] = exec_p
                pos['low_price'] = exec_p
                pos['current_price'] = exec_p
                state_changed = True

                update_prediction_executed_entry(
                    date_str=date_str,
                    ticker=ticker,
                    entry_price=exec_p,
                    entry_time=exec_t,
                    target_price=target_p,
                    stop_loss=stop_l,
                    quantity=qty,
                    invested_amount=inv_amt,
                    signal_reasons=entry_sig.get('entry_reason'),
                )
                msg = (
                    f"🟢 *CANDLE CONFIRMED: BUY ORDER EXECUTED!* 📈\n"
                    f"Stock: *{ticker}* @ *₹{exec_p:.2f}* ({exec_t} IST)\n"
                    f"Pattern: `{entry_sig.get('entry_pattern')}`\n"
                    f"Qty: {qty} shares (₹{inv_amt:,.2f})\n"
                    f"Target: *₹{target_p:.2f}* (+₹{rl['target_rupees']:.2f}) | Initial SL: *₹{stop_l:.2f}* (-₹{rl['stop_loss_rupees']:.2f})\n"
                    f"_{entry_sig.get('entry_reason')}_"
                )
                print(f"  🟢 {msg.replace('*', '')}")
                send_telegram_message(msg)

            today_bars = full_today_bars
            if pos.get('entry_time') and not str(pos.get('entry_time')).startswith("WAIT") and not today_bars.empty:
                try:
                    entry_t_obj = datetime.datetime.strptime(pos['entry_time'].strip()[:5], "%H:%M").time()
                    today_bars = today_bars[today_bars.index.time >= entry_t_obj]
                except ValueError:
                    pass
            if today_bars.empty and live_tick is None:
                if should_log_heartbeat:
                    print(f"  • {ticker}: Waiting for tick / bar data from entry time ({pos.get('entry_time') or '09:15'} IST) on {date_str}...")
                continue

            if not today_bars.empty:
                last_row = today_bars.iloc[-1]
                bar_close = round(_to_scalar(last_row['Close']), 2)
                bar_open = round(_to_scalar(last_row['Open']) if 'Open' in last_row else bar_close, 2)
                bar_high = round(_to_scalar(last_row['High']), 2)
                bar_low = round(_to_scalar(last_row['Low']), 2)
                session_high = round(float(today_bars['High'].max()), 2)
                session_low = round(float(today_bars['Low'].min()), 2)
            else:
                bar_close = live_tick
                bar_open = live_tick
                bar_high = live_tick
                bar_low = live_tick
                session_high = live_tick
                session_low = live_tick

            if live_tick is not None:
                curr_price = live_tick
                bar_high = max(bar_high, live_tick)
                bar_low = min(bar_low, live_tick)
            else:
                curr_price = bar_close

            pos['current_price'] = curr_price
            pos['high_price'] = max(pos['high_price'], bar_high, session_high)
            pos['low_price'] = min(pos['low_price'], bar_low, session_low)

            step_rs = pos['trailing_sl_step']
            push_rs = pos['trailing_sl_push']
            pre10_rs = pos['pre_10am_target_rupees']
            disaster_rs = pos['pre_10am_disaster_sl_rupees']
            sl_rs = pos['stop_loss_rupees']

            early_target_price = round(pos['entry_price'] + pre10_rs, 2)
            pre10am_disaster_sl = round(pos['entry_price'] - disaster_rs, 2)

            if is_before_10am:
                # Track if target was reached before 10 AM so trailing SL is primed for 10 AM
                if pos['high_price'] >= pos['target_price']:
                    pos['target_hit'] = True

                target_status = f"Pre-10AM Early Target ₹{early_target_price:.2f} (Disaster SL ₹{pre10am_disaster_sl:.2f})"
                if should_log_heartbeat:
                    print(f"  • {ticker}: Start ₹{pos['day_open']:.2f} | Buy ₹{pos['entry_price']:.2f} | Current ₹{curr_price:.2f} (Day H ₹{pos['day_high']:.2f} / Day L ₹{pos['day_low']:.2f}) | {target_status}")

                # Before 10:00 AM IST: Exit early if pre-10am target reached
                if bar_high >= early_target_price:
                    pos['status'] = 'CLOSED'
                    pos['exit_price'] = early_target_price
                    pos['exit_reason'] = f'EARLY_TARGET_MET (+₹{pre10_rs:g})'
                    pos['exit_time'] = time_str
                    state_changed = True
                    pnl_share = pre10_rs
                    total_pnl = round(pos['quantity'] * pnl_share, 2)

                    msg = f"🚀 *PRE-10AM EARLY TARGET HIT ALERT!* 🚀\nStock: *{ticker}*\nBought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\nSold @ ₹{pos['exit_price']:.2f} (+₹{pre10_rs:.2f})\nNet Profit: *+₹{total_pnl:,.2f}*"
                    print(f"  🎉 {msg.replace('*', '')}")
                    send_telegram_message(msg)
                elif bar_low <= pre10am_disaster_sl or curr_price <= pre10am_disaster_sl:
                    pos['status'] = 'CLOSED'
                    if live_tick is not None and live_tick <= pre10am_disaster_sl:
                        pos['exit_price'] = live_tick
                    elif live_tick is None and bar_open < pre10am_disaster_sl:
                        pos['exit_price'] = round(bar_open, 2)
                    else:
                        pos['exit_price'] = pre10am_disaster_sl
                    pnl_share = round(pos['exit_price'] - pos['entry_price'], 2)
                    pos['exit_reason'] = f'STOP_LOSS_HIT_PRE10AM (-₹{abs(pnl_share):g})'
                    pos['exit_time'] = time_str
                    state_changed = True
                    total_pnl = round(pos['quantity'] * pnl_share, 2)

                    msg = f"🔴 *PRE-10AM DISASTER STOP LOSS HIT!* ⚠️\nStock: *{ticker}*\nBought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\nSold @ ₹{pos['exit_price']:.2f} ({pnl_share:+.2f})\nNet Loss: *₹{total_pnl:,.2f}*"
                    print(f"  ⚠️ {msg.replace('*', '')}")
                    send_telegram_message(msg)
            else:
                # After 10:00 AM IST: Unified Trailing Stop Loss Strategy
                sl_at_bar_start = pos['stop_loss_price']
                first_target_hit = False
                if pos['high_price'] >= pos['target_price'] or pos['target_hit']:
                    if not pos['target_hit']:
                        pos['target_hit'] = True
                        first_target_hit = True
                        state_changed = True

                    new_stop_loss, _, next_expected = compute_trailing_sl_level(
                        pos['high_price'], pos['target_price'], pos['initial_stop_loss'], push_rs, step_rs
                    )

                    if new_stop_loss > pos['stop_loss_price']:
                        old_sl = pos['stop_loss_price']
                        pos['stop_loss_price'] = new_stop_loss
                        state_changed = True
                        locked_diff = pos['stop_loss_price'] - pos['entry_price']
                        lock_note = f"+₹{locked_diff:.2f}/share locked profit" if locked_diff > 0 else "Breakeven Protected"

                        if first_target_hit:
                            msg = (
                                f"🎯 *EXPECTED TARGET REACHED! TRAILING SL STEPPED UP!* 🚀\n"
                                f"Stock: *{ticker}*\n"
                                f"Bought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\n"
                                f"Reached ₹{pos['target_price']:.2f}! (High: ₹{pos['high_price']:.2f})\n"
                                f"🛡️ Stop Loss pushed +₹{push_rs:.2f} to: *₹{pos['stop_loss_price']:.2f}* ({lock_note})\n"
                                f"🎯 Next Expected: *₹{next_expected:.2f}* (SL moves +₹{step_rs:.2f} per +₹{step_rs:.2f} rise)"
                            )
                            print(f"  🎉 {msg.replace('*', '')}")
                            send_telegram_message(msg)
                        else:
                            msg = (
                                f"📈 *TRAILING STOP LOSS & EXPECTED RAISED!* 🛡️\n"
                                f"Stock: *{ticker}*\n"
                                f"New High: ₹{pos['high_price']:.2f} | Next Expected: *₹{next_expected:.2f}*\n"
                                f"Stop Loss moved from ₹{old_sl:.2f} ➔ *₹{pos['stop_loss_price']:.2f}* ({lock_note}) 💰"
                            )
                            print(f"  📈 {msg.replace('*', '')}")
                            send_telegram_message(msg)

                _, _, next_exp_display = compute_trailing_sl_level(
                    pos['high_price'], pos['target_price'], pos['initial_stop_loss'], push_rs, step_rs
                )
                target_status = f"🎯 TRAILING (Next Expected ₹{next_exp_display:.2f})" if pos['target_hit'] else f"Expected ₹{pos['target_price']:.2f}"
                if should_log_heartbeat:
                    print(f"  • {ticker}: Start ₹{pos['day_open']:.2f} | Buy ₹{pos['entry_price']:.2f} | Current ₹{curr_price:.2f} (Day H ₹{pos['day_high']:.2f} / Day L ₹{pos['day_low']:.2f}) | SL ₹{pos['stop_loss_price']:.2f} | {target_status}")

                # 2. Check Stop Loss Hit (with gap-aware fill)
                sl_triggered = False
                if pos['target_hit']:
                    if first_target_hit:
                        if curr_price <= pos['stop_loss_price']:
                            sl_triggered = True
                    else:
                        if curr_price <= pos['stop_loss_price'] or bar_low <= pos['stop_loss_price']:
                            sl_triggered = True

                    if sl_triggered:
                        pos['status'] = 'CLOSED'
                        if live_tick is not None and live_tick <= pos['stop_loss_price']:
                            pos['exit_price'] = live_tick
                        elif live_tick is None and bar_open < sl_at_bar_start:
                            pos['exit_price'] = round(bar_open, 2)
                        else:
                            pos['exit_price'] = pos['stop_loss_price']
                        pnl_share = round(pos['exit_price'] - pos['entry_price'], 2)
                        pos['exit_reason'] = f'TARGET_MET_TRAILING_STOP (+₹{pnl_share:g})' if pnl_share >= 0 else f'TARGET_MET_TRAILING_STOP (-₹{abs(pnl_share):g})'
                        pos['exit_time'] = time_str
                        state_changed = True
                        total_pnl = round(pos['quantity'] * pnl_share, 2)

                        msg = (
                            f"🎯 *TRAILING STOP LOSS HIT! (PROFIT LOCKED)* 💰\n"
                            f"Stock: *{ticker}*\n"
                            f"Bought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\n"
                            f"Sold @ ₹{pos['exit_price']:.2f} ({pnl_share:+.2f}/share)\n"
                            f"Profit Locked: *₹{total_pnl:+,.2f}* 🎉"
                        )
                        print(f"  🎉 {msg.replace('*', '')}")
                        send_telegram_message(msg)

                else:
                    # Initial Stop Loss mode (before target hit)
                    if curr_price <= pos['stop_loss_price'] or bar_low <= pos['stop_loss_price']:
                        pos['status'] = 'CLOSED'
                        if live_tick is not None and live_tick <= pos['stop_loss_price']:
                            pos['exit_price'] = live_tick
                        elif live_tick is None and bar_open < sl_at_bar_start:
                            pos['exit_price'] = round(bar_open, 2)
                        else:
                            pos['exit_price'] = pos['stop_loss_price']
                        pnl_share = round(pos['exit_price'] - pos['entry_price'], 2)
                        pos['exit_reason'] = f'STOP_LOSS_HIT (-₹{abs(pnl_share):g})'
                        pos['exit_time'] = time_str
                        state_changed = True
                        total_pnl = round(pos['quantity'] * pnl_share, 2)

                        msg = (
                            f"🔴 *STOP LOSS TRIGGERED!* ⚠️\n"
                            f"Stock: *{ticker}*\n"
                            f"Bought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\n"
                            f"Sold @ ₹{pos['exit_price']:.2f} ({pnl_share:+.2f})\n"
                            f"Net Loss: *₹{total_pnl:,.2f}*"
                        )
                        print(f"  ⚠️ {msg.replace('*', '')}")
                        send_telegram_message(msg)

        # Sync active positions status on transitions, single pass, or every 15s heartbeat
        if should_log_heartbeat:
            last_log_monotonic = tick_start

        should_sync_db = state_changed or single_pass or (last_db_sync_monotonic == 0.0) or ((tick_start - last_db_sync_monotonic) >= 15.0)
        if should_sync_db:
            outcomes_to_save = []
            for ticker, pos in active_positions.items():
                entry_p = pos['entry_price']
                exit_p = pos['exit_price'] or pos.get('current_price') or pos['high_price']
                pnl_share = round(exit_p - entry_p, 2) if pos['exit_price'] else 0.0
                tot_pnl = round(pos['quantity'] * pnl_share, 2)
                pnl_pct = round((tot_pnl / pos['invested_amount']) * 100, 2) if pos['invested_amount'] > 0 else 0.0

                outcomes_to_save.append({
                    'ticker': ticker,
                    'starting_price': entry_p,
                    'open_price': pos['day_open'],
                    'close_price': exit_p,
                    'high_price': max(pos['day_high'], pos['high_price']),
                    'low_price': min(pos['day_low'], pos['low_price']),
                    'exit_price': exit_p,
                    'exit_reason': pos['exit_reason'] or ('WAITING_CANDLE_ENTRY' if pos['status'] == 'WAIT_CANDLE' else 'OPEN'),
                    'exit_time': pos['exit_time'] or time_str,
                    'quantity': pos['quantity'],
                    'invested_amount': pos['invested_amount'],
                    'pnl_per_share': pnl_share,
                    'total_pnl': tot_pnl,
                    'pnl_pct': pnl_pct,
                    'actual_gain_pct': pnl_pct,
                    'max_gain_pct': round(((max(pos['day_high'], pos['high_price']) - entry_p) / entry_p) * 100, 2),
                    'status': 'WAIT_CANDLE' if pos['status'] == 'WAIT_CANDLE' else ('TARGET_MET' if 'TARGET' in (pos['exit_reason'] or '') else ('STOP_LOSS' if 'STOP_LOSS' in (pos['exit_reason'] or '') else 'OPEN'))
                })

            save_outcomes(date_str, outcomes_to_save)
            last_db_sync_monotonic = tick_start

        if single_pass:
            print("✅ 1-Minute tick pass complete.")
            # Ensure open positions are evaluated against full day's price action
            single_outcomes = []
            for ticker, pos in active_positions.items():
                if pos['status'] in ('OPEN', 'WAIT_CANDLE'):
                    wait_c = (pos['status'] == 'WAIT_CANDLE')
                    sim = evaluate_intraday_trade_1m(
                        ticker=ticker,
                        entry_price=pos['entry_price'],
                        target_date_str=date_str,
                        target_rupees=pos['target_rupees'],
                        stop_loss_rupees=pos['stop_loss_rupees'],
                        pre_10am_target_rupees=pos['pre_10am_target_rupees'],
                        trailing_sl_push=pos['trailing_sl_push'],
                        trailing_sl_step=pos['trailing_sl_step'],
                        entry_time=pos.get('entry_time'),
                        pre_10am_disaster_sl_rupees=pos.get('pre_10am_disaster_sl_rupees'),
                        wait_for_candle_entry=wait_c,
                        support_level=pos.get('support_level'),
                        resistance_level=pos.get('resistance_level'),
                        use_adaptive_levels_on_trigger=wait_c,
                    )
                    if sim.get('exit_reason') and sim['exit_reason'] not in ['SESSION_PENDING', 'MARKET_NOT_OPEN_YET']:
                        if wait_c and 'CANCELLED' not in sim['exit_reason'] and sim.get('entry_price'):
                            pos['entry_price'] = sim['entry_price']
                            pos['entry_time'] = sim.get('entry_time') or pos['entry_time']
                            pos['quantity'] = max(1, int(INVESTMENT_PER_STOCK / pos['entry_price']))
                            pos['invested_amount'] = round(pos['quantity'] * pos['entry_price'], 2)
                        pos['status'] = 'CLOSED'
                        pos['exit_price'] = sim['exit_price']
                        pos['exit_reason'] = sim['exit_reason']
                        pos['exit_time'] = sim['exit_time']
                        pos['day_open'] = sim.get('open_price', pos['day_open'])
                        pos['day_high'] = max(pos['day_high'], sim.get('high_price', pos['entry_price']))
                        pos['day_low'] = min(pos['day_low'], sim.get('low_price', pos['entry_price']))
                        pos['high_price'] = max(pos['high_price'], sim.get('high_price', pos['entry_price']))
                        pos['low_price'] = min(pos['low_price'], sim.get('low_price', pos['entry_price']))

                entry_p = pos['entry_price']
                exit_p = pos['exit_price'] or pos.get('current_price') or pos['high_price']
                pnl_share = round(exit_p - entry_p, 2) if pos['exit_price'] else 0.0
                tot_pnl = round(pos['quantity'] * pnl_share, 2)
                pnl_pct = round((tot_pnl / pos['invested_amount']) * 100, 2) if pos['invested_amount'] > 0 else 0.0

                single_outcomes.append({
                    'ticker': ticker,
                    'starting_price': entry_p,
                    'open_price': pos['day_open'],
                    'close_price': exit_p,
                    'high_price': max(pos['day_high'], pos['high_price']),
                    'low_price': min(pos['day_low'], pos['low_price']),
                    'exit_price': exit_p,
                    'exit_reason': pos['exit_reason'] or 'OPEN',
                    'exit_time': pos['exit_time'] or time_str,
                    'quantity': pos['quantity'],
                    'invested_amount': pos['invested_amount'],
                    'pnl_per_share': pnl_share,
                    'total_pnl': tot_pnl,
                    'pnl_pct': pnl_pct,
                    'actual_gain_pct': pnl_pct,
                    'max_gain_pct': round(((max(pos['day_high'], pos['high_price']) - entry_p) / entry_p) * 100, 2) if entry_p > 0 else 0.0,
                    'status': 'TARGET_MET' if 'TARGET' in (pos['exit_reason'] or '') else ('STOP_LOSS' if 'STOP_LOSS' in (pos['exit_reason'] or '') else 'OPEN')
                })
            save_outcomes(date_str, single_outcomes)
            return "COMPLETED"

        if now_ist.weekday() >= 5:
            print("🏛️ Market is closed today (Weekend). Closing 1-minute monitoring daemon.")
            return "WEEKEND"

        # Check market close time (15:30 IST)
        if now_ist.hour >= 15 and now_ist.minute >= 30:
            print("🌆 Market Close Time Reached (15:30 IST). Closing 1-minute monitoring daemon.")
            # Ensure any still-open positions are closed accurately via minute-by-minute simulation
            final_outcomes = []
            for ticker, pos in active_positions.items():
                if pos['status'] in ('OPEN', 'WAIT_CANDLE'):
                    wait_c = (pos['status'] == 'WAIT_CANDLE')
                    sim = evaluate_intraday_trade_1m(
                        ticker=ticker,
                        entry_price=pos['entry_price'],
                        target_date_str=date_str,
                        target_rupees=pos['target_rupees'],
                        stop_loss_rupees=pos['stop_loss_rupees'],
                        pre_10am_target_rupees=pos['pre_10am_target_rupees'],
                        trailing_sl_push=pos['trailing_sl_push'],
                        trailing_sl_step=pos['trailing_sl_step'],
                        entry_time=pos.get('entry_time'),
                        pre_10am_disaster_sl_rupees=pos.get('pre_10am_disaster_sl_rupees'),
                        wait_for_candle_entry=wait_c,
                        support_level=pos.get('support_level'),
                        resistance_level=pos.get('resistance_level'),
                        use_adaptive_levels_on_trigger=wait_c,
                    )
                    if wait_c and 'CANCELLED' not in sim['exit_reason'] and sim.get('entry_price'):
                        pos['entry_price'] = sim['entry_price']
                        pos['entry_time'] = sim.get('entry_time') or pos['entry_time']
                        pos['quantity'] = max(1, int(INVESTMENT_PER_STOCK / pos['entry_price']))
                        pos['invested_amount'] = round(pos['quantity'] * pos['entry_price'], 2)
                    pos['status'] = 'CLOSED'
                    pos['exit_price'] = sim['exit_price']
                    pos['exit_reason'] = sim['exit_reason']
                    pos['exit_time'] = sim['exit_time']
                    pos['day_open'] = sim.get('open_price', pos['day_open'])
                    pos['day_high'] = max(pos['day_high'], sim.get('high_price', pos['entry_price']))
                    pos['day_low'] = min(pos['day_low'], sim.get('low_price', pos['entry_price']))
                    pos['high_price'] = max(pos['high_price'], sim.get('high_price', pos['entry_price']))
                    pos['low_price'] = min(pos['low_price'], sim.get('low_price', pos['entry_price']))

                entry_p = pos['entry_price']
                exit_p = pos['exit_price']
                pnl_share = round(exit_p - entry_p, 2)
                tot_pnl = round(pos['quantity'] * pnl_share, 2)
                pnl_pct = round((tot_pnl / pos['invested_amount']) * 100, 2) if pos['invested_amount'] > 0 else 0.0

                final_outcomes.append({
                    'ticker': ticker,
                    'starting_price': entry_p,
                    'open_price': pos['day_open'],
                    'close_price': exit_p,
                    'high_price': max(pos['day_high'], pos['high_price']),
                    'low_price': min(pos['day_low'], pos['low_price']),
                    'exit_price': exit_p,
                    'exit_reason': pos['exit_reason'],
                    'exit_time': pos['exit_time'] or '15:30',
                    'quantity': pos['quantity'],
                    'invested_amount': pos['invested_amount'],
                    'pnl_per_share': pnl_share,
                    'total_pnl': tot_pnl,
                    'pnl_pct': pnl_pct,
                    'actual_gain_pct': pnl_pct,
                    'max_gain_pct': round(((max(pos['day_high'], pos['high_price']) - entry_p) / entry_p) * 100, 2) if entry_p > 0 else 0.0,
                    'status': 'TARGET_MET' if 'TARGET' in (pos['exit_reason'] or '') else ('STOP_LOSS' if 'STOP_LOSS' in (pos['exit_reason'] or '') else 'CLOSE')
                })
            save_outcomes(date_str, final_outcomes)
            return "COMPLETED"

        # Check stage runtime budget for multi-job GitHub Actions continuation (up to 10h total)
        if max_minutes is not None and max_minutes > 0:
            elapsed_mins = (time.monotonic() - loop_start_monotonic) / 60.0
            if elapsed_mins >= max_minutes:
                print(f"⏱️ Stage tracking limit reached ({elapsed_mins:.1f}/{max_minutes:.1f} min). Handing off cleanly to continuation stage...")
                return "HANDOFF"

        # Drift-free continuous loop pacing (default 1.0s)
        sleep_for = max(0.0, float(interval_seconds) - (time.monotonic() - tick_start))
        if sleep_for > 0:
            time.sleep(sleep_for)

if __name__ == "__main__":
    run_intraday_1m_tracker()
