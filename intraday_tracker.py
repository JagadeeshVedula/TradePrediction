import time
import datetime
import sys
from typing import Dict, Any, List
import pandas as pd

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from zoneinfo import ZoneInfo
from config import (
    INVESTMENT_PER_STOCK, PROFIT_TARGET_INR, STOP_LOSS_INR, PRE_10AM_PROFIT_TARGET_INR,
    TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR
)
from database import get_predictions_by_date, save_outcomes, get_outcomes_by_date
from data_fetcher import (
    fetch_intraday_1m_data, normalize_ticker, _to_scalar,
    evaluate_intraday_trade_1m, extract_entry_time_from_prediction
)
from telegram_bot import send_telegram_message
from market_calendar import is_market_holiday, format_market_holiday_message

def run_intraday_1m_tracker(date_str: str = None, interval_seconds: int = 60, single_pass: bool = False):
    """
    1-Minute Intraday Monitoring Service:
    Polls active morning predictions every 60 seconds during market hours.
    Evaluates:
    - Pre-10:00 AM IST: Early target exit at +₹10.00
    - Post-10:00 AM IST:
      * When stock reaches target/expected amount (+₹1, e.g. 88 -> 89):
        Stop loss is pushed by +1 (from 87 -> 88) and expected steps to 90.
      * For every +₹1 increase in stock price (e.g. 90, 91):
        Stop loss increases by +1 (e.g. 89, 90) and expected steps to 91, 92.
      * If price hits trailing stop loss: Exits to lock in trailed level/profit.
      * If stock does not reach target: Initial stop loss (-₹1, e.g. 87) triggers.
    """
    if not date_str:
        date_str = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")

    print(f"⏱️ Starting 1-Minute Intraday Stock Tracker for {date_str}...")
    predictions = get_predictions_by_date(date_str)
    if not predictions:
        holiday, _ = is_market_holiday(date_str)
        if holiday:
            print(format_market_holiday_message(date_str))
            return
        print(f"⚠️ No morning predictions found for date {date_str}. Please run morning mode first.")
        return

    print(f"📌 Monitoring {len(predictions)} active stocks (Filter: < ₹500 | Allocation: ₹25,000 | Pre-10AM: +₹10 | Post-10AM Expected: +₹{PROFIT_TARGET_INR:g} with +₹{TRAILING_SL_PUSH_INR:g} SL Push & +₹{TRAILING_SL_STEP_INR:g} Trailing | Initial SL: -₹{STOP_LOSS_INR:g})")

    active_positions = {}
    for p in predictions:
        ticker = p['ticker']
        entry_price = p['starting_price']
        entry_time = extract_entry_time_from_prediction(p, date_str)
        qty = p.get('quantity') or max(1, int(INVESTMENT_PER_STOCK / entry_price))
        inv_amt = p.get('invested_amount') or round(qty * entry_price, 2)
        
        active_positions[ticker] = {
            'ticker': ticker,
            'entry_price': entry_price,
            'entry_time': entry_time,
            'target_price': round(entry_price + PROFIT_TARGET_INR, 2),
            'stop_loss_price': round(entry_price - STOP_LOSS_INR, 2),
            'initial_stop_loss': round(entry_price - STOP_LOSS_INR, 2),
            'target_hit': False,
            'quantity': qty,
            'invested_amount': inv_amt,
            'status': 'OPEN',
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
            if reason and reason not in ['OPEN', 'MARKET_NOT_OPEN_YET', 'SESSION_PENDING']:
                active_positions[ticker]['status'] = 'CLOSED'
                active_positions[ticker]['exit_price'] = o['exit_price']
                active_positions[ticker]['exit_reason'] = o['exit_reason']
                active_positions[ticker]['exit_time'] = o['exit_time']
                active_positions[ticker]['high_price'] = max(active_positions[ticker]['high_price'], o.get('high_price', active_positions[ticker]['entry_price']))
                active_positions[ticker]['low_price'] = min(active_positions[ticker]['low_price'], o.get('low_price', active_positions[ticker]['entry_price']))
            else:
                # If still open, restore high_price and trailing stop loss
                high_seen = o.get('high_price', active_positions[ticker]['entry_price'])
                if high_seen > active_positions[ticker]['high_price']:
                    active_positions[ticker]['high_price'] = high_seen
                if active_positions[ticker]['high_price'] >= active_positions[ticker]['target_price']:
                    active_positions[ticker]['target_hit'] = True
                    steps = int(max(0.0, active_positions[ticker]['high_price'] - active_positions[ticker]['target_price']))
                    new_sl = round(active_positions[ticker]['initial_stop_loss'] + TRAILING_SL_PUSH_INR + steps * TRAILING_SL_STEP_INR, 2)
                    active_positions[ticker]['stop_loss_price'] = max(active_positions[ticker]['stop_loss_price'], new_sl)

    while True:
        now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
        time_str = now_ist.strftime('%H:%M')
        is_before_10am = now_ist.time() < datetime.time(10, 0)
        open_count = sum(1 for pos in active_positions.values() if pos['status'] == 'OPEN')

        print(f"\n🔍 [{now_ist.strftime('%H:%M:%S IST')}] Polling 1-minute ticker prices ({open_count}/{len(active_positions)} positions OPEN)...")

        for ticker, pos in list(active_positions.items()):
            if pos['status'] != 'OPEN':
                continue

            df_1m = fetch_intraday_1m_data(ticker)
            if df_1m.empty:
                print(f"  • {ticker}: Waiting for 1m bar data...")
                continue

            # Ensure 1m bar strictly matches target date in IST & starts at/after entry_time
            ist = ZoneInfo("Asia/Kolkata")
            df_1m.index = pd.to_datetime(df_1m.index)
            if df_1m.index.tz is None:
                df_1m.index = df_1m.index.tz_localize(ist)
            else:
                df_1m.index = df_1m.index.tz_convert(ist)
            today_bars = df_1m[df_1m.index.strftime('%Y-%m-%d') == date_str]
            if pos.get('entry_time') and not today_bars.empty:
                try:
                    entry_t_obj = datetime.datetime.strptime(pos['entry_time'].strip()[:5], "%H:%M").time()
                    today_bars = today_bars[today_bars.index.time >= entry_t_obj]
                except ValueError:
                    pass
            if today_bars.empty:
                print(f"  • {ticker}: Waiting for 1m bar data from entry time ({pos.get('entry_time') or '09:15'} IST) on {date_str}...")
                continue

            last_row = today_bars.iloc[-1]
            curr_price = round(_to_scalar(last_row['Close']), 2)
            bar_high = round(_to_scalar(last_row['High']), 2)
            bar_low = round(_to_scalar(last_row['Low']), 2)

            session_high = round(float(today_bars['High'].max()), 2)
            session_low = round(float(today_bars['Low'].min()), 2)

            pos['current_price'] = curr_price
            pos['high_price'] = max(pos['high_price'], bar_high, session_high)
            pos['low_price'] = min(pos['low_price'], bar_low, session_low)

            if pos['high_price'] >= pos['target_price']:
                pos['target_hit'] = True
                points_above_target = max(0.0, pos['high_price'] - pos['target_price'])
                trailing_steps = int(points_above_target)
                new_stop_loss = round(pos['initial_stop_loss'] + TRAILING_SL_PUSH_INR + trailing_steps * TRAILING_SL_STEP_INR, 2)
                pos['stop_loss_price'] = max(pos['stop_loss_price'], new_stop_loss)

            next_expected = round(max(pos['target_price'], pos['high_price'] + TRAILING_SL_STEP_INR if pos['target_hit'] else pos['target_price']), 2)
            target_status = f"🎯 TRAILING (Next Expected ₹{next_expected:.2f})" if pos['target_hit'] else f"Expected ₹{pos['target_price']:.2f}"
            print(f"  • {ticker}: Buy ₹{pos['entry_price']:.2f} | Current ₹{curr_price:.2f} (High ₹{pos['high_price']:.2f} / Low ₹{pos['low_price']:.2f}) | SL ₹{pos['stop_loss_price']:.2f} | {target_status}")

            early_target_price = round(pos['entry_price'] + PRE_10AM_PROFIT_TARGET_INR, 2)

            if is_before_10am:
                # Track if +₹1 target was reached before 10 AM so trailing SL is primed for 10 AM
                if bar_high >= pos['target_price']:
                    pos['target_hit'] = True

                # Before 10:00 AM IST: ONLY sell if stock rises by +10 Rupees
                if bar_high >= early_target_price:
                    pos['status'] = 'CLOSED'
                    pos['exit_price'] = early_target_price
                    pos['exit_reason'] = 'EARLY_TARGET_MET (+₹10)'
                    pos['exit_time'] = time_str
                    pnl_share = PRE_10AM_PROFIT_TARGET_INR
                    total_pnl = round(pos['quantity'] * pnl_share, 2)
                    
                    msg = f"🚀 *PRE-10AM EARLY TARGET HIT ALERT!* 🚀\nStock: *{ticker}*\nBought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\nSold @ ₹{pos['exit_price']:.2f} (+₹10.00)\nNet Profit: *+₹{total_pnl:,.2f}*"
                    print(f"  🎉 {msg.replace('*', '')}")
                    send_telegram_message(msg)
            else:
                # After 10:00 AM IST: Trailing Stop Loss Strategy
                # 1. Check if Target/Expected amount reached (e.g., 89 for 88 entry)
                first_target_hit = False
                if bar_high >= pos['target_price'] or pos['target_hit']:
                    if not pos['target_hit']:
                        pos['target_hit'] = True
                        first_target_hit = True

                    # Target reached: stop loss is pushed by +1 (from 87 -> 88), next expected steps to 90
                    # For every +1 increase above initial target, SL rises +1 and next expected rises +1
                    points_above_target = max(0.0, pos['high_price'] - pos['target_price'])
                    trailing_steps = int(points_above_target)
                    new_stop_loss = round(pos['initial_stop_loss'] + TRAILING_SL_PUSH_INR + trailing_steps * TRAILING_SL_STEP_INR, 2)
                    next_expected = round(pos['target_price'] + (trailing_steps + 1) * TRAILING_SL_STEP_INR, 2)

                    if new_stop_loss > pos['stop_loss_price']:
                        old_sl = pos['stop_loss_price']
                        pos['stop_loss_price'] = new_stop_loss
                        locked_diff = pos['stop_loss_price'] - pos['entry_price']
                        lock_note = f"+₹{locked_diff:.2f}/share locked profit" if locked_diff > 0 else "Breakeven Protected"

                        if first_target_hit:
                            msg = (
                                f"🎯 *EXPECTED TARGET REACHED! TRAILING SL STEPPED UP!* 🚀\n"
                                f"Stock: *{ticker}*\n"
                                f"Bought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\n"
                                f"Reached ₹{pos['target_price']:.2f}! (High: ₹{pos['high_price']:.2f})\n"
                                f"🛡️ Stop Loss pushed +₹{TRAILING_SL_PUSH_INR:.2f} to: *₹{pos['stop_loss_price']:.2f}* ({lock_note})\n"
                                f"🎯 Next Expected: *₹{next_expected:.2f}* (SL moves +₹{TRAILING_SL_STEP_INR:g} per +₹1 rise)"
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

                # 2. Check Stop Loss Hit
                sl_triggered = False
                if pos['target_hit']:
                    # Trailing stop loss check (exits when current price or bar low drops to/below stop loss)
                    if first_target_hit:
                        if curr_price <= pos['stop_loss_price']:
                            sl_triggered = True
                    else:
                        if curr_price <= pos['stop_loss_price'] or bar_low <= pos['stop_loss_price']:
                            sl_triggered = True

                    if sl_triggered:
                        pos['status'] = 'CLOSED'
                        pos['exit_price'] = pos['stop_loss_price']
                        pnl_share = round(pos['exit_price'] - pos['entry_price'], 2)
                        pos['exit_reason'] = f'TARGET_MET_TRAILING_STOP (+₹{pnl_share:g})'
                        pos['exit_time'] = time_str
                        total_pnl = round(pos['quantity'] * pnl_share, 2)

                        msg = (
                            f"🎯 *TRAILING STOP LOSS HIT! (PROFIT LOCKED)* 💰\n"
                            f"Stock: *{ticker}*\n"
                            f"Bought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\n"
                            f"Sold @ ₹{pos['exit_price']:.2f} (+₹{pnl_share:.2f}/share)\n"
                            f"Profit Locked: *+₹{total_pnl:,.2f}* 🎉"
                        )
                        print(f"  🎉 {msg.replace('*', '')}")
                        send_telegram_message(msg)

                else:
                    # Initial Stop Loss mode (before target hit)
                    if curr_price <= pos['stop_loss_price'] or bar_low <= pos['stop_loss_price']:
                        pos['status'] = 'CLOSED'
                        pos['exit_price'] = pos['stop_loss_price']
                        pos['exit_reason'] = f'STOP_LOSS_HIT (-₹{STOP_LOSS_INR:g})'
                        pos['exit_time'] = time_str
                        pnl_share = -STOP_LOSS_INR
                        total_pnl = round(pos['quantity'] * pnl_share, 2)

                        msg = (
                            f"🔴 *STOP LOSS TRIGGERED!* ⚠️\n"
                            f"Stock: *{ticker}*\n"
                            f"Bought {pos['quantity']} shares @ ₹{pos['entry_price']:.2f}\n"
                            f"Sold @ ₹{pos['exit_price']:.2f} (-₹{STOP_LOSS_INR:.2f})\n"
                            f"Net Loss: *₹{total_pnl:,.2f}*"
                        )
                        print(f"  ⚠️ {msg.replace('*', '')}")
                        send_telegram_message(msg)

        # Sync active positions status to SQLite outcomes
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
                'close_price': exit_p,
                'high_price': pos['high_price'],
                'low_price': pos['low_price'],
                'exit_price': exit_p,
                'exit_reason': pos['exit_reason'] or 'OPEN',
                'exit_time': pos['exit_time'] or time_str,
                'quantity': pos['quantity'],
                'invested_amount': pos['invested_amount'],
                'pnl_per_share': pnl_share,
                'total_pnl': tot_pnl,
                'pnl_pct': pnl_pct,
                'actual_gain_pct': pnl_pct,
                'max_gain_pct': round(((pos['high_price'] - entry_p) / entry_p) * 100, 2),
                'status': 'TARGET_MET' if 'TARGET' in (pos['exit_reason'] or '') else ('STOP_LOSS' if 'STOP_LOSS' in (pos['exit_reason'] or '') else 'OPEN')
            })

        save_outcomes(date_str, outcomes_to_save)

        if single_pass:
            print("✅ 1-Minute tick pass complete.")
            # Ensure open positions are evaluated against full day's price action
            single_outcomes = []
            for ticker, pos in active_positions.items():
                if pos['status'] == 'OPEN':
                    sim = evaluate_intraday_trade_1m(
                        ticker=ticker,
                        entry_price=pos['entry_price'],
                        target_date_str=date_str,
                        target_rupees=PROFIT_TARGET_INR,
                        stop_loss_rupees=STOP_LOSS_INR,
                        trailing_sl_push=TRAILING_SL_PUSH_INR,
                        trailing_sl_step=TRAILING_SL_STEP_INR,
                        entry_time=pos.get('entry_time')
                    )
                    if sim.get('exit_reason') and sim['exit_reason'] not in ['SESSION_PENDING', 'MARKET_NOT_OPEN_YET']:
                        pos['status'] = 'CLOSED'
                        pos['exit_price'] = sim['exit_price']
                        pos['exit_reason'] = sim['exit_reason']
                        pos['exit_time'] = sim['exit_time']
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
                    'close_price': exit_p,
                    'high_price': pos['high_price'],
                    'low_price': pos['low_price'],
                    'exit_price': exit_p,
                    'exit_reason': pos['exit_reason'] or 'OPEN',
                    'exit_time': pos['exit_time'] or time_str,
                    'quantity': pos['quantity'],
                    'invested_amount': pos['invested_amount'],
                    'pnl_per_share': pnl_share,
                    'total_pnl': tot_pnl,
                    'pnl_pct': pnl_pct,
                    'actual_gain_pct': pnl_pct,
                    'max_gain_pct': round(((pos['high_price'] - entry_p) / entry_p) * 100, 2) if entry_p > 0 else 0.0,
                    'status': 'TARGET_MET' if 'TARGET' in (pos['exit_reason'] or '') else ('STOP_LOSS' if 'STOP_LOSS' in (pos['exit_reason'] or '') else 'OPEN')
                })
            save_outcomes(date_str, single_outcomes)
            break

        if now_ist.weekday() >= 5:
            print("🏛️ Market is closed today (Weekend). Closing 1-minute monitoring daemon.")
            break

        # Check market close time (15:30 IST)
        if now_ist.hour >= 15 and now_ist.minute >= 30:
            print("🌆 Market Close Time Reached (15:30 IST). Closing 1-minute monitoring daemon.")
            # Ensure any still-open positions are closed accurately via minute-by-minute simulation
            final_outcomes = []
            for ticker, pos in active_positions.items():
                if pos['status'] == 'OPEN':
                    sim = evaluate_intraday_trade_1m(
                        ticker=ticker,
                        entry_price=pos['entry_price'],
                        target_date_str=date_str,
                        target_rupees=PROFIT_TARGET_INR,
                        stop_loss_rupees=STOP_LOSS_INR,
                        trailing_sl_push=TRAILING_SL_PUSH_INR,
                        trailing_sl_step=TRAILING_SL_STEP_INR,
                        entry_time=pos.get('entry_time')
                    )
                    pos['status'] = 'CLOSED'
                    pos['exit_price'] = sim['exit_price']
                    pos['exit_reason'] = sim['exit_reason']
                    pos['exit_time'] = sim['exit_time']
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
                    'close_price': exit_p,
                    'high_price': pos['high_price'],
                    'low_price': pos['low_price'],
                    'exit_price': exit_p,
                    'exit_reason': pos['exit_reason'],
                    'exit_time': pos['exit_time'] or '15:30',
                    'quantity': pos['quantity'],
                    'invested_amount': pos['invested_amount'],
                    'pnl_per_share': pnl_share,
                    'total_pnl': tot_pnl,
                    'pnl_pct': pnl_pct,
                    'actual_gain_pct': pnl_pct,
                    'max_gain_pct': round(((pos['high_price'] - entry_p) / entry_p) * 100, 2) if entry_p > 0 else 0.0,
                    'status': 'TARGET_MET' if 'TARGET' in (pos['exit_reason'] or '') else ('STOP_LOSS' if 'STOP_LOSS' in (pos['exit_reason'] or '') else 'CLOSE')
                })
            save_outcomes(date_str, final_outcomes)
            break

        time.sleep(interval_seconds)

if __name__ == "__main__":
    run_intraday_1m_tracker()
