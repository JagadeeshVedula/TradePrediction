from typing import List, Dict, Any, Optional

from config import (
    PROFIT_TARGET_INR, STOP_LOSS_INR, TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR,
    PROFIT_TARGET_PCT, STOP_LOSS_PCT, TRAILING_LOCK_PCT, TRAILING_STEP_PCT,
    PRE_10AM_PROFIT_TARGET_PCT, PRE_10AM_DISASTER_STOP_PCT, estimate_trade_charges
)

def _get_curr_symbol(ticker: str) -> str:
    """Return ₹ for Indian stocks (default currency)."""
    return "₹"

def generate_morning_report_markdown(date_str: str, predictions: List[Dict[str, Any]], market_context: Optional[Dict[str, Any]] = None) -> str:
    """Generate detailed Morning Report formatted for Telegram and console."""
    lines = []
    lines.append(f"🌅 *TOP {len(predictions)} INDIAN STOCKS (< ₹500) GAIN PREDICTION* 🚀")
    lines.append(f"📅 *Date:* {date_str} | *NSE Intraday Trading Strategy (< ₹500)*")
    lines.append("───────────────────────────")
    
    # Live Indian Market & Global Cues Status (GREEN / RED)
    if market_context:
        from market_news import format_market_status_lines
        status_lines = format_market_status_lines(market_context)
        if status_lines:
            lines.extend(status_lines)
        else:
            tone = market_context.get("overall_tone", "NEUTRAL")
            tone_badge = "🟢 GREEN (BULLISH)" if tone == "BULLISH" else ("🔴 RED (BEARISH)" if tone == "BEARISH" else "🟡 MIXED/NEUTRAL")
            lines.append(f"🌐 *MARKET STATUS:* {tone_badge}")

        news_items = market_context.get("news_items", [])
        if news_items:
            lines.append(f"📰 *Moneycontrol / TOI Pulse:* _{news_items[0]['title']}_")

        lines.append("🧠 *AI Engine:* Google Gemini + Technical Ensemble Fusion")
        lines.append("───────────────────────────")

    lines.append(f"💼 *Investment Rules:* Assumed ₹25,000 on each stock < ₹500 (Total: ₹{25000 * len(predictions):,})")
    lines.append(
        f"🎯 *Exit Strategy:* Pre-10:00 AM Sell on +{PRE_10AM_PROFIT_TARGET_PCT*100:.1f}% (Disaster SL -{PRE_10AM_DISASTER_STOP_PCT*100:.1f}%) | "
        f"Post-10:00 AM ATR-Adaptive Target ~+{PROFIT_TARGET_PCT*100:.1f}% "
        f"(Trailing SL locks ~+{TRAILING_LOCK_PCT*100:.1f}% profit on target hit, then trails ~+{TRAILING_STEP_PCT*100:.1f}%) / Initial SL ~-{STOP_LOSS_PCT*100:.1f}%"
    )
    lines.append("───────────────────────────")
    lines.append("")

    total_allocated = 0.0

    for item in predictions:
        rank = item.get('rank', 1)
        ticker = item.get('ticker')
        curr = _get_curr_symbol(ticker)
        buy_p = float(item.get('buy_price') or item.get('starting_price', 0.0))
        day_open = float(item.get('day_open') or item.get('open_price') or buy_p)
        day_high = float(item.get('day_high') or item.get('high_price') or buy_p)
        day_low = float(item.get('day_low') or item.get('low_price') or buy_p)
        target_p = float(item.get('target_price', buy_p + PROFIT_TARGET_INR))
        stop_l = float(item.get('stop_loss', buy_p - STOP_LOSS_INR))
        target_diff = round(target_p - buy_p, 2)
        sl_diff = round(buy_p - stop_l, 2)
        conf = item.get('confidence_score', 0.0)
        qty = item.get('quantity', max(1, int(25000 / buy_p)) if buy_p > 0 else 0)
        inv_amt = item.get('invested_amount', round(qty * buy_p, 2))
        total_allocated += inv_amt
        reasons = item.get('signal_reasons', 'Bullish Technical Momentum')
        
        conf_badge = f"{conf:.1f}% 🔥" if conf >= 85 else f"{conf:.1f}%"
        entry_time = item.get('entry_time', '')
        is_wait_candle = str(entry_time).strip().upper().startswith("WAIT")
        buy_label = f"Purchased Price (@ {entry_time} IST)" if (entry_time and not is_wait_candle) else "Purchased Price"

        lines.append(f"*{rank}. {ticker}* 📈")
        lines.append(f"  • *Starting Price (Open):* {curr}{day_open:.2f}")
        if is_wait_candle:
            trig_p = float(item.get('ideal_entry_price') or buy_p)
            lines.append(f"  • *Order Status:* ⏳ *WAITING FOR BEST CANDLE ENTRY* (Watch ~{curr}{trig_p:.2f} | < ₹500)")
        else:
            lines.append(f"  • *{buy_label}:* {curr}{buy_p:.2f} (< ₹500)")
        lines.append(f"  • *Day High Price:* {curr}{day_high:.2f} | *Day Lowest Price:* {curr}{day_low:.2f}")
        lines.append(f"  • *Shares Quantity:* {qty} shares")
        lines.append(f"  • *Capital Invested:* {curr}{inv_amt:,.2f}")
        lines.append(f"  • *Target Price:* {curr}{target_p:.2f} (+₹{target_diff:.2f} ➔ Trailing SL locks profit)")
        lines.append(f"  • *Initial Stop Loss:* {curr}{stop_l:.2f} (-₹{sl_diff:.2f})")
        lines.append(f"  • *AI Confidence:* {conf_badge}")
        pa_summary = item.get('price_action_summary')
        if pa_summary:
            lines.append(f"  • *Price Action & Context:* _{pa_summary}_")
        lines.append(f"  • *Key Signals:* _{reasons}_")
        lines.append("")

    lines.append("───────────────────────────")
    lines.append(f"💰 *TOTAL PORTFOLIO ALLOCATION:* {curr}{total_allocated:,.2f}")
    lines.append("⏱️ *Continuous Live Tracker:* Monitoring every 1 second for entry confirmation & trailing SL")
    lines.append("🔔 *Evening Report:* Detailed profit/loss breakdown per share will be generated after close!")
    
    return "\n".join(lines)


def generate_evening_report_markdown(date_str: str, summary: Dict[str, Any]) -> str:
    """Generate detailed Evening Closing Market Analysis & Retraining Report."""
    predictions = summary.get('predictions', [])
    outcomes = summary.get('outcomes', [])
    win_rate = summary.get('win_rate_pct', 0.0)
    wins_count = summary.get('wins_count', 0)
    total_count = summary.get('total_count', 0)
    mae = summary.get('mae', 0.0)

    # Index outcomes by ticker
    outcomes_map = {o['ticker']: o for o in outcomes}

    lines = []
    lines.append(f"🌆 *EVENING INTRADAY PROFIT & LOSS REPORT* 📊")
    lines.append(f"📅 *Date:* {date_str} | *NSE Intraday Performance (< ₹500 Stocks)*")
    lines.append("───────────────────────────")
    lines.append(f"🎯 *SHARE-BY-SHARE PROFIT & LOSS BREAKDOWN:*")
    lines.append("")

    total_invested_portfolio = 0.0
    total_pnl_portfolio = 0.0
    total_charges_portfolio = 0.0
    targets_met_count = 0
    stop_loss_count = 0
    market_close_count = 0

    for p in predictions:
        ticker = p['ticker']
        curr = _get_curr_symbol(ticker)
        buy_p = float(p['starting_price'])
        
        actual = outcomes_map.get(ticker)
        if actual:
            raw_exit_p = actual.get('exit_price')
            if raw_exit_p is not None and float(raw_exit_p) > 0:
                exit_p = float(raw_exit_p)
            else:
                exit_p = float(actual.get('close_price') or buy_p)

            day_open = float(actual.get('open_price') or p.get('day_open') or buy_p)
            day_high = float(actual.get('high_price') or p.get('day_high') or max(buy_p, exit_p))
            day_low_raw = float(actual.get('low_price') or p.get('day_low') or min(buy_p, exit_p))
            day_low = day_low_raw if day_low_raw > 0 else min(buy_p, exit_p)
            raw_close_p = actual.get('close_price')
            close_p = float(raw_close_p) if (raw_close_p is not None and float(raw_close_p) > 0) else exit_p

            exit_reason = actual.get('exit_reason') or 'MARKET_CLOSE'
            exit_time = actual.get('exit_time') or '15:30'
            qty = int(actual.get('quantity') or 0) or (max(1, int(25000 / buy_p)) if buy_p > 0 else 0)
            inv_amt = float(actual.get('invested_amount') or 0.0) or round(qty * buy_p, 2)
            
            raw_pnl_share = actual.get('pnl_per_share')
            if raw_pnl_share is not None and not (raw_pnl_share == 0.0 and exit_p != buy_p):
                pnl_share = float(raw_pnl_share)
            else:
                pnl_share = round(exit_p - buy_p, 2)

            is_cancelled = "CANCELLED" in exit_reason or "WAITING_CANDLE_ENTRY" in exit_reason
            stock_pnl = 0.0 if is_cancelled else round(qty * pnl_share, 2)
            charges = 0.0 if is_cancelled else float(actual.get('charges') or estimate_trade_charges(buy_p, exit_p, qty))
            net_stock_pnl = round(stock_pnl - charges, 2)
            pnl_pct = 0.0 if is_cancelled else (round((stock_pnl / inv_amt) * 100, 2) if inv_amt > 0 else 0.0)

            if not is_cancelled:
                total_invested_portfolio += inv_amt
                total_pnl_portfolio += stock_pnl
                total_charges_portfolio += charges

            if is_cancelled:
                status_badge = "🛡️ *ORDER SKIPPED (NO CANDLE CONFIRMATION — ₹0.00)*"
            elif "EARLY_TARGET" in exit_reason:
                status_badge = f"🚀 *PRE-10AM EARLY TARGET HIT (+₹{pnl_share:.2f})*"
                targets_met_count += 1
            elif "TARGET" in exit_reason:
                if "TRAILING" in exit_reason:
                    status_badge = f"🎯 *TARGET HIT (TRAILING STOP SOLD @ {curr}{exit_p:.2f} | +₹{pnl_share:.2f})*"
                elif "MARKET_CLOSE" in exit_reason:
                    status_badge = f"🎯 *TARGET MET (HELD TO EOD @ {curr}{exit_p:.2f} | +₹{pnl_share:.2f})*"
                else:
                    status_badge = f"🎯 *TARGET HIT (+₹{pnl_share:.2f})*"
                targets_met_count += 1
            elif "STOP_LOSS" in exit_reason:
                status_badge = f"🔴 *STOP-LOSS HIT (₹{pnl_share:+.2f})*"
                stop_loss_count += 1
            elif "MARKET_NOT_OPEN" in exit_reason or "PENDING" in exit_reason:
                status_badge = "⏳ *MARKET SESSION PENDING*"
            else:
                market_close_count += 1
                status_badge = "🟢 *GAIN (CLOSE)*" if stock_pnl >= 0 else "🔻 *LOSS (CLOSE)*"

            pnl_emoji = "🟢" if stock_pnl >= 0 else "🔴"

            entry_t = p.get('entry_time', '')
            buy_lbl = f"Purchased Price (@ {entry_t})" if entry_t else "Purchased Price"
            lines.append(f"*{p.get('rank', 1)}. {ticker}*  {status_badge}")
            lines.append(f"  • *Starting Price (Open):* {curr}{day_open:.2f} | *{buy_lbl}:* {curr}{buy_p:.2f}")
            lines.append(f"  • *Day High Price:* {curr}{day_high:.2f} | *Day Lowest Price:* {curr}{day_low:.2f}")
            lines.append(f"  • *Exit Price:* {curr}{exit_p:.2f} (Time: {exit_time}) | *Closing Price:* {curr}{close_p:.2f}")
            lines.append(f"  • *Quantity Bought:* {qty} shares @ ₹25,000 allocation ({curr}{inv_amt:,.2f})")
            clean_reason = exit_reason.replace('_', ' ')
            lines.append(f"  • *Exit Reason:* _{clean_reason}_")

            lines.append(f"  • *P&L per Share:* {curr}{pnl_share:+.2f}")
            lines.append(f"  • *Stock Gross P&L:* {pnl_emoji} *{curr}{stock_pnl:+,.2f}* ({pnl_pct:+.2f}%) | *Est. Charges:* -{curr}{charges:.2f} ➔ *Net:* *{curr}{net_stock_pnl:+,.2f}*")
            lines.append("")
        else:
            day_open = float(p.get('day_open') or buy_p)
            day_high = float(p.get('day_high') or buy_p)
            day_low = float(p.get('day_low') or buy_p)
            lines.append(f"*{p.get('rank', 1)}. {ticker}* - Data Pending")
            lines.append(f"  • *Starting Price (Open):* {curr}{day_open:.2f} | *Purchased Price:* {curr}{buy_p:.2f}")
            lines.append(f"  • *Day High Price:* {curr}{day_high:.2f} | *Day Lowest Price:* {curr}{day_low:.2f}")
            lines.append("")

    total_net_portfolio = round(total_pnl_portfolio - total_charges_portfolio, 2)
    overall_pnl_pct = (total_net_portfolio / total_invested_portfolio * 100) if total_invested_portfolio > 0 else 0.0
    overall_emoji = "🎉 🟢" if total_net_portfolio >= 0 else "⚠️ 🔴"

    lines.append("───────────────────────────")
    lines.append(f"📊 *OVERALL PORTFOLIO SUMMARY:*")
    lines.append(f"  • *Total Amount Invested:* {curr}{total_invested_portfolio:,.2f}")
    lines.append(f"  • *Gross P&L:* {curr}{total_pnl_portfolio:+,.2f} | *Est. Brokerage/STT/Slippage:* -{curr}{total_charges_portfolio:,.2f}")
    lines.append(f"  • *Overall Net Profit/Loss (After Charges):* {overall_emoji} *{curr}{total_net_portfolio:+,.2f}*")
    lines.append(f"  • *Overall Net Return:* *{overall_pnl_pct:+.2f}%*")
    lines.append(f"  • *Execution Summary:* 🎯 {targets_met_count} Target Met | 🔴 {stop_loss_count} Stop-Loss Hit | 🕒 {market_close_count} Closed at EOD")
    lines.append("")
    lines.append(f"🧠 *AI LEARNING & RETRAINING STATUS:*")
    lines.append(f"  • *Outcome Database:* 1-Minute Ticks Recorded in SQLite")
    lines.append(f"  • *Continuous Retraining:* Updated on today's trades (Out-of-Sample MAE: {mae:.4f})")
    lines.append(f"  • *Status:* Ready for Next Trading Session 🚀")

    return "\n".join(lines)


