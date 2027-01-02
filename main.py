import argparse
import datetime
import os
import sys
from zoneinfo import ZoneInfo

# Ensure UTF-8 output encoding for Windows PowerShell consoles
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from config import DEFAULT_TECH_TICKERS, TOP_N_PREDICTIONS, MIN_AI_CONFIDENCE_THRESHOLD
from database import init_db, save_predictions, save_outcomes, get_predictions_by_date, get_outcomes_by_date, set_daily_session_status, get_daily_session_status

from ml_model import TechStockPredictor
from reporter import generate_morning_report_markdown, generate_evening_report_markdown
from telegram_bot import send_telegram_message, test_telegram_connection, get_telegram_chat_ids
from intraday_tracker import run_intraday_1m_tracker
from market_news import get_market_context_summary
from market_calendar import is_market_holiday, format_market_holiday_message
from gemini_analyzer import generate_unconfident_market_analysis_markdown

def parse_args():
    parser = argparse.ArgumentParser(description=f"Top {TOP_N_PREDICTIONS} Indian Stocks (< ₹500) Gain Predictor & Intraday 1m Tracker System")
    parser.add_argument(
        "--mode",
        choices=["morning", "evening", "monitor", "analysis", "gemini-analysis", "backtest", "train-initial", "test-telegram", "get-chats", "full-cycle", "full_cycle", "full_pipeline", "telegram-bot", "news"],
        default="morning",
        help="Operation mode: 'morning', 'evening', 'monitor', 'analysis', 'gemini-analysis', 'backtest', 'telegram-bot', 'news', 'train-initial', 'test-telegram', 'get-chats', or 'full-cycle' ('full_pipeline')"
    )
    parser.add_argument(
        "--date",
        type=str,
        default=datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d"),
        help="Target date in YYYY-MM-DD format (default: today IST)"
    )
    parser.add_argument(
        "--send-telegram",
        action="store_true",
        help="Force sending report to Telegram channel regardless of default mode"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-running predictions even if existing predictions already exist for today"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=45,
        help="Number of out-of-sample trading days for --mode backtest (default: 45)"
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Optional max tracking runtime in minutes before cleanly handing off to a continuation stage"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Live intraday monitoring interval in seconds (default: 1.0 second continuous)"
    )
    return parser.parse_args()

def run_train_initial():
    print("🚀 Initializing database and training initial ML model baseline on Indian stocks...")
    init_db()
    predictor = TechStockPredictor()
    mae, samples_count = predictor.train_baseline(DEFAULT_TECH_TICKERS)
    print(f"🎉 Initial model successfully trained on {samples_count} historical samples (MAE: {mae:.4f}).")

from typing import Optional

def run_morning_mode(date_str: str, send_telegram: bool = False, target_chat_id: Optional[str] = None, force: bool = False):
    print(f"🌅 Running Morning Analysis for Top Indian Stocks under ₹500 ({date_str})...")
    init_db()

    # Preserve and reuse existing valid morning predictions if already generated for today
    if not force:
        existing = get_predictions_by_date(date_str)
        if existing and len(existing) >= 1:
            print(f"📌 Preserving active Top {len(existing)} morning predictions already recorded for {date_str}.")
            market_ctx = get_market_context_summary()
            report = generate_morning_report_markdown(date_str, existing, market_context=market_ctx)
            print("\n" + report + "\n")
            if send_telegram:
                print("📤 Sending Morning Report to Telegram Channel...")
                send_telegram_message(report, target_chat_id=target_chat_id)
            return report

    # Halt immediately on stock market holidays (weekends & NSE exchange holidays)
    holiday, _ = is_market_holiday(date_str)
    if holiday:
        msg = format_market_holiday_message(date_str)
        print("\n" + msg + "\n")
        if send_telegram:
            print("📤 Sending Holiday Alert to Telegram Channel...")
            send_telegram_message(msg, target_chat_id=target_chat_id)
        return msg

    predictor = TechStockPredictor()
    top_picks = predictor.predict_top_5_gainers(DEFAULT_TECH_TICKERS)
    if not top_picks:
        market_ctx = getattr(predictor, 'last_market_context', None) or get_market_context_summary()
        evaluated_picks = getattr(predictor, 'last_evaluated_picks', None)
        candidates = getattr(predictor, 'last_candidates', None)

        msg = generate_unconfident_market_analysis_markdown(
            date_str=date_str,
            market_context=market_ctx,
            evaluated_picks=evaluated_picks,
            candidates=candidates
        )
        print("\n" + msg + "\n")
        # Only wipe predictions if no valid predictions were already stored today
        existing = get_predictions_by_date(date_str)
        if not existing:
            save_predictions(date_str, [])
            # Persist rich market status & Gemini reasoning in session status notes
            ind_s = market_ctx.get("indian_status", "NEUTRAL")
            ind_p = market_ctx.get("indian_avg_pct", 0.0)
            glob_s = market_ctx.get("global_status", "NEUTRAL")
            set_daily_session_status(
                date_str,
                "AI_UNCONFIDENT",
                f"Indian Market: {ind_s} ({ind_p:+.2f}%) | Global Cues: {glob_s} | Confidence threshold >={MIN_AI_CONFIDENCE_THRESHOLD:.0f}% not met"
            )
        if send_telegram:
            print("📤 Sending Alert to Telegram Channel...")
            send_telegram_message(msg, target_chat_id=target_chat_id)
        return msg

    # Save to database
    save_predictions(date_str, top_picks)
    print(f"💾 Top {len(top_picks)} predictions (< ₹500) saved to database for date {date_str}.")

    # Generate Morning Report with Global Cues and Gemini Insights
    report = generate_morning_report_markdown(
        date_str,
        top_picks,
        market_context=getattr(predictor, 'last_market_context', None)
    )
    print("\n" + report + "\n")

    if send_telegram:
        print("📤 Sending Morning Report to Telegram Channel...")
        send_telegram_message(report, target_chat_id=target_chat_id)
    return report

def run_evening_mode(date_str: str, send_telegram: bool = True, target_chat_id: Optional[str] = None):
    print(f"🌆 Running Evening Post-Market Close Analysis & ML Retraining for {date_str}...")
    init_db()
    holiday, _ = is_market_holiday(date_str)
    if holiday and not get_predictions_by_date(date_str) and not get_outcomes_by_date(date_str):
        msg = format_market_holiday_message(date_str)
        print("\n" + msg + "\n")
        if send_telegram:
            print("📤 Sending Holiday Alert to Telegram Channel...")
            send_telegram_message(msg, target_chat_id=target_chat_id)
        return msg

    predictor = TechStockPredictor()

    summary = predictor.retrain_evening_feedback_loop(date_str, DEFAULT_TECH_TICKERS)
    if summary.get('status') == 'AI_UNCONFIDENT':
        session_info = get_daily_session_status(date_str) or {}
        unconf_report = generate_unconfident_market_analysis_markdown(
            date_str=date_str,
            market_context=get_market_context_summary(),
            saved_notes=session_info.get('notes', '')
        )
        msg = (
            f"🌆 *Evening Market Summary ({date_str}):*\n"
            f"🛡️ *AI was not confident for today's market.*\n"
            f"No trades were placed today as no stocks (< ₹500) met the required >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold.\n"
            f"💰 Capital is 100% preserved. Ready for the next trading session! 🚀\n\n"
            f"{unconf_report}"
        )
        print("\n" + msg + "\n")
        if send_telegram:
            print("📤 Sending Alert to Telegram Channel...")
            send_telegram_message(msg, target_chat_id=target_chat_id)
        return msg

    if summary.get('status') == 'NO_PREDICTIONS':
        msg = (
            f"⚠️ *Evening Market Alert ({date_str}):*\n"
            f"No morning predictions were recorded for {date_str}.\n"
            f"Evening P&L report cannot be generated without morning session predictions."
        )
        print("\n" + msg + "\n")
        if send_telegram:
            print("📤 Sending Alert to Telegram Channel...")
            send_telegram_message(msg, target_chat_id=target_chat_id)
        return msg

    # Generate Detailed Evening Report
    report = generate_evening_report_markdown(date_str, summary)
    print("\n" + report + "\n")

    # Send Evening Report to Telegram channel (User explicitly requested detailed evening report to telegram)
    if send_telegram:
        print("📤 Sending Detailed Evening Report to Telegram Channel...")
        send_telegram_message(report, target_chat_id=target_chat_id)
    return report

def _write_github_output(key: str, value: str) -> None:
    """Write key=value to GITHUB_OUTPUT when executing inside GitHub Actions."""
    gh_out = os.getenv("GITHUB_OUTPUT")
    if gh_out:
        try:
            with open(gh_out, "a", encoding="utf-8") as f:
                f.write(f"{key}={value}\n")
        except Exception as e:
            print(f"Notice: Could not write GITHUB_OUTPUT ({e}).")


def run_full_cycle_mode(date_str: str, send_telegram: bool = True, target_chat_id: Optional[str] = None, force: bool = False, max_minutes: Optional[float] = None):
    """
    Execute complete end-to-end trading pipeline cycle:
    1. Analysis & Prediction at trigger time (Gemini AI + Global & Indian Market Cues) -> Telegram
    2. 1-Minute Live Intraday Tracker (active during market hours until 15:30 IST or max_minutes handoff)
    3. Evening Post-Market Close P&L Breakdown & Continuous ML Retraining -> Telegram
    """
    from zoneinfo import ZoneInfo
    print(f"🔄 Executing Full Pipeline Cycle for {date_str}...")
    
    # Phase 1: Morning / Live Intraday Prediction
    print("🌅 Phase 1: Checking / Generating Live Predictions (< ₹500 stocks)...")
    existing = get_predictions_by_date(date_str) if not force else None
    if existing and len(existing) >= 1 and not force:
        print(f"📌 Phase 1: Reusing existing Top {len(existing)} morning predictions recorded for {date_str}.")
        morning_res = generate_morning_report_markdown(date_str, existing, market_context=get_market_context_summary())
    else:
        holiday, _ = is_market_holiday(date_str)
        if holiday:
            msg = format_market_holiday_message(date_str)
            print("\n" + msg + "\n")
            if send_telegram:
                print("📤 Sending Holiday Alert to Telegram Channel...")
                send_telegram_message(msg, target_chat_id=target_chat_id)
            return msg

        morning_res = run_morning_mode(date_str, send_telegram=send_telegram, target_chat_id=target_chat_id, force=force)
        if morning_res and "AI is not confident" in str(morning_res):
            print(f"🛑 Halting full cycle for {date_str}: AI is not confident for today's market. Capital preserved.")
            return morning_res

    # Phase 2: Intraday 1-Minute Monitoring
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    is_trading_hours = (
        now_ist.weekday() < 5
        and (now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 15))
        and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute <= 30))
    )

    if is_trading_hours:
        print("⏱️ Phase 2: Live Continuous 1-Second Intraday Monitoring until Market Close (15:30 IST)...")
        tracker_status = run_intraday_1m_tracker(date_str=date_str, max_minutes=max_minutes)
    else:
        print("ℹ️ Phase 2: Outside market hours. Running single-pass intraday price sync...")
        tracker_status = run_intraday_1m_tracker(date_str=date_str, single_pass=True)

    if tracker_status == "HANDOFF":
        print("🔁 Stage 1 runtime cap reached before market close; handing off remaining monitoring + Evening P&L to continuation stage.")
        _write_github_output("needs_continuation", "true")
        return "HANDOFF"

    _write_github_output("needs_continuation", "false")
    # Phase 3: Evening P&L & Retraining
    print("🌆 Phase 3: Generating Evening P&L Report & Retraining ML Model...")
    run_evening_mode(date_str, send_telegram=send_telegram, target_chat_id=target_chat_id)

def run_analysis_mode(date_str: str, send_telegram: bool = True, target_chat_id: Optional[str] = None):
    """Generate and send transparent Gemini AI Deep Selection & News Impact Analysis."""
    print(f"🧠 Generating Gemini AI Deep Stock Selection & News Impact Analysis for {date_str}...")
    init_db()
    from gemini_analyzer import run_gemini_deep_analysis
    report = run_gemini_deep_analysis(date_str)
    print("\n" + report + "\n")
    if send_telegram:
        print("📤 Sending Gemini Deep Analysis to Telegram Channel...")
        send_telegram_message(report, target_chat_id=target_chat_id)
    return report

def main():
    args = parse_args()
    date_str = args.date

    if args.mode == "train-initial":
        run_train_initial()
    elif args.mode == "morning":
        run_morning_mode(date_str, send_telegram=args.send_telegram, force=args.force)
    elif args.mode in ["analysis", "gemini-analysis"]:
        run_analysis_mode(date_str, send_telegram=True)
    elif args.mode == "backtest":
        from backtester import run_walk_forward_backtest, format_backtest_report_markdown
        print(f"🧪 Running zero-lookahead walk-forward backtest ({args.days} sessions)...")
        stats = run_walk_forward_backtest(lookback_days=args.days)
        report = format_backtest_report_markdown(stats)
        print("\n" + report + "\n")
        if args.send_telegram:
            send_telegram_message(report)
    elif args.mode == "evening":
        run_evening_mode(date_str, send_telegram=True)
    elif args.mode == "monitor":
        tracker_status = run_intraday_1m_tracker(date_str=date_str, interval_seconds=args.interval, max_minutes=args.max_minutes)
        _write_github_output("needs_continuation", "true" if tracker_status == "HANDOFF" else "false")
    elif args.mode == "test-telegram":
        print("📲 Testing Telegram Bot connectivity...")
        test_telegram_connection()
    elif args.mode == "get-chats":
        print("🔍 Fetching Telegram Chat & Group IDs...")
        get_telegram_chat_ids()
    elif args.mode == "telegram-bot":
        from telegram_bot import run_telegram_listener
        print("🤖 Launching Standalone Interactive Telegram Bot Listener...")
        run_telegram_listener()
    elif args.mode == "news":
        from market_news import get_market_context_summary
        print("🌐 Fetching Global Market Cues & Pre-Market Financial News...")
        ctx = get_market_context_summary()
        print("\n" + ctx.get("summary_text", ""))
        print("\n📰 Domestic News Headlines:")
        print(ctx.get("formatted_news_text", ""))
    elif args.mode in ["full-cycle", "full_cycle", "full_pipeline"]:
        run_full_cycle_mode(date_str, send_telegram=True, force=args.force, max_minutes=args.max_minutes)

if __name__ == "__main__":
    main()

