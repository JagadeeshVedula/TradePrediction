import sys
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from config import (
    SUB_500_NSE_TICKERS,
    MAX_STOCK_PRICE,
    INVESTMENT_PER_STOCK,
    TOP_N_PREDICTIONS,
    MIN_AI_CONFIDENCE_THRESHOLD,
    MIN_DAILY_TURNOVER_CR,
    MAX_PICKS_PER_SECTOR,
    get_ticker_sector,
    estimate_trade_charges,
    compute_trade_risk_levels,
)
from data_fetcher import (
    FEATURE_COLUMNS,
    compute_technical_indicators,
    compute_trailing_sl_level,
    normalize_ticker,
    _to_scalar,
)
from candlestick_analyzer import analyze_candlestick_price_action
from ml_model import TechStockPredictor


def _load_universe_indicators(
    tickers: List[str],
    period: str = "1y",
    preloaded_data: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load daily OHLCV and compute technical indicators for each candidate ticker."""
    enriched: Dict[str, pd.DataFrame] = {}

    if preloaded_data is not None:
        raw_map = {normalize_ticker(k): v.copy() for k, v in preloaded_data.items() if v is not None and not v.empty}
    else:
        norm_tickers = list(dict.fromkeys(normalize_ticker(t) for t in tickers))
        raw_map = {}
        try:
            for start in range(0, len(norm_tickers), 40):
                chunk = norm_tickers[start:start + 40]
                bulk = yf.download(chunk, period=period, interval="1d", group_by="ticker", progress=False, timeout=15)
                if not bulk.empty:
                    for t in chunk:
                        try:
                            t_df = bulk[t].dropna(how="all") if isinstance(bulk.columns, pd.MultiIndex) else bulk
                            if not t_df.empty:
                                raw_map[t] = t_df.copy()
                        except Exception:
                            continue
        except Exception as e:
            print(f"⚠️ Bulk download warning in backtester: {e}")

    for ticker, df in raw_map.items():
        try:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            if len(df) < 55:
                continue
            df.index = pd.to_datetime(df.index)
            if getattr(df.index, "tz", None) is not None:
                df.index = df.index.tz_localize(None)
            df_ind = compute_technical_indicators(df)
            enriched[ticker] = df_ind
        except Exception:
            continue

    return enriched


def _simulate_daily_bar_outcome(
    entry_price: float,
    day_high: float,
    day_low: float,
    day_close: float,
    atr_pct: float,
    quantity: int,
) -> Dict[str, Any]:
    """
    Simulate intraday trade execution conservatively on a historical daily OHLC bar.
    If both initial SL and Target were touched on the same daily bar, assumes stop loss hit first
    (pessimistic path) to avoid inflating backtest win rates without 1-minute tick data.
    """
    risk = compute_trade_risk_levels(entry_price, atr_pct=atr_pct)
    target_price = round(entry_price + risk["target_rupees"], 2)
    initial_sl = round(entry_price - risk["stop_loss_rupees"], 2)
    push_rs = risk["trailing_sl_push"]
    step_rs = risk["trailing_sl_step"]

    if day_low <= initial_sl:
        # Conservative tie-breaker: assume stop loss triggered if low breached initial SL
        exit_price = round(min(entry_price, initial_sl), 2)
        exit_reason = f"STOP_LOSS_HIT (-₹{risk['stop_loss_rupees']:g})"
    elif day_high >= target_price:
        trailing_sl, _, _ = compute_trailing_sl_level(
            day_high, target_price, initial_sl, push_rs, step_rs
        )
        exit_price = round(max(trailing_sl, day_close), 2)
        pnl_s = round(exit_price - entry_price, 2)
        exit_reason = (
            f"TARGET_MET_TRAILING_STOP (+₹{pnl_s:g})"
            if exit_price == trailing_sl or day_close <= trailing_sl
            else f"TARGET_MET_MARKET_CLOSE (+₹{pnl_s:g})"
        )
    else:
        exit_price = round(day_close, 2)
        exit_reason = "MARKET_CLOSE"

    pnl_per_share = round(exit_price - entry_price, 2)
    gross_pnl = round(quantity * pnl_per_share, 2)
    charges = estimate_trade_charges(entry_price, exit_price, quantity)
    net_pnl = round(gross_pnl - charges, 2)

    return {
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "pnl_per_share": pnl_per_share,
        "gross_pnl": gross_pnl,
        "charges": charges,
        "net_pnl": net_pnl,
    }


def run_walk_forward_backtest(
    tickers: Optional[List[str]] = None,
    lookback_days: int = 45,
    period: str = "1y",
    preloaded_data: Optional[Dict[str, pd.DataFrame]] = None,
    confidence_threshold: float = MIN_AI_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Zero-lookahead walk-forward backtester:
    1. Splits historical bars chronologically BEFORE `test_start_date` for training.
    2. Replays each out-of-sample trading day using prior-day closed features + opening price,
       liquidity floor, ATR-scaled risk levels, sector diversification, and transaction charges.
    """
    universe = tickers or SUB_500_NSE_TICKERS
    enriched = _load_universe_indicators(universe, period=period, preloaded_data=preloaded_data)

    if not enriched:
        return {
            "status": "NO_DATA",
            "sessions_evaluated": 0,
            "trades": [],
            "message": "No sufficient historical market data loaded for backtest.",
        }

    all_dates = sorted({dt for df in enriched.values() for dt in df.dropna(subset=FEATURE_COLUMNS).index})
    if len(all_dates) < max(20, lookback_days + 15):
        lookback_days = max(5, len(all_dates) // 3)

    test_dates = all_dates[-lookback_days:]
    if len(test_dates) < 2:
        return {"status": "INSUFFICIENT_DATES", "sessions_evaluated": 0, "trades": []}

    test_start_date = test_dates[0]

    # Build strict pre-test training set (zero future leakage)
    X_parts, y_parts = [], []
    target_col = "target_risk_adj_gain"
    for df in enriched.values():
        pre_df = df[df.index < test_start_date].dropna(subset=FEATURE_COLUMNS + [target_col])
        if not pre_df.empty:
            X_parts.append(pre_df[FEATURE_COLUMNS])
            y_parts.append(pre_df[target_col])

    if not X_parts:
        return {"status": "INSUFFICIENT_TRAIN_DATA", "sessions_evaluated": 0, "trades": []}

    X_train = pd.concat(X_parts, ignore_index=True)
    y_train = pd.concat(y_parts, ignore_index=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model_rf = RandomForestRegressor(n_estimators=100, max_depth=7, min_samples_leaf=8, n_jobs=-1, random_state=42)
    model_gb = GradientBoostingRegressor(n_estimators=100, max_depth=4, min_samples_leaf=8, random_state=42)
    model_rf.fit(X_scaled, y_train)
    model_gb.fit(X_scaled, y_train)

    # Precompute vectorized ML predictions per ticker across test window (200x faster than row-by-row)
    ticker_pred_map: Dict[str, pd.Series] = {}
    for ticker, df in enriched.items():
        valid_sub = df.dropna(subset=FEATURE_COLUMNS)
        if not valid_sub.empty:
            x_sc_all = scaler.transform(valid_sub[FEATURE_COLUMNS])
            exp_arr = (model_rf.predict(x_sc_all) + model_gb.predict(x_sc_all)) / 2.0
            ticker_pred_map[ticker] = pd.Series(exp_arr, index=valid_sub.index)

    # Track Nifty or universe average opening gap as pre-trade macro regime check
    nifty_gaps: Dict[pd.Timestamp, float] = {}
    if preloaded_data is None:
        try:
            n_df = yf.download("^NSEI", period=period, interval="1d", progress=False)
            if not n_df.empty:
                if isinstance(n_df.columns, pd.MultiIndex):
                    n_df.columns = n_df.columns.get_level_values(0)
                n_df.index = pd.to_datetime(n_df.index)
                if getattr(n_df.index, "tz", None) is not None:
                    n_df.index = n_df.index.tz_localize(None)
                prev_c = n_df["Close"].shift(1)
                gap_series = ((n_df["Open"] - prev_c) / (prev_c + 1e-9)) * 100
                nifty_gaps = gap_series.dropna().to_dict()
        except Exception:
            pass

    trades: List[Dict[str, Any]] = []
    recent_sl_counts: Dict[str, int] = {}
    sessions_traded = 0
    sessions_preserved = 0
    cumulative_equity = 0.0
    peak_equity = 0.0
    max_drawdown = 0.0

    for idx_pos in range(1, len(test_dates)):
        prev_date = test_dates[idx_pos - 1]
        trade_date = test_dates[idx_pos]

        day_candidates = []
        for ticker, df in enriched.items():
            if prev_date not in df.index or trade_date not in df.index:
                continue

            feat_row = df.loc[prev_date]
            if feat_row[FEATURE_COLUMNS].isna().any():
                continue

            bar = df.loc[trade_date]
            entry_price = round(_to_scalar(bar["Open"]), 2)
            if entry_price <= 0 or (MAX_STOCK_PRICE and entry_price >= MAX_STOCK_PRICE):
                continue

            avg_turnover_cr = _to_scalar(feat_row["avg_turnover_cr"]) if "avg_turnover_cr" in feat_row and not pd.isna(feat_row["avg_turnover_cr"]) else None
            if avg_turnover_cr is not None and avg_turnover_cr > 0 and avg_turnover_cr < MIN_DAILY_TURNOVER_CR:
                continue

            features = {col: _to_scalar(feat_row[col]) for col in FEATURE_COLUMNS}
            exp_gain = float(ticker_pred_map[ticker].loc[prev_date]) if (ticker in ticker_pred_map and prev_date in ticker_pred_map[ticker].index) else 0.0
            price_action = analyze_candlestick_price_action(df.loc[:prev_date].tail(25))

            conf = TechStockPredictor.score_technical_confluence(
                features=features,
                expected_gain=exp_gain,
                recent_sl_count=recent_sl_counts.get(ticker, 0),
                price_action=price_action,
            )

            # Macro opening headwind check (zero lookahead: only uses Nifty gap at Open)
            if nifty_gaps.get(trade_date, 0.0) <= -0.35:
                conf = round(max(45.0, conf - 4.0), 1)

            if conf >= confidence_threshold:
                day_candidates.append({
                    "ticker": ticker,
                    "sector": get_ticker_sector(ticker),
                    "confidence_score": conf,
                    "expected_gain_pct": exp_gain,
                    "entry_price": entry_price,
                    "day_high": round(_to_scalar(bar["High"]), 2),
                    "day_low": round(_to_scalar(bar["Low"]), 2),
                    "day_close": round(_to_scalar(bar["Close"]), 2),
                    "atr_pct": float(features.get("atr_pct", 1.8)),
                })

        if not day_candidates:
            sessions_preserved += 1
            continue

        day_candidates.sort(key=lambda c: (c["confidence_score"], c["expected_gain_pct"]), reverse=True)

        selected = []
        sector_counts: Dict[str, int] = {}
        for c in day_candidates:
            sec = c["sector"]
            if sector_counts.get(sec, 0) >= MAX_PICKS_PER_SECTOR:
                continue
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
            selected.append(c)
            if len(selected) >= TOP_N_PREDICTIONS:
                break

        if not selected:
            sessions_preserved += 1
            continue

        sessions_traded += 1
        for pick in selected:
            qty = max(1, int(INVESTMENT_PER_STOCK / pick["entry_price"]))
            sim = _simulate_daily_bar_outcome(
                entry_price=pick["entry_price"],
                day_high=pick["day_high"],
                day_low=pick["day_low"],
                day_close=pick["day_close"],
                atr_pct=pick["atr_pct"],
                quantity=qty,
            )

            if "STOP_LOSS" in sim["exit_reason"]:
                recent_sl_counts[pick["ticker"]] = recent_sl_counts.get(pick["ticker"], 0) + 1
            elif "TARGET" in sim["exit_reason"]:
                recent_sl_counts[pick["ticker"]] = max(0, recent_sl_counts.get(pick["ticker"], 0) - 1)

            cumulative_equity = round(cumulative_equity + sim["net_pnl"], 2)
            peak_equity = max(peak_equity, cumulative_equity)
            max_drawdown = max(max_drawdown, round(peak_equity - cumulative_equity, 2))

            trades.append({
                "date": trade_date.strftime("%Y-%m-%d"),
                "ticker": pick["ticker"],
                "sector": pick["sector"],
                "confidence_score": pick["confidence_score"],
                "entry_price": pick["entry_price"],
                "exit_price": sim["exit_price"],
                "quantity": qty,
                "exit_reason": sim["exit_reason"],
                "gross_pnl": sim["gross_pnl"],
                "charges": sim["charges"],
                "net_pnl": sim["net_pnl"],
            })

    total_trades = len(trades)
    wins = [t for t in trades if t["net_pnl"] > 0]
    losses = [t for t in trades if t["net_pnl"] <= 0]
    win_rate = round((len(wins) / total_trades) * 100, 1) if total_trades > 0 else 0.0
    total_gross = round(sum(t["gross_pnl"] for t in trades), 2)
    total_charges = round(sum(t["charges"] for t in trades), 2)
    total_net = round(sum(t["net_pnl"] for t in trades), 2)
    gross_win_sum = sum(t["net_pnl"] for t in wins)
    gross_loss_sum = abs(sum(t["net_pnl"] for t in losses))
    profit_factor = round(gross_win_sum / gross_loss_sum, 2) if gross_loss_sum > 0 else (99.0 if gross_win_sum > 0 else 0.0)
    expectancy = round(total_net / total_trades, 2) if total_trades > 0 else 0.0

    return {
        "status": "OK",
        "start_date": test_dates[1].strftime("%Y-%m-%d"),
        "end_date": test_dates[-1].strftime("%Y-%m-%d"),
        "sessions_evaluated": len(test_dates) - 1,
        "sessions_traded": sessions_traded,
        "sessions_preserved": sessions_preserved,
        "total_trades": total_trades,
        "wins_count": len(wins),
        "losses_count": len(losses),
        "win_rate_pct": win_rate,
        "total_gross_pnl": total_gross,
        "total_charges": total_charges,
        "total_net_pnl": total_net,
        "profit_factor": profit_factor,
        "expectancy_per_trade": expectancy,
        "max_drawdown_inr": max_drawdown,
        "train_samples": len(X_train),
        "trades": trades,
    }


def format_backtest_report_markdown(stats: Dict[str, Any]) -> str:
    """Format walk-forward backtest results cleanly for console or Telegram."""
    if stats.get("status") != "OK":
        return f"⚠️ Backtest did not run: {stats.get('message', stats.get('status'))}"

    net_emoji = "🟢" if stats["total_net_pnl"] >= 0 else "🔴"
    lines = [
        f"📊 *WALK-FORWARD BACKTEST REPORT ({stats['start_date']} to {stats['end_date']})*",
        "───────────────────────────",
        f"• *Sessions Evaluated:* {stats['sessions_evaluated']} ({stats['sessions_traded']} Traded | {stats['sessions_preserved']} Capital Preserved)",
        f"• *Total Trades (< ₹500, >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}%):* {stats['total_trades']} ({stats['wins_count']}W / {stats['losses_count']}L)",
        f"• *Net Win Rate:* *{stats['win_rate_pct']:.1f}%*",
        f"• *Gross P&L:* ₹{stats['total_gross_pnl']:+,.2f}",
        f"• *Est. Brokerage / STT / Slippage:* -₹{stats['total_charges']:,.2f}",
        f"• *Net Realized P&L:* {net_emoji} *₹{stats['total_net_pnl']:+,.2f}*",
        f"• *Profit Factor:* {stats['profit_factor']:.2f} | *Expectancy / Trade:* ₹{stats['expectancy_per_trade']:+,.2f}",
        f"• *Max Drawdown:* ₹{stats['max_drawdown_inr']:,.2f}",
        f"• *Out-of-Sample Train Base:* {stats['train_samples']} bars prior to {stats['start_date']}",
    ]
    return "\n".join(lines)
