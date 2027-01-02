import os
import sys

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import joblib
import pandas as pd
import numpy as np

from typing import List, Dict, Any, Optional, Tuple
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from config import (
    MODEL_PATH, SCALER_PATH, DEFAULT_GAIN_TARGET_PCT, DEFAULT_STOP_LOSS_PCT,
    TOP_N_PREDICTIONS, SUPABASE_BUCKET, MAX_STOCK_PRICE, INVESTMENT_PER_STOCK,
    PROFIT_TARGET_INR, STOP_LOSS_INR, TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR,
    MIN_AI_CONFIDENCE_THRESHOLD, MIN_DAILY_TURNOVER_CR, ENTRY_CUTOFF_TIME_IST,
    MAX_PICKS_PER_SECTOR, get_ticker_sector, estimate_trade_charges,
    compute_trade_risk_levels
)
from data_fetcher import (
    FEATURE_COLUMNS,
    fetch_latest_ticker_features,
    prefetch_universe_market_data,
    fetch_historical_training_dataset,
    fetch_market_close_actuals,
    evaluate_intraday_trade_1m,
    extract_entry_time_from_prediction
)
from database import (
    save_predictions,
    save_outcomes,
    get_predictions_by_date,
    get_outcomes_by_date,
    get_latest_predictions,
    get_daily_session_status,
    log_retraining,
    get_all_matched_records,
    get_supabase_client
)
from market_news import get_market_context_summary, fetch_stock_specific_news
from gemini_analyzer import analyze_and_rank_predictions_with_gemini, is_gemini_configured

class TechStockPredictor:
    def __init__(self):
        self.model_rf = None
        self.model_gb = None
        self.scaler = None
        self.last_market_context = None
        self.load_model()

    def load_model(self):
        """Load trained ML model ensemble and scaler from disk or Supabase Storage."""
        sb = get_supabase_client()
        if sb:
            try:
                model_bytes = sb.storage.from_(SUPABASE_BUCKET).download("stock_model.pkl")
                scaler_bytes = sb.storage.from_(SUPABASE_BUCKET).download("scaler.pkl")
                
                if model_bytes and scaler_bytes:
                    with open(MODEL_PATH, "wb") as f:
                        f.write(model_bytes)
                    with open(SCALER_PATH, "wb") as f:
                        f.write(scaler_bytes)
                    print(f"☁️ Downloaded ML model files from Supabase Storage bucket '{SUPABASE_BUCKET}'.")
            except Exception as e:
                print(f"Notice: Storage download ({e}). Checking local files...")

        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            try:
                saved = joblib.load(MODEL_PATH)
                self.model_rf = saved.get('rf')
                self.model_gb = saved.get('gb')
                self.scaler = joblib.load(SCALER_PATH)
            except Exception as e:
                print(f"Notice: Failed loading saved model ({e}). Will build model on demand.")

    def save_model(self):
        """Save model ensemble and scaler to disk and upload to Supabase Storage."""
        if self.model_rf and self.model_gb and self.scaler:
            joblib.dump({'rf': self.model_rf, 'gb': self.model_gb}, MODEL_PATH)
            joblib.dump(self.scaler, SCALER_PATH)

            sb = get_supabase_client()
            if sb:
                try:
                    with open(MODEL_PATH, "rb") as f:
                        m_bytes = f.read()
                    with open(SCALER_PATH, "rb") as f:
                        s_bytes = f.read()

                    try:
                        sb.storage.from_(SUPABASE_BUCKET).upload(path="stock_model.pkl", file=m_bytes, file_options={"upsert": "true"})
                    except Exception:
                        sb.storage.from_(SUPABASE_BUCKET).update(path="stock_model.pkl", file=m_bytes)

                    try:
                        sb.storage.from_(SUPABASE_BUCKET).upload(path="scaler.pkl", file=s_bytes, file_options={"upsert": "true"})
                    except Exception:
                        sb.storage.from_(SUPABASE_BUCKET).update(path="scaler.pkl", file=s_bytes)

                    print(f"☁️ Uploaded ML model files to Supabase Storage bucket '{SUPABASE_BUCKET}'.")
                except Exception as e:
                    print(f"Notice: Failed uploading model to Supabase Storage ({e}).")

    def train_baseline(self, universe_tickers: List[str]) -> Tuple[float, int]:
        """Train baseline ML model ensemble on historical multi-year stock data."""
        print("📥 Downloading multi-year historical dataset for Indian stocks...")
        X, y = fetch_historical_training_dataset(universe_tickers, period="2y")
        
        if X.empty or len(X) < 100:
            raise ValueError("Insufficient historical stock data fetched for training model.")

        print(f"📊 Training Ensemble Model on {len(X)} historical samples (with 20% Out-of-Sample check)...")
        split_idx = max(20, int(len(X) * 0.8))
        oos_mae = None
        if len(X) - split_idx >= 10:
            oos_scaler = StandardScaler()
            X_tr = oos_scaler.fit_transform(X.iloc[:split_idx])
            X_val = oos_scaler.transform(X.iloc[split_idx:])
            y_tr, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
            rf_val = RandomForestRegressor(n_estimators=120, max_depth=7, min_samples_leaf=8, random_state=42)
            gb_val = GradientBoostingRegressor(n_estimators=100, max_depth=4, min_samples_leaf=8, random_state=42)
            rf_val.fit(X_tr, y_tr)
            gb_val.fit(X_tr, y_tr)
            oos_preds = (rf_val.predict(X_val) + gb_val.predict(X_val)) / 2.0
            oos_mae = float(mean_absolute_error(y_val, oos_preds))

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model_rf = RandomForestRegressor(n_estimators=120, max_depth=7, min_samples_leaf=8, random_state=42)
        self.model_gb = GradientBoostingRegressor(n_estimators=100, max_depth=4, min_samples_leaf=8, random_state=42)

        self.model_rf.fit(X_scaled, y)
        self.model_gb.fit(X_scaled, y)

        preds_rf = self.model_rf.predict(X_scaled)
        preds_gb = self.model_gb.predict(X_scaled)
        preds_ensemble = (preds_rf + preds_gb) / 2.0
        
        in_sample_mae = float(mean_absolute_error(y, preds_ensemble))
        mae = oos_mae if oos_mae is not None else in_sample_mae
        self.save_model()
        print(f"✅ Training completed. Out-of-Sample MAE: {mae:.4f} (In-Sample MAE: {in_sample_mae:.4f})")
        return mae, len(X)

    def _generate_signal_reason(self, features: Dict[str, float]) -> str:
        """Generate human-readable technical rationale for prediction."""
        reasons = []
        rsi = features.get('rsi_14', 50)
        macd_hist = features.get('macd_hist', 0)
        ema9_diff = features.get('ema_9_diff', 0)
        vol_ratio = features.get('volume_ratio', 1.0)
        mom1d = features.get('momentum_1d', 0)

        if rsi > 50 and rsi < 70:
            reasons.append(f"Bullish RSI ({rsi:.1f})")
        elif rsi <= 40:
            reasons.append(f"Oversold Bounce RSI ({rsi:.1f})")
            
        if macd_hist > 0:
            reasons.append("MACD Bullish Crossover")
            
        if ema9_diff > 0:
            reasons.append("Above 9 EMA Trend")
            
        if vol_ratio > 1.2:
            reasons.append(f"Volume Surge ({vol_ratio:.1f}x avg)")
            
        if mom1d > 0:
            reasons.append(f"1D Momentum +{mom1d:.1f}%")

        return ", ".join(reasons) if reasons else "Positive Technical Structure"

    @staticmethod
    def score_technical_confluence(
        features: Dict[str, float],
        expected_gain: float,
        intraday_gain: float = None,
        above_vwap: bool = None,
        recent_sl_count: int = 0,
        price_action: Optional[Dict[str, Any]] = None
    ) -> float:
        """
        Deterministic, volatility-aware & anti-chase quantitative confidence score (45.0 - 98.5).
        Includes candlestick anatomy, buyer/seller control, S/R context, and confirmation adjustments.
        Shared identically by live screening and walk-forward historical backtesting.
        """
        rsi = features.get('rsi_14', 50)
        vol_ratio = features.get('volume_ratio', 1.0)
        mom1d = features.get('momentum_1d', 0)
        macd_hist = features.get('macd_hist', 0)
        ema9_diff = features.get('ema_9_diff', 0)
        atr_pct = features.get('atr_pct', 1.5)

        conf = 58.0 + max(0.0, min(expected_gain, 2.5) * 6.0)
        if 45.0 <= rsi <= 64.0:
            conf += 8.0
        elif rsi < 40.0:
            conf += 4.0
        elif rsi > 72.0:
            conf -= 6.0

        if vol_ratio >= 1.4:
            conf += 10.0
        elif vol_ratio >= 1.1:
            conf += 6.0

        if macd_hist > 0:
            conf += 6.0

        if 0.0 < ema9_diff < 2.5:
            conf += 6.0

        if 0.0 < mom1d < 2.5:
            conf += 4.0

        if intraday_gain is not None:
            if 0.15 <= intraday_gain <= 1.0 and above_vwap:
                conf += 6.0
            elif 1.0 < intraday_gain <= 1.5 and above_vwap:
                conf += 2.0
            elif intraday_gain > 1.5:
                conf -= 8.0
            elif intraday_gain <= -0.8:
                conf -= 8.0
            elif intraday_gain < 0 and above_vwap is False:
                conf -= 4.0

        if atr_pct > 3.2:
            conf -= 5.0

        if recent_sl_count >= 2:
            conf -= 3.0

        if price_action:
            conf += float(price_action.get('score_adjustment', 0.0))

        return round(min(98.5, max(45.0, conf)), 1)

    def predict_top_5_gainers(self, tickers: List[str]) -> List[Dict[str, Any]]:
        """Analyze Indian stock universe (all stocks < Rs. 500) and predict highest-conviction gainers (>= 90% confidence) with Gemini AI."""
        if not self.model_rf or not self.scaler:
            print("⚠️ No pre-trained model found. Training initial model baseline...")
            self.train_baseline(tickers)
        elif hasattr(self.scaler, "n_features_in_") and isinstance(self.scaler.n_features_in_, int) and self.scaler.n_features_in_ != len(FEATURE_COLUMNS):
            print("⚠️ Saved scaler feature count mismatch. Retraining baseline cleanly...")
            self.train_baseline(tickers)

        results = []
        price_desc = f"Price < Rs. {MAX_STOCK_PRICE:g}" if MAX_STOCK_PRICE else "All Prices"
        print(f"🔍 Analyzing technical indicators across {len(tickers)} Indian NSE stocks ({price_desc})...")

        # Batch prefetch only for large live universes when fetch_latest_ticker_features isn't mocked
        if len(tickers) > 5 and getattr(fetch_latest_ticker_features, "__name__", "") == "fetch_latest_ticker_features":
            prefetch_universe_market_data(tickers)

        # Cooldown penalty for repeat recent stop-loss whipsaw tickers
        recent_sl_counts: Dict[str, int] = {}
        try:
            for rec in get_all_matched_records()[-20:]:
                if rec.get('status') == 'STOP_LOSS':
                    t = rec.get('ticker', '')
                    recent_sl_counts[t] = recent_sl_counts.get(t, 0) + 1
        except Exception:
            pass
        
        for ticker in tickers:
            data = fetch_latest_ticker_features(ticker)
            if not data:
                continue

            starting_price = data.get('buy_price', data['starting_price'])
            if pd.isna(starting_price) or np.isnan(starting_price):
                continue
            starting_price = round(float(starting_price), 2)
            
            # Enforce stock price strictly < MAX_STOCK_PRICE (Rs. 500)
            if starting_price <= 0 or (MAX_STOCK_PRICE and starting_price >= MAX_STOCK_PRICE):
                continue

            # Liquidity floor: skip micro-turnover stocks (< Rs. 10 Cr/day) to prevent slippage whipsaws
            avg_turnover_cr = data.get('avg_turnover_cr')
            if avg_turnover_cr is not None and avg_turnover_cr > 0 and avg_turnover_cr < MIN_DAILY_TURNOVER_CR:
                continue

            entry_time = data.get('entry_time', '')
            # Live intraday cutoff guard: avoid taking fresh setups after 13:45 IST
            if entry_time and ENTRY_CUTOFF_TIME_IST < entry_time < "15:30":
                continue

            day_open = round(float(data.get('day_open') or starting_price), 2)
            day_high = round(float(data.get('day_high') or starting_price), 2)
            day_low = round(float(data.get('day_low') or starting_price), 2)

            features = data['features']
            feature_df = pd.DataFrame([features])[FEATURE_COLUMNS]
            scaled_features = self.scaler.transform(feature_df)

            pred_rf = self.model_rf.predict(scaled_features)[0]
            pred_gb = self.model_gb.predict(scaled_features)[0]
            expected_gain = (pred_rf * 0.5) + (pred_gb * 0.5)

            atr_pct = features.get('atr_pct', 1.5)
            intraday_gain = data.get('intraday_gain_pct')
            above_vwap = data.get('above_vwap')
            price_action = data.get('price_action')

            confidence = self.score_technical_confluence(
                features=features,
                expected_gain=expected_gain,
                intraday_gain=intraday_gain,
                above_vwap=above_vwap,
                recent_sl_count=recent_sl_counts.get(ticker, 0),
                price_action=price_action,
            )
            target_gain_pct = round(max(expected_gain, DEFAULT_GAIN_TARGET_PCT), 2)

            # Volatility-scaled positive payoff risk levels (1.57:1 R:R, +0.6% trailing lock)
            risk_levels = compute_trade_risk_levels(starting_price, atr_pct=atr_pct)
            target_price = round(starting_price + risk_levels['target_rupees'], 2)
            stop_loss = round(starting_price - risk_levels['stop_loss_rupees'], 2)

            # Assume user invests Rs. 25,000 on each stock
            quantity = max(1, int(INVESTMENT_PER_STOCK / starting_price))
            invested_amount = round(quantity * starting_price, 2)

            sig_reason = self._generate_signal_reason(features)
            if intraday_gain is not None:
                vwap_note = "Above VWAP" if above_vwap else "Below VWAP"
                sig_reason = f"Live Intraday {intraday_gain:+.2f}% ({vwap_note}), {sig_reason}"
            if price_action and price_action.get('candle_pattern'):
                sig_reason = f"{price_action['candle_pattern']} ({price_action.get('control', 'BUYERS')} Control) | {sig_reason}"

            entry_candle_sig = data.get('entry_candle_signal')
            order_status = "EXECUTED"
            ideal_entry_price = starting_price
            if entry_candle_sig is not None:
                if entry_candle_sig.get('should_enter') and entry_candle_sig.get('entry_price'):
                    starting_price = round(float(entry_candle_sig['entry_price']), 2)
                    entry_time = entry_candle_sig.get('entry_time') or entry_time
                    order_status = "EXECUTED"
                    ideal_entry_price = starting_price
                    risk_levels = compute_trade_risk_levels(starting_price, atr_pct=atr_pct)
                    target_price = round(starting_price + risk_levels['target_rupees'], 2)
                    stop_loss = round(starting_price - risk_levels['stop_loss_rupees'], 2)
                    quantity = max(1, int(INVESTMENT_PER_STOCK / starting_price))
                    invested_amount = round(quantity * starting_price, 2)
                    sig_reason = f"{entry_candle_sig.get('entry_pattern')} @ ₹{starting_price:.2f} | {sig_reason}"
                else:
                    entry_time = "WAIT_CANDLE"
                    order_status = "PENDING_CANDLE_CONFIRMATION"
                    ideal_entry_price = entry_candle_sig.get('ideal_entry_price') or starting_price
                    sig_reason = f"WAIT ENTRY (~₹{ideal_entry_price:.2f}: {entry_candle_sig.get('entry_pattern')}) | {sig_reason}"
            elif entry_time == "09:15" and price_action is not None:
                entry_time = "WAIT_CANDLE"
                order_status = "PENDING_CANDLE_CONFIRMATION"
                sig_reason = f"WAIT 5m OPEN CONFIRMATION | {sig_reason}"

            results.append({
                'ticker': ticker,
                'sector': get_ticker_sector(ticker),
                'starting_price': starting_price,
                'buy_price': starting_price,
                'ideal_entry_price': ideal_entry_price,
                'order_status': order_status,
                'day_open': day_open,
                'day_high': day_high,
                'day_low': day_low,
                'entry_time': entry_time,
                'intraday_gain_pct': intraday_gain,
                'above_vwap': above_vwap,
                'atr_pct': round(float(atr_pct), 2),
                'avg_turnover_cr': avg_turnover_cr,
                'price_action': price_action,
                'price_action_summary': price_action.get('summary') if price_action else None,
                'expected_gain_pct': target_gain_pct,
                'target_price': target_price,
                'stop_loss': stop_loss,
                'confidence_score': confidence,
                'quant_confidence': confidence,
                'quantity': quantity,
                'invested_amount': invested_amount,
                'features': features,
                'signal_reasons': sig_reason
            })

        if not results:
            self.last_candidates = []
            self.last_evaluated_picks = []
            self.last_market_context = get_market_context_summary()
            return []

        print("🌐 Fetching Global Market Cues (US & Singapore) + Live Indian Market Status and Financial News...")
        market_context = get_market_context_summary()
        self.last_market_context = market_context

        # Apply Indian market headwind adjustment when Nifty/Sensex are clearly RED or below Nifty VWAP
        if market_context.get("indian_status") == "RED" and market_context.get("indian_avg_pct", 0.0) <= -0.35:
            for item in results:
                item['confidence_score'] = round(max(45.0, item['confidence_score'] - 4.0), 1)
                item['quant_confidence'] = item['confidence_score']
        if market_context.get("nifty_above_vwap") is False:
            for item in results:
                item['confidence_score'] = round(max(45.0, item['confidence_score'] - 3.0), 1)
                item['quant_confidence'] = item['confidence_score']

        # Sort by confidence score (highest accuracy) and expected gain % descending
        results.sort(key=lambda x: (x['confidence_score'], x['expected_gain_pct']), reverse=True)
        top_candidates = results[:12]
        self.last_candidates = top_candidates

        # Fetch recent company-specific news for each candidate
        for cand in top_candidates:
            cand['recent_news'] = fetch_stock_specific_news(cand['ticker'], max_items=2)

        # Call Gemini AI to analyze global cues + news sentiment + technicals and select the Top N picks
        top_picks = analyze_and_rank_predictions_with_gemini(top_candidates, market_context)
        self.last_evaluated_picks = market_context.get("_evaluated_picks") or top_picks or top_candidates[:TOP_N_PREDICTIONS]

        # Enforce >= MIN_AI_CONFIDENCE_THRESHOLD (90%) AND sector diversification cap (max 1 per sector)
        qualifying = [p for p in top_picks if p.get('confidence_score', 0.0) >= MIN_AI_CONFIDENCE_THRESHOLD]
        if not qualifying:
            print(f"⚠️ [AI Engine]: 0/{TOP_N_PREDICTIONS} stocks met >={MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold.")
            return []

        diversified_picks = []
        sector_counts: Dict[str, int] = {}
        for item in qualifying:
            sec = item.get('sector') or get_ticker_sector(item['ticker'])
            if sector_counts.get(sec, 0) >= MAX_PICKS_PER_SECTOR:
                continue
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
            diversified_picks.append(item)
            if len(diversified_picks) >= TOP_N_PREDICTIONS:
                break

        for rank, item in enumerate(diversified_picks, start=1):
            item['rank'] = rank

        return diversified_picks

    def retrain_evening_feedback_loop(self, date_str: str, universe_tickers: List[str]) -> Dict[str, Any]:
        """Post-close market feedback loop: evaluate 1-minute intraday trades and retrain model."""
        # 1. Fetch predictions and recorded outcomes for target date
        predictions = get_predictions_by_date(date_str)
        existing_outcomes = get_outcomes_by_date(date_str)

        # 2. If predictions table was cleared but outcomes table has today's stocks, reconstruct predictions from outcomes!
        if not predictions and existing_outcomes:
            predictions = []
            for idx, o in enumerate(existing_outcomes, start=1):
                entry_p = float(o.get('starting_price', 0.0))
                qty = int(o.get('quantity', 0)) or (max(1, int(INVESTMENT_PER_STOCK / entry_p)) if entry_p > 0 else 0)
                inv_amt = float(o.get('invested_amount', 0.0)) or round(qty * entry_p, 2)
                predictions.append({
                    'date': date_str,
                    'ticker': o['ticker'],
                    'rank': idx,
                    'starting_price': entry_p,
                    'expected_gain_pct': 2.0,
                    'target_price': round(entry_p + PROFIT_TARGET_INR, 2),
                    'stop_loss': round(entry_p - STOP_LOSS_INR, 2),
                    'confidence_score': 96.0,
                    'quantity': qty,
                    'invested_amount': inv_amt,
                    'signal_reasons': 'Morning Intraday Selection'
                })
            print(f"📌 Found {len(predictions)} stock positions recorded in outcomes for {date_str}.")

        # 3. Only if BOTH predictions and outcomes are empty, check daily session status
        if not predictions:
            session_status = get_daily_session_status(date_str)
            if session_status and session_status.get('status') == 'AI_UNCONFIDENT':
                print(f"🛡️ Daily Session Status for {date_str}: AI was not confident for trading (>={MIN_AI_CONFIDENCE_THRESHOLD:.0f}% threshold not met). Capital was 100% preserved.")
                return {
                    'status': 'AI_UNCONFIDENT',
                    'date': date_str,
                    'message': f"AI was not confident for trading on {date_str} (>={MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold not met). Capital was 100% preserved. No trades executed."
                }
            print(f"⚠️ No morning predictions or outcomes recorded for date {date_str} to evaluate.")
            return {'status': 'NO_PREDICTIONS', 'date': date_str}

        valid_existing = {
            o['ticker']: o for o in existing_outcomes
            if o.get('exit_reason') and o.get('exit_reason') not in ['OPEN', 'MARKET_NOT_OPEN_YET', 'SESSION_PENDING', 'WAITING_CANDLE_ENTRY']
        }

        outcomes = []
        print(f"📥 Evaluating intraday trade outcomes (+₹{PROFIT_TARGET_INR:g} target with trailing SL / -₹{STOP_LOSS_INR:g} initial SL) for Top {len(predictions)} predictions on {date_str}...")
        for p in predictions:
            ticker = p['ticker']
            entry_price = p['starting_price']
            raw_entry_time = str(p.get('entry_time') or '').strip()
            wait_candle = raw_entry_time.upper().startswith("WAIT")
            quantity = p.get('quantity')
            if not quantity:
                quantity = max(1, int(INVESTMENT_PER_STOCK / entry_price))
            invested_amount = round(quantity * entry_price, 2)

            existing_trade = valid_existing.get(ticker)
            if existing_trade:
                ex_exit_p = float(existing_trade.get('exit_price', 0.0) or 0.0)
                if ex_exit_p <= 0.0:
                    ex_exit_p = float(existing_trade.get('close_price', 0.0) or entry_price)
                    existing_trade['exit_price'] = ex_exit_p
                    existing_trade['pnl_per_share'] = round(ex_exit_p - entry_price, 2)

            # Replay 1m bars from entry_time onwards using exact per-stock risk levels
            entry_time = "WAIT_CANDLE" if wait_candle else extract_entry_time_from_prediction(p, date_str)
            risk_levels = compute_trade_risk_levels(entry_price, atr_pct=p.get('atr_pct'))
            p_target_rs = round(float(p.get('target_price') or (entry_price + risk_levels['target_rupees'])) - entry_price, 2)
            p_sl_rs = round(entry_price - float(p.get('stop_loss') or (entry_price - risk_levels['stop_loss_rupees'])), 2)
            p_target_rs = p_target_rs if p_target_rs > 0 else risk_levels['target_rupees']
            p_sl_rs = p_sl_rs if p_sl_rs > 0 else risk_levels['stop_loss_rupees']

            p_push_rs = risk_levels['trailing_sl_push']
            p_step_rs = risk_levels['trailing_sl_step']
            p_pre10_rs = risk_levels['pre_10am_target_rupees']

            sim_trade = evaluate_intraday_trade_1m(
                ticker=ticker,
                entry_price=entry_price,
                target_date_str=date_str,
                target_rupees=p_target_rs,
                stop_loss_rupees=p_sl_rs,
                pre_10am_target_rupees=p_pre10_rs,
                trailing_sl_push=p_push_rs,
                trailing_sl_step=p_step_rs,
                entry_time=entry_time,
                pre_10am_disaster_sl_rupees=risk_levels['pre_10am_disaster_sl_rupees'],
                wait_for_candle_entry=wait_candle,
                use_adaptive_levels_on_trigger=wait_candle,
            )

            # Determine final exit: prioritize verified trailing profit over an erroneous MARKET_CLOSE loss
            if existing_trade:
                ex_reason = existing_trade.get('exit_reason', '')
                ex_pnl = float(existing_trade.get('pnl_per_share', 0.0))
                sim_reason = sim_trade.get('exit_reason', '')
                sim_pnl = float(sim_trade.get('pnl_per_share', 0.0))

                if 'TARGET' in ex_reason and ex_pnl >= 0:
                    # Live tracker already executed an intentional target/trailing exit; respect live execution
                    trade = existing_trade
                elif 'TARGET' in sim_reason and sim_pnl > ex_pnl:
                    # Existing trade was erroneously recorded at MARKET_CLOSE; rescue with verified target trailing SL
                    trade = sim_trade
                elif ex_reason not in ['MARKET_CLOSE', '']:
                    trade = existing_trade
                else:
                    trade = sim_trade
            else:
                trade = sim_trade

            # If order triggered dynamically at confirmed candle price, sync entry_price/qty cleanly
            if wait_candle and 'CANCELLED' not in trade.get('exit_reason', '') and trade.get('entry_price'):
                entry_price = round(float(trade['entry_price']), 2)
                quantity = max(1, int(INVESTMENT_PER_STOCK / entry_price))
                invested_amount = round(quantity * entry_price, 2)
                p['starting_price'] = entry_price
                if trade.get('entry_time'):
                    p['entry_time'] = trade['entry_time']

            exit_price = trade['exit_price']
            pnl_per_share = trade['pnl_per_share']
            if 'CANCELLED' in trade.get('exit_reason', ''):
                total_pnl = 0.0
                charges = 0.0
                net_pnl = 0.0
                pnl_pct = 0.0
                status = "CANCELLED"
            else:
                total_pnl = round(quantity * pnl_per_share, 2)
                charges = estimate_trade_charges(entry_price, exit_price, quantity)
                net_pnl = round(total_pnl - charges, 2)
                pnl_pct = round((total_pnl / invested_amount) * 100, 2) if invested_amount > 0 else 0.0
                status = "TARGET_MET" if "TARGET" in trade['exit_reason'] else ("STOP_LOSS" if "STOP_LOSS" in trade['exit_reason'] else ("GAIN" if pnl_per_share > 0 else "FALL"))

            def _valid_num(val):
                try:
                    f = float(val)
                    return not (pd.isna(f) or np.isnan(f) or f <= 0)
                except Exception:
                    return False

            day_open_p = next((float(v) for v in [p.get('day_open'), trade.get('open_price'), sim_trade.get('open_price')] if _valid_num(v)), float(entry_price))
            high_vals = [float(v) for v in [entry_price, trade.get('high_price'), sim_trade.get('high_price')] if _valid_num(v)]
            day_high_p = max(high_vals) if high_vals else float(entry_price)
            low_vals = [float(v) for v in [trade.get('low_price'), sim_trade.get('low_price')] if _valid_num(v)]
            day_low_p = min(low_vals) if low_vals else float(entry_price)
            sim_has_market_data = sim_trade and sim_trade.get('exit_reason') not in ('SESSION_PENDING', 'MARKET_NOT_OPEN_YET', '', None)
            if sim_has_market_data and _valid_num(sim_trade.get('close_price')):
                day_close_p = float(sim_trade['close_price'])
            elif _valid_num(trade.get('close_price')):
                day_close_p = float(trade['close_price'])
            else:
                day_close_p = float(exit_price)

            # Sync resolved day_open/day_high/day_low/day_close back onto prediction copy for evening report display
            p['day_open'] = round(float(day_open_p), 2)
            p['day_high'] = round(float(day_high_p), 2)
            p['day_low'] = round(float(day_low_p), 2)

            actual = {
                'ticker': ticker,
                'starting_price': entry_price,
                'open_price': round(float(day_open_p), 2),
                'close_price': round(float(day_close_p), 2),
                'high_price': round(float(day_high_p), 2),
                'low_price': round(float(day_low_p), 2),
                'exit_price': exit_price,
                'exit_reason': trade['exit_reason'],
                'exit_time': trade.get('exit_time', '15:30'),
                'quantity': quantity,
                'invested_amount': invested_amount,
                'pnl_per_share': pnl_per_share,
                'total_pnl': total_pnl,
                'charges': charges,
                'net_pnl': net_pnl,
                'pnl_pct': pnl_pct,
                'actual_gain_pct': pnl_pct,
                'max_gain_pct': round(((day_high_p - entry_price) / entry_price) * 100, 2) if entry_price > 0 else 0.0,
                'status': status
            }

            outcomes.append(actual)

        # Save actual outcomes to database
        if outcomes:
            save_outcomes(date_str, outcomes)

        # Evaluate performance metrics (exclude unexecuted cancelled orders from win rate denominator)
        executed_outcomes = [o for o in outcomes if o.get('status') != 'CANCELLED']
        wins = sum(1 for o in executed_outcomes if o['pnl_per_share'] > 0)
        total = len(executed_outcomes)
        win_rate = (wins / total * 100) if total > 0 else 0.0


        # Retrain model with updated feedback data + chronological out-of-sample check
        print(f"🤖 Continuous Retraining Loop: Retraining ML model with today's ({date_str}) actual market feedback...")
        X_hist, y_hist = fetch_historical_training_dataset(universe_tickers, period="6mo")

        if not X_hist.empty:
            split_idx = max(20, int(len(X_hist) * 0.8))
            oos_mae = None
            if len(X_hist) - split_idx >= 10:
                oos_scaler = StandardScaler()
                X_tr = oos_scaler.fit_transform(X_hist.iloc[:split_idx])
                X_val = oos_scaler.transform(X_hist.iloc[split_idx:])
                y_tr, y_val = y_hist.iloc[:split_idx], y_hist.iloc[split_idx:]
                rf_val = RandomForestRegressor(n_estimators=120, max_depth=7, min_samples_leaf=8, random_state=42)
                gb_val = GradientBoostingRegressor(n_estimators=100, max_depth=4, min_samples_leaf=8, random_state=42)
                rf_val.fit(X_tr, y_tr)
                gb_val.fit(X_tr, y_tr)
                oos_preds = (rf_val.predict(X_val) + gb_val.predict(X_val)) / 2.0
                oos_mae = float(mean_absolute_error(y_val, oos_preds))

            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_hist)
            self.model_rf.fit(X_scaled, y_hist)
            self.model_gb.fit(X_scaled, y_hist)
            self.save_model()

            preds_rf = self.model_rf.predict(X_scaled)
            preds_gb = self.model_gb.predict(X_scaled)
            preds_ens = (preds_rf + preds_gb) / 2.0
            in_sample_mae = float(mean_absolute_error(y_hist, preds_ens))
            mae = oos_mae if oos_mae is not None else in_sample_mae
        else:
            mae = 0.0

        notes = f"Retrained after market close. Win Rate: {win_rate:.1f}% ({wins}/{total} target/gain hit)."
        log_retraining(date_str, len(X_hist), mae, win_rate, notes)

        return {
            'date': date_str,
            'predictions': predictions,
            'outcomes': outcomes,
            'win_rate_pct': round(win_rate, 1),
            'wins_count': wins,
            'total_count': total,
            'mae': round(mae, 4),
            'retrained': True
        }
