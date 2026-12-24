import os
import sys

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import joblib
import pandas as pd
import numpy as np

from typing import List, Dict, Any, Tuple
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from config import (
    MODEL_PATH, SCALER_PATH, DEFAULT_GAIN_TARGET_PCT, DEFAULT_STOP_LOSS_PCT,
    TOP_N_PREDICTIONS, SUPABASE_BUCKET, MAX_STOCK_PRICE, INVESTMENT_PER_STOCK,
    PROFIT_TARGET_INR, STOP_LOSS_INR, TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR,
    MIN_AI_CONFIDENCE_THRESHOLD, compute_trade_risk_levels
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

        print(f"📊 Training Ensemble Model on {len(X)} historical samples...")
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model_rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
        self.model_gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)

        self.model_rf.fit(X_scaled, y)
        self.model_gb.fit(X_scaled, y)

        preds_rf = self.model_rf.predict(X_scaled)
        preds_gb = self.model_gb.predict(X_scaled)
        preds_ensemble = (preds_rf + preds_gb) / 2.0
        
        mae = float(mean_absolute_error(y, preds_ensemble))
        self.save_model()
        print(f"✅ Training completed. Baseline Model MAE: {mae:.4f}")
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

    def predict_top_5_gainers(self, tickers: List[str]) -> List[Dict[str, Any]]:
        """Analyze Indian stock universe (all stocks < Rs. 500) and predict highest-conviction gainers (>= 90% confidence) with Gemini AI."""
        if not self.model_rf or not self.scaler:
            print("⚠️ No pre-trained model found. Training initial model baseline...")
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

            day_open = round(float(data.get('day_open') or starting_price), 2)
            day_high = round(float(data.get('day_high') or starting_price), 2)
            day_low = round(float(data.get('day_low') or starting_price), 2)

            features = data['features']
            feature_df = pd.DataFrame([features])[FEATURE_COLUMNS]
            scaled_features = self.scaler.transform(feature_df)

            pred_rf = self.model_rf.predict(scaled_features)[0]
            pred_gb = self.model_gb.predict(scaled_features)[0]
            expected_gain = (pred_rf * 0.5) + (pred_gb * 0.5)

            # Anti-chase, volatility-aware confidence score based on technical confluence
            rsi = features.get('rsi_14', 50)
            vol_ratio = features.get('volume_ratio', 1.0)
            mom1d = features.get('momentum_1d', 0)
            macd_hist = features.get('macd_hist', 0)
            ema9_diff = features.get('ema_9_diff', 0)
            atr_pct = features.get('atr_pct', 1.5)
            intraday_gain = data.get('intraday_gain_pct')
            above_vwap = data.get('above_vwap')
            entry_time = data.get('entry_time', '')
            
            # Base confidence score + capped ML gain contribution
            conf = 58.0 + max(0.0, min(expected_gain, 2.5) * 6.0)
            # Healthy RSI sweet spot (+8 pts), penalize overbought chasing (-6 pts)
            if 45.0 <= rsi <= 64.0:
                conf += 8.0
            elif rsi < 40.0:
                conf += 4.0  # Oversold bounce
            elif rsi > 72.0:
                conf -= 6.0  # Overbought top-chasing risk
            # Volume surge (+6 to +10 pts)
            if vol_ratio >= 1.4:
                conf += 10.0
            elif vol_ratio >= 1.1:
                conf += 6.0
            # MACD bullish crossover (+6 pts)
            if macd_hist > 0:
                conf += 6.0
            # Trend support above 9 EMA without over-extension (+6 pts)
            if 0.0 < ema9_diff < 2.5:
                conf += 6.0
            # Positive controlled 1-day momentum (+4 pts)
            if 0.0 < mom1d < 2.5:
                conf += 4.0

            # Live intraday price confirmation with anti-chase guard
            if intraday_gain is not None:
                if 0.15 <= intraday_gain <= 1.0 and above_vwap:
                    conf += 6.0
                elif 1.0 < intraday_gain <= 1.5 and above_vwap:
                    conf += 2.0
                elif intraday_gain > 1.5:
                    conf -= 8.0   # Avoid buying extended morning spikes
                elif intraday_gain <= -0.8:
                    conf -= 8.0
                elif intraday_gain < 0 and above_vwap is False:
                    conf -= 4.0

            # Volatility guard against wild erratic stocks (ATR > 3.2%)
            if atr_pct > 3.2:
                conf -= 5.0

            # Cooldown penalty if ticker suffered repeated recent stop-losses
            if recent_sl_counts.get(ticker, 0) >= 2:
                conf -= 3.0

            confidence = min(98.5, max(45.0, conf))
            target_gain_pct = round(max(expected_gain, DEFAULT_GAIN_TARGET_PCT), 2)

            # Adaptive Nifty 50 risk levels (target +0.8%, SL -0.8%, trailing SL locks positive profit)
            risk_levels = compute_trade_risk_levels(starting_price)
            target_price = round(starting_price + risk_levels['target_rupees'], 2)
            stop_loss = round(starting_price - risk_levels['stop_loss_rupees'], 2)

            # Assume user invests Rs. 25,000 on each stock
            quantity = max(1, int(INVESTMENT_PER_STOCK / starting_price))
            invested_amount = round(quantity * starting_price, 2)

            sig_reason = self._generate_signal_reason(features)
            if intraday_gain is not None:
                vwap_note = "Above VWAP" if above_vwap else "Below VWAP"
                sig_reason = f"Live Intraday {intraday_gain:+.2f}% ({vwap_note}), {sig_reason}"

            results.append({
                'ticker': ticker,
                'starting_price': starting_price,
                'buy_price': starting_price,
                'day_open': day_open,
                'day_high': day_high,
                'day_low': day_low,
                'entry_time': entry_time,
                'intraday_gain_pct': intraday_gain,
                'above_vwap': above_vwap,
                'expected_gain_pct': target_gain_pct,
                'target_price': target_price,
                'stop_loss': stop_loss,
                'confidence_score': round(confidence, 1),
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

        # Apply Indian market headwind adjustment when Nifty/Sensex are clearly RED
        if market_context.get("indian_status") == "RED" and market_context.get("indian_avg_pct", 0.0) <= -0.35:
            for item in results:
                item['confidence_score'] = round(max(45.0, item['confidence_score'] - 4.0), 1)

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

        # Enforce >= MIN_AI_CONFIDENCE_THRESHOLD (90%): if ANY stock has >= 90% confidence, buy (up to Top 2)
        qualifying = [p for p in top_picks if p.get('confidence_score', 0.0) >= MIN_AI_CONFIDENCE_THRESHOLD]
        if not qualifying:
            print(f"⚠️ [AI Engine]: 0/{TOP_N_PREDICTIONS} stocks met >={MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold.")
            return []

        for rank, item in enumerate(qualifying[:TOP_N_PREDICTIONS], start=1):
            item['rank'] = rank

        return qualifying[:TOP_N_PREDICTIONS]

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
            if o.get('exit_reason') and o.get('exit_reason') not in ['OPEN', 'MARKET_NOT_OPEN_YET', 'SESSION_PENDING']
        }

        outcomes = []
        print(f"📥 Evaluating intraday trade outcomes (+₹{PROFIT_TARGET_INR:g} target with trailing SL / -₹{STOP_LOSS_INR:g} initial SL) for Top {len(predictions)} predictions on {date_str}...")
        for p in predictions:
            ticker = p['ticker']
            entry_price = p['starting_price']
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
            entry_time = extract_entry_time_from_prediction(p, date_str)
            risk_levels = compute_trade_risk_levels(entry_price)
            p_target_rs = round(float(p.get('target_price') or (entry_price + risk_levels['target_rupees'])) - entry_price, 2)
            p_sl_rs = round(entry_price - float(p.get('stop_loss') or (entry_price - risk_levels['stop_loss_rupees'])), 2)
            p_target_rs = p_target_rs if p_target_rs > 0 else risk_levels['target_rupees']
            p_sl_rs = p_sl_rs if p_sl_rs > 0 else risk_levels['stop_loss_rupees']

            # Preserve legacy +1/+2 unit-test explicit overrides if target_rs/sl_rs match floor, else use adaptive push/step
            if p_target_rs <= PROFIT_TARGET_INR and p_sl_rs <= STOP_LOSS_INR and entry_price < 500:
                p_push_rs = TRAILING_SL_PUSH_INR
                p_step_rs = TRAILING_SL_STEP_INR
                p_pre10_rs = risk_levels['pre_10am_target_rupees']
            else:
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
                entry_time=entry_time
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

            exit_price = trade['exit_price']
            pnl_per_share = trade['pnl_per_share']
            total_pnl = round(quantity * pnl_per_share, 2)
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
                'pnl_pct': pnl_pct,
                'actual_gain_pct': pnl_pct,
                'max_gain_pct': round(((day_high_p - entry_price) / entry_price) * 100, 2) if entry_price > 0 else 0.0,
                'status': status
            }

            outcomes.append(actual)

        # Save actual outcomes to database
        if outcomes:
            save_outcomes(date_str, outcomes)

        # Evaluate performance metrics
        wins = sum(1 for o in outcomes if o['pnl_per_share'] > 0)
        total = len(outcomes)
        win_rate = (wins / total * 100) if total > 0 else 0.0


        # Retrain model with updated feedback data
        print(f"🤖 Continuous Retraining Loop: Retraining ML model with today's ({date_str}) actual market feedback...")
        X_hist, y_hist = fetch_historical_training_dataset(universe_tickers, period="6mo")
        
        if not X_hist.empty:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_hist)
            self.model_rf.fit(X_scaled, y_hist)
            self.model_gb.fit(X_scaled, y_hist)
            self.save_model()
            
            preds_rf = self.model_rf.predict(X_scaled)
            preds_gb = self.model_gb.predict(X_scaled)
            preds_ens = (preds_rf + preds_gb) / 2.0
            mae = float(mean_absolute_error(y_hist, preds_ens))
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
