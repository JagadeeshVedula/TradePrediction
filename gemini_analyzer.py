import os
import json
import re
import requests
from typing import Dict, List, Any, Optional

from config import (
    INVESTMENT_PER_STOCK,
    PROFIT_TARGET_INR,
    STOP_LOSS_INR,
    PROFIT_TARGET_PCT,
    STOP_LOSS_PCT,
    TRAILING_LOCK_PCT,
    TRAILING_STEP_PCT,
    PRE_10AM_DISASTER_STOP_PCT,
    TOP_N_PREDICTIONS,
    MIN_AI_CONFIDENCE_THRESHOLD,
    compute_trade_risk_levels
)

# Optional google-genai SDK import
try:
    from google import genai
    from google.genai import types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False

def get_gemini_api_key() -> str:
    """Retrieve Gemini API Key from environment or .env file."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        # Check config or directly in .env file if available
        if os.path.exists(".env"):
            try:
                with open(".env", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("GEMINI_API_KEY="):
                            key = line.split("=", 1)[1].strip()
                            break
            except Exception:
                pass
    return key

def is_gemini_configured() -> bool:
    """Check if a valid Gemini API key is configured."""
    key = get_gemini_api_key()
    return bool(key and len(key) > 10 and not key.startswith("your_"))

def _call_gemini_api(prompt: str, api_key: str, model_name: str = "gemini-2.5-flash") -> Optional[str]:
    """Call Gemini API using official SDK or direct REST fallback."""
    # 1. Try google-genai SDK if available
    if HAS_GENAI_SDK:
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            if response and response.text:
                return response.text
        except Exception as e:
            # Fall back to alternative model if 2.5 is not accessible
            if "2.5" in model_name:
                try:
                    client = genai.Client(api_key=api_key)
                    response = client.models.generate_content(
                        model="gemini-1.5-flash",
                        contents=prompt
                    )
                    if response and response.text:
                        return response.text
                except Exception:
                    pass
            print(f"Notice: google-genai SDK call ({e}). Trying direct REST endpoint...")

    # 2. Direct REST endpoint fallback (Zero dependencies, guaranteed compatibility)
    models_to_try = [model_name, "gemini-1.5-flash", "gemini-2.0-flash"]
    for m in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "topP": 0.95,
                "maxOutputTokens": 2048
            }
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=25)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        return parts[0]["text"]
            else:
                print(f"⚠️ Gemini REST attempt with {m} returned {resp.status_code}: {resp.text[:120]}")
        except Exception as e:
            print(f"⚠️ Gemini REST network error with {m}: {e}")

    return None

def _extract_json_from_response(text: str) -> Optional[Any]:
    """Cleanly parse JSON from LLM response, stripping code fences if present."""
    if not text:
        return None
    # Strip ```json ... ``` blocks
    cleaned = text.strip()
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if json_match:
        cleaned = json_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        # Try extracting text between first [ and last ] or { and }
        try:
            first_bracket = cleaned.find("[")
            last_bracket = cleaned.rfind("]")
            if first_bracket != -1 and last_bracket != -1:
                return json.loads(cleaned[first_bracket:last_bracket + 1])
        except Exception:
            pass
    return None

def analyze_and_rank_predictions_with_gemini(
    candidates: List[Dict[str, Any]],
    market_context: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Use Gemini AI to analyze candidate Indian stocks against global market cues (US & Singapore)
    and Times of India / Moneycontrol news to select the Top 5 with the HIGHEST CONFIDENCE.
    """
    if not candidates:
        return []

    api_key = get_gemini_api_key()
    if not is_gemini_configured():
        print("💡 [Gemini AI]: GEMINI_API_KEY is not set. You can provide it in .env or send /set_key <KEY> on Telegram.")
        print("⚡ [Fallback]: Selecting top stocks using quantitative technical ensemble scoring.")
        return _fallback_quantitative_ranking(candidates, market_context)

    print("🧠 [Gemini AI]: Feeding US/Singapore market cues, domestic news, and technical signals to Gemini...")

    # Format candidates for Gemini prompt
    candidate_summary = []
    for c in candidates:
        buy_p = c.get("buy_price", c["starting_price"])
        atr_pct = c.get("atr_pct") or c.get("features", {}).get("atr_pct", 1.5)
        risk_lvl = compute_trade_risk_levels(buy_p, atr_pct=atr_pct)
        pa = c.get("price_action") or {}
        candidate_summary.append({
            "ticker": c["ticker"],
            "sector": c.get("sector", ""),
            "day_open": c.get("day_open", buy_p),
            "buy_price": buy_p,
            "day_high": c.get("day_high", buy_p),
            "day_low": c.get("day_low", buy_p),
            "entry_time_ist": c.get("entry_time", ""),
            "intraday_gain_pct": c.get("intraday_gain_pct"),
            "above_vwap": c.get("above_vwap"),
            "atr_pct": round(atr_pct, 2),
            "avg_turnover_cr": c.get("avg_turnover_cr"),
            "quant_confidence": c.get("quant_confidence", c.get("confidence_score")),
            "candle_pattern": pa.get("candle_pattern"),
            "candle_category": pa.get("candle_category"),
            "buyer_seller_control": pa.get("control"),
            "close_position_pct": round(float(pa.get("close_position", 0.5)) * 100, 1) if pa else None,
            "pattern_confirmed": pa.get("confirmed"),
            "near_support": pa.get("at_support"),
            "near_resistance": pa.get("at_resistance"),
            "support_level": pa.get("support_level"),
            "resistance_level": pa.get("resistance_level"),
            "intraday_5m_signal": pa.get("intraday_5m_signal"),
            "price_action_summary": c.get("price_action_summary"),
            "target_rs": risk_lvl["target_rupees"],
            "stop_loss_rs": risk_lvl["stop_loss_rupees"],
            "expected_gain_pct": c.get("expected_gain_pct", 2.0),
            "rsi_14": c.get("features", {}).get("rsi_14", 50),
            "volume_ratio": c.get("features", {}).get("volume_ratio", 1.0),
            "macd_hist": c.get("features", {}).get("macd_hist", 0),
            "momentum_1d": c.get("features", {}).get("momentum_1d", 0),
            "recent_news": c.get("recent_news", [])
        })

    ind_status = market_context.get("indian_status", "NEUTRAL")
    ind_avg = market_context.get("indian_avg_pct", 0.0)
    nifty_vwap_ok = market_context.get("nifty_above_vwap")
    glob_status = market_context.get("global_status", "NEUTRAL")
    glob_avg = market_context.get("global_avg_pct", 0.0)
    nifty_vwap_str = "ABOVE VWAP" if nifty_vwap_ok is True else ("BELOW VWAP (BEARISH INTRADAY TREND)" if nifty_vwap_ok is False else "N/A")

    prompt = f"""
You are an elite Wall Street & Dalal Street Quantitative Market Strategist and AI Trading Engine.
Your task is to select up to TOP {TOP_N_PREDICTIONS} INDIAN STOCKS (< ₹500) from DIFFERENT sectors with the HIGHEST CONFIDENCE AND ACCURACY (>= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}%) for intraday trading today on the National Stock Exchange (NSE), evaluated right now at the live `buy_price`.

### INTRADAY TRADING STRATEGY RULES:
- Universe: Liquid NSE stocks priced strictly under ₹500 (>= ₹10 Cr/day turnover). Pick at most 1 stock per sector.
- Assumed Capital Allocation: ₹25,000 per stock (entered at the current live `buy_price`).
- Risk & Exit Strategy:
  * Pre-10:00 AM IST: Early target exit at +2.5% (min +₹10.00), protected by -{PRE_10AM_DISASTER_STOP_PCT*100:.1f}% disaster stop.
  * Post-10:00 AM IST: ATR-adaptive Target at ~+{PROFIT_TARGET_PCT*100:.1f}% above `buy_price` (min +₹1.00); Initial Stop-Loss is ~-{STOP_LOSS_PCT*100:.1f}% below `buy_price` (min -₹1.00). Upon hitting Target, SL immediately locks +{TRAILING_LOCK_PCT*100:.1f}% profit and trails +{TRAILING_STEP_PCT*100:.2f}% upward.

### LIVE MARKET STATUS (INDIAN & GLOBAL CUES):
Indian Market Status: {ind_status} ({ind_avg:+.2f}%) | Nifty 50 Intraday VWAP: {nifty_vwap_str} | Global Cues Status: {glob_status} ({glob_avg:+.2f}%) | Overall Tone: {market_context.get("overall_tone", "NEUTRAL")}
{market_context.get("summary_text", "US and Asian indices mixed.")}

### DOMESTIC FINANCIAL NEWS (MONEYCONTROL & TIMES OF INDIA):
{market_context.get("formatted_news_text", "No breaking headlines.")}

### TECHNICAL CANDIDATE STOCKS UNDER ₹500 (Pre-screened):
{json.dumps(candidate_summary, indent=2)}

### INSTRUCTIONS:
1. Synthesize Global & Indian Cues: If Indian Markets (Nifty/Sensex) are RED or choppy, apply capital-preservation discipline and score below 90% unless a stock shows clear relative strength above VWAP.
2. Eliminate Overextended & High-Noise Risks: Avoid stocks already up > +1.5% intraday (top chasing), overbought RSI (>72), or wild volatility (`atr_pct` > 3.2%) where stop-loss whipsaws are likely.
3. Candlestick Psychology & Confirmation Discipline (CRITICAL):
   - Evaluate candle **Control & Behavior**: Prefer **Momentum** candles closing near their High (`close_position_pct >= 70%`, Buyers in control) or multi-candle **Confirmed Reversals** (`MORNING_STAR`, `BULLISH_ENGULFING`, `CONFIRMED_HAMMER_AT_SUPPORT`).
   - **Wait for Confirmation**: Never recommend a trade on an unconfirmed single reversal candle (`UNCONFIRMED_HAMMER`) or an **Indecision** candle (`DOJI` / `SPINNING_TOP`, `pattern_confirmed: false`). Score unconfirmed setups < 90%.
   - **Context Matters**: Trust reversals formed at key `support_level` (`near_support: true`); reject `SHOOTING_STAR`, `BEARISH_ENGULFING`, `EVENING_STAR`, or rejection stalls near `resistance_level` without a confirmed breakout.
4. Select up to TOP {TOP_N_PREDICTIONS} Highest-Confidence Winners: Pick the strongest stocks under ₹500 with clean technical alignment (RSI 45-64, volume support, positive MACD, above VWAP, confirmed bullish price action) + favorable macro/news tailwind.
5. Assign an Objective AI Confidence Score (0.0% to 100.0%):
   - Assign >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% (e.g. 90.0% - 98.5%) when technicals & VWAP align cleanly, intraday setup is favorable, and stop-loss whipsaw risk is controlled. Any stock scoring >= 90.0% will be traded.
   - If Indian markets are RED/weak, breadth is poor, or setups look extended/choppy, assign below {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% (e.g. 70.0% - 88.5%) so capital is preserved.
5. Provide a crisp, high-impact `signal_reasons` for each (15-20 words max highlighting catalyst, news link, and technical momentum).

### OUTPUT FORMAT:
Return ONLY a valid JSON array of up to {TOP_N_PREDICTIONS} objects in this structure:
[
  {{
    "rank": 1,
    "ticker": "TICKER.NS",
    "confidence_score": 92.5,
    "expected_gain_pct": 2.8,
    "signal_reasons": "US metal rally tailwind + Heavy volume breakout & Bullish MACD crossover",
    "catalyst": "Global commodity rally & domestic PSU demand",
    "selection_basis": "Bullish technical setup with 1.4x volume surge, expanding MACD histogram, and strong support at entry. Chosen over other candidates due to high risk-reward ratio.",
    "news_impact": "Boosted by overnight surge in global metal indices and increased domestic infrastructure allocations reported in Economic Times."
  }}
]
"""

    response_text = _call_gemini_api(prompt, api_key)
    parsed = _extract_json_from_response(response_text) if response_text else None

    if parsed and isinstance(parsed, list) and len(parsed) >= 1:
        print(f"✨ [Gemini AI]: Successfully selected Top {len(parsed[:TOP_N_PREDICTIONS])} high-confidence stocks!")
        candidates_map = {c["ticker"]: c for c in candidates}
        final_picks = []

        for item in parsed[:TOP_N_PREDICTIONS]:
            ticker = item.get("ticker", "").strip()
            # Handle potential ticker variations (e.g. without .NS)
            if ticker not in candidates_map:
                if f"{ticker}.NS" in candidates_map:
                    ticker = f"{ticker}.NS"
                else:
                    # Match by base name
                    for cand_tick in candidates_map:
                        if cand_tick.startswith(ticker):
                            ticker = cand_tick
                            break

            base_cand = candidates_map.get(ticker)
            if not base_cand:
                continue

            start_p = base_cand.get("buy_price", base_cand["starting_price"])
            entry_t = base_cand.get("entry_time", "")
            conf = float(item.get("confidence_score", base_cand.get("confidence_score", 85.0)))

            # Hard anti-inflation guardrails: Gemini can veto/rank down, not inflate weak setups >= 90%
            quant_conf = float(base_cand.get("quant_confidence", base_cand.get("confidence_score", 85.0)))
            conf = min(conf, quant_conf + 6.0)
            cand_atr = float(base_cand.get("atr_pct") or base_cand.get("features", {}).get("atr_pct", 1.5))
            cand_gain = base_cand.get("intraday_gain_pct")
            cand_vwap = base_cand.get("above_vwap")
            if quant_conf < 82.0 or cand_atr > 3.2:
                conf = min(conf, 88.5)
            if cand_gain is not None and (cand_gain > 1.5 or cand_vwap is False):
                conf = min(conf, 88.5)
            if market_context.get("nifty_above_vwap") is False and market_context.get("indian_status") == "RED":
                conf = min(conf, 88.5)

            # Enforce candlestick psychology & multi-candle confirmation discipline
            pa = base_cand.get("price_action") or {}
            if pa:
                if pa.get("price_action_bias") == "BEARISH":
                    conf = min(conf, 85.0)
                elif pa.get("candle_pattern") == "UNCONFIRMED_HAMMER" or (
                    pa.get("candle_category") == "INDECISION" and not pa.get("confirmed")
                ):
                    conf = min(conf, 88.5)

            reasons = item.get("signal_reasons") or base_cand.get("signal_reasons", "Strong Bullish Catalyst")
            catalyst = item.get("catalyst", "")
            if catalyst and catalyst not in reasons:
                reasons = f"⚡ {catalyst} | {reasons}"

            exp_gain = float(item.get("expected_gain_pct", base_cand.get("expected_gain_pct", 2.0)))
            qty = max(1, int(INVESTMENT_PER_STOCK / start_p)) if start_p > 0 else base_cand.get("quantity", 0)
            inv_amt = round(qty * start_p, 2)
            sel_basis = item.get("selection_basis") or f"Bullish technical indicators aligned with {catalyst or 'sectoral momentum'}."
            news_imp = item.get("news_impact") or ("; ".join(base_cand.get("recent_news", [])) if base_cand.get("recent_news") else "Benefiting from positive broader market sentiment.")

            risk_lvl = compute_trade_risk_levels(start_p, atr_pct=cand_atr)
            target_p = base_cand.get("target_price") or round(start_p + risk_lvl["target_rupees"], 2)
            stop_l = base_cand.get("stop_loss") or round(start_p - risk_lvl["stop_loss_rupees"], 2)

            final_picks.append({
                "rank": len(final_picks) + 1,
                "ticker": ticker,
                "sector": base_cand.get("sector", ""),
                "atr_pct": cand_atr,
                "price_action": base_cand.get("price_action"),
                "price_action_summary": base_cand.get("price_action_summary"),
                "starting_price": start_p,
                "buy_price": start_p,
                "day_open": base_cand.get("day_open", start_p),
                "day_high": base_cand.get("day_high", start_p),
                "day_low": base_cand.get("day_low", start_p),
                "entry_time": entry_t,
                "expected_gain_pct": round(exp_gain, 2),
                "target_price": round(float(target_p), 2),
                "stop_loss": round(float(stop_l), 2),
                "confidence_score": round(conf, 1),
                "quantity": qty,
                "invested_amount": inv_amt,
                "signal_reasons": reasons,
                "selection_basis": sel_basis,
                "news_impact": news_imp,
                "catalyst": catalyst,
                "gemini_selected": True
            })

        if isinstance(market_context, dict):
            market_context["_evaluated_picks"] = final_picks

        qualifying_picks = [p for p in final_picks if p.get("confidence_score", 0.0) >= MIN_AI_CONFIDENCE_THRESHOLD]
        if qualifying_picks:
            return qualifying_picks[:TOP_N_PREDICTIONS]
        else:
            print(f"⚠️ [Gemini AI]: 0/{TOP_N_PREDICTIONS} stocks met >={MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold.")
            return []

    print("⚠️ [Gemini AI]: Could not parse complete selection from Gemini output. Falling back to quantitative ranking.")
    return _fallback_quantitative_ranking(candidates, market_context)

def _fallback_quantitative_ranking(
    candidates: List[Dict[str, Any]],
    market_context: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Quantitative fallback ranking when Gemini API is unavailable."""
    overall_tone = market_context.get("overall_tone", "NEUTRAL")
    
    # Sort candidates prioritizing high confidence score (accuracy) and expected gain
    sorted_candidates = sorted(
        candidates,
        key=lambda x: (x.get("confidence_score", 50) * 1.5 + x.get("expected_gain_pct", 0) * 0.5),
        reverse=True
    )
    
    top_picks = []
    for rank, item in enumerate(sorted_candidates[:TOP_N_PREDICTIONS], start=1):
        item_copy = dict(item)
        item_copy["rank"] = rank
        item_copy["gemini_selected"] = False
        reasons = item_copy.get("signal_reasons", "Bullish Technical Momentum")
        # Augment with macro context
        base_conf = item_copy.get("confidence_score", 90.0)
        if overall_tone == "BULLISH":
            reasons = f"Global Bullish Support | {reasons}"
            item_copy["confidence_score"] = min(98.5, base_conf + 3.0)
        elif overall_tone == "BEARISH":
            reasons = f"Macro Headwind Caution | {reasons}"
            item_copy["confidence_score"] = max(50.0, base_conf - 5.0)
        item_copy["signal_reasons"] = reasons
        top_picks.append(item_copy)

    if isinstance(market_context, dict):
        market_context["_evaluated_picks"] = top_picks

    qualifying = [p for p in top_picks if p.get("confidence_score", 0.0) >= MIN_AI_CONFIDENCE_THRESHOLD]
    return qualifying[:TOP_N_PREDICTIONS]


def generate_unconfident_market_analysis_markdown(
    date_str: str,
    market_context: Optional[Dict[str, Any]] = None,
    evaluated_picks: Optional[List[Dict[str, Any]]] = None,
    candidates: Optional[List[Dict[str, Any]]] = None,
    saved_notes: str = ""
) -> str:
    """
    Build a detailed alert when AI is not confident (no stock >= 90% confidence):
    Includes exact 'AI is not confident for todays market' alert,
    Indian & Global Market Status (GREEN / RED), and Gemini AI market & candidate analysis.
    """
    import datetime
    from zoneinfo import ZoneInfo
    from market_news import get_market_context_summary, format_market_status_lines

    if not market_context:
        market_context = get_market_context_summary()

    now_ist_str = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%H:%M IST")
    evaluated = evaluated_picks or market_context.get("_evaluated_picks") or []
    screened = evaluated if evaluated else (candidates[:4] if candidates else [])

    lines = []
    lines.append(f"⚠️ *AI Trading Alert ({date_str} @ {now_ist_str}):*")
    lines.append("🛡️ *AI is not confident for todays market.*")
    lines.append(f"No stocks (< ₹500) met the required >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold for intraday trading.")
    lines.append("💰 Capital is 100% preserved. No trades recommended today.")
    lines.append("───────────────────────────")

    # Section 1: Market Status (GREEN / RED)
    status_lines = format_market_status_lines(market_context)
    if status_lines:
        lines.append("📊 *MARKET STATUS (GREEN / RED):*")
        lines.extend(status_lines)
    else:
        tone = market_context.get("overall_tone", "NEUTRAL")
        tone_badge = "🟢 GREEN (BULLISH)" if tone == "BULLISH" else ("🔴 RED (BEARISH)" if tone == "BEARISH" else "🟡 MIXED/NEUTRAL")
        lines.append(f"📊 *MARKET STATUS:* {tone_badge}")

    news_items = market_context.get("news_items", [])
    if news_items:
        lines.append(f"📰 *Top Headline:* _{news_items[0]['title']}_")
    lines.append("───────────────────────────")

    # Section 2: Gemini AI Market & Risk Analysis
    lines.append("🧠 *GEMINI AI MARKET ANALYSIS:*")
    gemini_verdict = ""
    api_key = get_gemini_api_key()
    if is_gemini_configured():
        cand_brief = [
            {
                "ticker": c.get("ticker"),
                "buy_price": c.get("buy_price", c.get("starting_price")),
                "confidence_score": c.get("confidence_score"),
                "intraday_gain_pct": c.get("intraday_gain_pct"),
                "signal_reasons": c.get("signal_reasons", "")
            }
            for c in screened[:4]
        ]
        prompt = f"""
You are an elite NSE Quantitative Strategist. No stocks under ₹500 met the >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% confidence threshold on {date_str} ({now_ist_str}).
Summarize in 3 crisp bullet points WHY the AI is cautious/not confident right now:
1. Live Market Status Assessment (Indian Nifty/Sensex Green/Red & Global Cues)
2. Top Screened Candidates Risk Assessment (why their technicals/momentum/news fell short of {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% conviction)
3. Capital Preservation Verdict for today

MARKET SUMMARY:
Indian Status: {market_context.get('indian_status', 'NEUTRAL')} ({market_context.get('indian_avg_pct', 0.0):+.2f}%)
Global Status: {market_context.get('global_status', 'NEUTRAL')} ({market_context.get('global_avg_pct', 0.0):+.2f}%)
{market_context.get('summary_text', '')}

NEWS:
{market_context.get('formatted_news_text', 'No major breaking news.')}

TOP SCREENED STOCKS (< ₹500):
{json.dumps(cand_brief, indent=2)}

Return clean bullet text only (no JSON, max 120 words).
"""
        resp = _call_gemini_api(prompt, api_key)
        if resp:
            gemini_verdict = resp.strip()

    if not gemini_verdict:
        if saved_notes and "Threshold" not in saved_notes and len(saved_notes) > 40:
            gemini_verdict = saved_notes
        else:
            ind_s = market_context.get("indian_status", "NEUTRAL")
            ind_p = market_context.get("indian_avg_pct", 0.0)
            glob_s = market_context.get("global_status", "NEUTRAL")
            glob_p = market_context.get("global_avg_pct", 0.0)
            gemini_verdict = (
                f"• *Market Sentiment:* Indian markets are *{ind_s}* ({ind_p:+.2f}%) while global cues are *{glob_s}* ({glob_p:+.2f}%).\n"
                f"• *Conviction Gap:* Screened stocks under ₹500 lacked sufficient breakout alignment (volume surge + intraday VWAP strength + low whipsaw risk) to satisfy the >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% safety threshold.\n"
                f"• *Action:* Preserving 100% capital rather than forcing low-conviction trades."
            )

    lines.append(gemini_verdict)

    if screened:
        lines.append("")
        lines.append("📋 *Top Screened Stocks Evaluated (< ₹500):*")
        for c in screened[:3]:
            t = c.get("ticker", "")
            p_val = c.get("buy_price", c.get("starting_price", 0.0))
            conf = c.get("confidence_score", 0.0)
            reason = c.get("selection_basis") or c.get("signal_reasons") or "Insufficient breakout confluence"
            lines.append(f"  • *{t}* @ ₹{p_val:.2f} — Confidence: {conf:.1f}% (< {MIN_AI_CONFIDENCE_THRESHOLD:.0f}%) | _{reason}_")

    return "\n".join(lines)

def generate_macro_briefing_markdown(market_context: Dict[str, Any]) -> str:
    """Generate clean macro briefing summary for reports and Telegram."""
    lines = []
    tone = market_context.get("overall_tone", "NEUTRAL")
    tone_emoji = "🟢 BULLISH" if tone == "BULLISH" else ("🔴 BEARISH" if tone == "BEARISH" else "🟡 MIXED/NEUTRAL")
    
    lines.append(f"🌐 *GLOBAL CUES & PRE-MARKET SENTIMENT:* {tone_emoji}")
    cues_text = market_context.get("summary_text", "")
    if cues_text:
        lines.append(cues_text)
    
    news_items = market_context.get("news_items", [])
    if news_items:
        lines.append("\n📰 *Key Domestic Catalysts (Moneycontrol & TOI):*")
        for n in news_items[:3]:
            lines.append(f"  • _{n['title']}_")
    
    return "\n".join(lines)


def generate_gemini_analysis_markdown(
    date_str: str,
    predictions: List[Dict[str, Any]],
    market_context: Optional[Dict[str, Any]] = None
) -> str:
    """
    Generate comprehensive, transparent deep-dive report on:
    - On what bases Gemini AI selected the Top 2 Nifty 50 stocks
    - How global market cues and domestic financial news impacted them
    - Full quantitative and fundamental risk-reward breakdown
    """
    if not market_context:
        from market_news import get_market_context_summary
        market_context = get_market_context_summary()

    lines = []
    lines.append("🧠 *GOOGLE GEMINI AI — DEEP STOCK SELECTION ANALYSIS* 🚀")
    lines.append(f"📅 *Date:* `{date_str}` | *Universe:* Indian Stocks (< ₹500)")
    lines.append("───────────────────────────")

    # Section 1: Live Indian & Global Market Status (GREEN / RED)
    from market_news import format_market_status_lines
    status_lines = format_market_status_lines(market_context)
    if status_lines:
        lines.extend(status_lines)
    else:
        tone = market_context.get("overall_tone", "NEUTRAL")
        tone_emoji = "🟢 GREEN (BULLISH)" if tone == "BULLISH" else ("🔴 RED (BEARISH)" if tone == "BEARISH" else "🟡 MIXED / NEUTRAL")
        lines.append(f"🌐 *MARKET STATUS:* {tone_emoji}")
        cues_summary = market_context.get("summary_text", "")
        if cues_summary:
            lines.append(cues_summary)
    lines.append("")

    # Section 2: Domestic Financial News Landscape
    news_items = market_context.get("news_items", [])
    if news_items:
        lines.append("📰 *DOMESTIC NEWS HEADLINES (Moneycontrol & TOI):*")
        for item in news_items[:3]:
            lines.append(f"  • *[{item['source']}]* _{item['title']}_")
        lines.append("")

    lines.append("───────────────────────────")
    lines.append(f"🎯 *TOP {len(predictions)} PICKS — SELECTION BASES & NEWS IMPACT:*")
    lines.append("───────────────────────────")

    rank_emojis = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣"]

    for idx, p in enumerate(predictions):
        rank_icon = rank_emojis[idx] if idx < len(rank_emojis) else f"#{idx+1}"
        ticker = p.get('ticker', '')
        start_p = p.get('starting_price', 0.0)
        target_p = p.get('target_price', start_p + PROFIT_TARGET_INR)
        stop_l = p.get('stop_loss', start_p - STOP_LOSS_INR)
        conf = p.get('confidence_score', 85.0)
        exp_gain = p.get('expected_gain_pct', 2.0)
        qty = p.get('quantity', max(1, int(INVESTMENT_PER_STOCK / start_p))) if start_p > 0 else 0
        inv_amt = p.get('invested_amount', round(qty * start_p, 2))

        # Bases & News data
        sel_basis = p.get('selection_basis') or p.get('signal_reasons') or "Strong technical alignment across MACD, volume, and momentum indicators."
        news_imp = p.get('news_impact') or "Supported by domestic sector resilience and positive fund flows."
        catalyst = p.get('catalyst') or ""

        conf_badge = f"🔥 *{conf:.1f}% Conviction*" if conf >= 90 else f"⭐ *{conf:.1f}% Conviction*"
        entry_t = p.get('entry_time', '')
        buy_label = f"Purchased Price (@ {entry_t} IST)" if entry_t else "Purchased Price"
        day_open = float(p.get('day_open') or start_p)
        day_high = float(p.get('day_high') or start_p)
        day_low = float(p.get('day_low') or start_p)

        lines.append(f"{rank_icon} *{ticker}*  {conf_badge}")
        lines.append(f"  • *Prices:* Starting (Open): ₹{day_open:.2f} | {buy_label}: ₹{start_p:.2f} | Day High: ₹{day_high:.2f} | Day Low: ₹{day_low:.2f}")
        lines.append(f"  • *Targets & SL:* Target: ₹{target_p:.2f} | Initial SL: ₹{stop_l:.2f}")
        lines.append(f"  • *Position Size:* {qty} shares (Allocated: ₹{inv_amt:,.2f} | Exp. Gain: +{exp_gain:.2f}%)")
        if catalyst:
            lines.append(f"  • ⚡ *Primary Catalyst:* _{catalyst}_")
        lines.append(f"  • 📊 *Selection Basis (Why Gemini Chose It):*")
        lines.append(f"    {sel_basis}")
        lines.append(f"  • 📰 *News Impact & Market Influence:*")
        lines.append(f"    {news_imp}")
        lines.append("")

    lines.append("───────────────────────────")
    lines.append("⚙️ *SELECTION METHODOLOGY TRANSPARENCY:*")
    lines.append("1. *Universe Filter:* Screened all liquid NSE stocks priced strictly under ₹500.")
    lines.append("2. *Quantitative ML Model:* Screened technical indicators (RSI, MACD, Volume Surge, ATR, Anti-Chase Momentum).")
    lines.append("3. *Macro & News Ingestion:* Live Indian (Nifty/Sensex) + US/Asian index cues and RSS news fed into Gemini 2.5 Flash.")
    lines.append(f"4. *AI Synthesis:* Gemini analyzed news tailwinds vs downside volatility risk to pick stocks >= {MIN_AI_CONFIDENCE_THRESHOLD:.0f}% conviction (up to Top {TOP_N_PREDICTIONS}).")
    lines.append(f"5. *Intraday Trade Rules:* Assumed ₹25k allocation; Post-10:00 AM Target +{PROFIT_TARGET_PCT*100:.1f}% / Initial SL -{STOP_LOSS_PCT*100:.1f}% (Trailing SL locks +{TRAILING_LOCK_PCT*100:.1f}% profit on hit).")

    return "\n".join(lines)


def run_gemini_deep_analysis(date_str: Optional[str] = None) -> str:
    """
    Produce and return Gemini Deep Analysis report for a given date.
    Pulls existing predictions from database or runs fresh analysis.
    """
    import datetime
    from zoneinfo import ZoneInfo
    from database import get_predictions_by_date, get_outcomes_by_date, get_latest_predictions, save_predictions, get_daily_session_status
    from market_news import get_market_context_summary

    ist = ZoneInfo("Asia/Kolkata")
    explicit_date = bool(date_str)
    if not date_str:
        date_str = datetime.datetime.now(ist).strftime("%Y-%m-%d")

    # 1. Fetch predictions and recorded outcomes for date_str
    predictions = get_predictions_by_date(date_str)
    existing_outcomes = get_outcomes_by_date(date_str)

    # 2. If predictions table was cleared but outcomes table has today's stocks, reconstruct predictions from outcomes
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

    # 3. Only if BOTH predictions and outcomes are empty, check if session was marked AI_UNCONFIDENT or market holiday
    if not predictions:
        from market_calendar import is_market_holiday, format_market_holiday_message
        session_status = get_daily_session_status(date_str)
        if session_status and session_status.get('status') == 'AI_UNCONFIDENT':
            return generate_unconfident_market_analysis_markdown(
                date_str,
                market_context=get_market_context_summary(),
                saved_notes=session_status.get('notes', '')
            )
        holiday, _ = is_market_holiday(date_str)
        if holiday:
            return format_market_holiday_message(date_str)
        return (
            f"⚠️ *Google Gemini AI Deep Analysis ({date_str}):*\n"
            f"No morning predictions recorded in database for {date_str}. "
            f"Please run morning prediction (/morning) first so Gemini can analyze today's chosen picks."
        )

    # If predictions exist, ensure at least 1 meets minimum threshold
    if predictions and all(float(p.get('confidence_score', MIN_AI_CONFIDENCE_THRESHOLD)) < MIN_AI_CONFIDENCE_THRESHOLD for p in predictions):
        return generate_unconfident_market_analysis_markdown(
            date_str,
            market_context=get_market_context_summary(),
            evaluated_picks=predictions
        )

    market_context = get_market_context_summary()

    # If predictions exist and have selection_basis
    if predictions and any(p.get("selection_basis") for p in predictions):
        return generate_gemini_analysis_markdown(date_str, predictions, market_context)

    # If predictions exist but lack detailed selection_basis, ask Gemini to enrich them
    api_key = get_gemini_api_key()
    if predictions and is_gemini_configured():
        prompt = f"""
You are an expert Dalal Street stock strategist. Explain in detail the exact selection bases and news impact for these Top {len(predictions)} Indian stocks (< ₹500) predicted for trading on {date_str}:

STOCKS:
{json.dumps([{ 'ticker': p['ticker'], 'starting_price': p['starting_price'], 'signal_reasons': p.get('signal_reasons', '') } for p in predictions], indent=2)}

GLOBAL CUES:
{market_context.get('summary_text', '')}

DOMESTIC NEWS:
{market_context.get('formatted_news_text', '')}

For EACH stock, return a JSON array with:
- "ticker": ticker
- "selection_basis": 2-3 sentences explaining technical reasons (momentum, volume, price support) and why chosen over other stocks
- "news_impact": 1-2 sentences explaining specific company or sectoral news impacting it today
- "catalyst": crisp 4-6 word catalyst phrase

Return ONLY valid JSON array.
"""
        resp = _call_gemini_api(prompt, api_key)
        parsed = _extract_json_from_response(resp) if resp else None
        if parsed and isinstance(parsed, list):
            parsed_map = {item["ticker"]: item for item in parsed if "ticker" in item}
            for p in predictions:
                t = p["ticker"]
                info = parsed_map.get(t) or parsed_map.get(t.replace(".NS", ""))
                if info:
                    p["selection_basis"] = info.get("selection_basis", p.get("signal_reasons", ""))
                    p["news_impact"] = info.get("news_impact", "Supported by sectoral news flow.")
                    p["catalyst"] = info.get("catalyst", "")

            # Persist enriched selection bases into database
            save_predictions(date_str, predictions)
            return generate_gemini_analysis_markdown(date_str, predictions, market_context)

    return generate_gemini_analysis_markdown(date_str, predictions, getattr(predictor, "last_market_context", market_context))

