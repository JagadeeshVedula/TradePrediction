import sys
import requests
import datetime
import xml.etree.ElementTree as ET
import html
import yfinance as yf
from typing import Dict, List, Any, Optional

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Global & Indian Index Tickers on Yahoo Finance
INDIAN_INDICES = {
    "Nifty 50": "^NSEI",
    "BSE Sensex": "^BSESN"
}

US_INDICES = {
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "Dow Jones": "^DJI"
}

ASIAN_INDICES = {
    "Singapore Straits Times": "^STI",
    "Nikkei 225": "^N225"
}

# Reliable RSS Feeds for Financial & Market News
RSS_FEEDS = [
    {
        "name": "Moneycontrol Market Reports",
        "url": "https://www.moneycontrol.com/rss/marketreports.xml"
    },
    {
        "name": "Moneycontrol Top News",
        "url": "https://www.moneycontrol.com/rss/MCtopnews.xml"
    },
    {
        "name": "Times of India Business",
        "url": "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms"
    },
    {
        "name": "Economic Times Markets",
        "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"
    }
]

def clean_html_text(raw_text: Optional[str]) -> str:
    """Clean HTML entities and whitespace from text."""
    if not raw_text:
        return ""
    # Unescape HTML entities (e.g. &#39; -> ', &amp; -> &)
    cleaned = html.unescape(raw_text)
    # Remove simple XML/HTML tags
    cleaned = cleaned.replace("<![CDATA[", "").replace("]]>", "")
    cleaned = " ".join(cleaned.split())
    return cleaned.strip()

def fetch_global_market_cues() -> Dict[str, Any]:
    """
    Fetch live Indian indices (Nifty 50 & Sensex) and latest US/Asian/Singapore indices.
    Returns structured metrics including close, % change, GREEN/RED status, and overall tone.
    """
    results = {
        "indian_markets": {},
        "us_markets": {},
        "asian_markets": {},
        "indian_status": "NEUTRAL",
        "indian_avg_pct": 0.0,
        "nifty_above_vwap": None,
        "nifty_vwap": None,
        "global_status": "NEUTRAL",
        "global_avg_pct": 0.0,
        "overall_tone": "NEUTRAL",
        "summary_text": ""
    }

    all_symbols = list(INDIAN_INDICES.values()) + list(US_INDICES.values()) + list(ASIAN_INDICES.values())
    try:
        data = yf.download(all_symbols, period="5d", progress=False)
        close_df = data["Close"] if (not data.empty and "Close" in data) else None

        # Helper to compute live/latest change (prefers fast_info for live intraday Green/Red accuracy)
        def get_stat(sym: str, prefer_live: bool = False) -> Optional[Dict[str, Any]]:
            if prefer_live:
                try:
                    fi = yf.Ticker(sym).fast_info
                    last_p = getattr(fi, "last_price", None)
                    prev_c = getattr(fi, "previous_close", None)
                    if last_p and prev_c and float(last_p) > 0 and float(prev_c) > 0:
                        last_close = float(last_p)
                        prev_close = float(prev_c)
                        change = last_close - prev_close
                        change_pct = (change / prev_close) * 100
                        return {
                            "last_close": round(last_close, 2),
                            "prev_close": round(prev_close, 2),
                            "change": round(change, 2),
                            "change_pct": round(change_pct, 2),
                            "color": "GREEN" if change_pct >= 0 else "RED",
                            "sentiment": "BULLISH" if change_pct >= 0.2 else ("BEARISH" if change_pct <= -0.2 else "FLAT")
                        }
                except Exception:
                    pass

            if close_df is None or sym not in close_df:
                return None
            try:
                series = close_df[sym].dropna()
                if len(series) < 2:
                    return None
                last_close = float(series.iloc[-1])
                prev_close = float(series.iloc[-2])
                change = last_close - prev_close
                change_pct = (change / prev_close) * 100
                return {
                    "last_close": round(last_close, 2),
                    "prev_close": round(prev_close, 2),
                    "change": round(change, 2),
                    "change_pct": round(change_pct, 2),
                    "color": "GREEN" if change_pct >= 0 else "RED",
                    "sentiment": "BULLISH" if change_pct >= 0.2 else ("BEARISH" if change_pct <= -0.2 else "FLAT")
                }
            except Exception:
                return None

        for name, sym in INDIAN_INDICES.items():
            st = get_stat(sym, prefer_live=True)
            if st:
                results["indian_markets"][name] = st

        for name, sym in US_INDICES.items():
            st = get_stat(sym, prefer_live=False)
            if st:
                results["us_markets"][name] = st

        for name, sym in ASIAN_INDICES.items():
            st = get_stat(sym, prefer_live=True)
            if st:
                results["asian_markets"][name] = st

        # Indian market GREEN/RED status
        ind_pcts = [v["change_pct"] for v in results["indian_markets"].values()]
        ind_avg = sum(ind_pcts) / len(ind_pcts) if ind_pcts else 0.0
        results["indian_avg_pct"] = round(ind_avg, 2)
        if ind_pcts:
            results["indian_status"] = "GREEN" if ind_avg >= 0 else "RED"

        # Check live Nifty 50 intraday trend relative to intraday VWAP/TWAP
        try:
            nifty_5m = yf.download("^NSEI", period="1d", interval="5m", progress=False)
            if not nifty_5m.empty:
                if hasattr(nifty_5m.columns, "nlevels") and nifty_5m.columns.nlevels > 1:
                    nifty_5m.columns = nifty_5m.columns.get_level_values(0)
                typical = (nifty_5m["High"] + nifty_5m["Low"] + nifty_5m["Close"]) / 3.0
                vol_s = nifty_5m["Volume"].fillna(0) if "Volume" in nifty_5m.columns else None
                if vol_s is not None and float(vol_s.sum()) > 0:
                    nifty_vwap = float((typical * vol_s).sum() / float(vol_s.sum()))
                else:
                    nifty_vwap = float(typical.mean())
                last_n = float(nifty_5m["Close"].iloc[-1])
                results["nifty_vwap"] = round(nifty_vwap, 2)
                results["nifty_above_vwap"] = bool(last_n >= nifty_vwap)
        except Exception:
            pass

        # Calculate overall global market tone
        us_pcts = [v["change_pct"] for v in results["us_markets"].values()]
        asian_pcts = [v["change_pct"] for v in results["asian_markets"].values()]
        global_pcts = us_pcts + asian_pcts
        global_avg = sum(global_pcts) / len(global_pcts) if global_pcts else 0.0
        results["global_avg_pct"] = round(global_avg, 2)
        if global_pcts:
            results["global_status"] = "GREEN" if global_avg >= 0 else "RED"

        # Weight live Indian indices together with global cues when Indian markets have data
        combined_avg = (ind_avg * 0.6 + global_avg * 0.4) if (ind_pcts and global_pcts) else (ind_avg if ind_pcts else global_avg)

        if combined_avg >= 0.30:
            results["overall_tone"] = "BULLISH"
        elif combined_avg <= -0.30:
            results["overall_tone"] = "BEARISH"
        else:
            results["overall_tone"] = "MIXED/NEUTRAL"

        lines = []
        for name, st in results["indian_markets"].items():
            sym_icon = "🟢" if st["change_pct"] >= 0 else "🔴"
            lines.append(f"{sym_icon} {name} (India): {st['last_close']:,.2f} ({st['change_pct']:+.2f}%)")
        for name, st in results["us_markets"].items():
            sym_icon = "🟢" if st["change_pct"] >= 0 else "🔴"
            lines.append(f"{sym_icon} {name}: {st['last_close']:,.2f} ({st['change_pct']:+.2f}%)")
        for name, st in results["asian_markets"].items():
            sym_icon = "🟢" if st["change_pct"] >= 0 else "🔴"
            lines.append(f"{sym_icon} {name}: {st['last_close']:,.2f} ({st['change_pct']:+.2f}%)")
        results["summary_text"] = "\n".join(lines)

    except Exception as e:
        print(f"⚠️ Notice: Global cues fetch encountered issue ({e}). Continuing...")

    return results

def fetch_indian_financial_news(limit: int = 12) -> List[Dict[str, str]]:
    """
    Fetch top headlines from Moneycontrol and Times of India / Economic Times RSS feeds.
    Returns a list of dicts: {'title': ..., 'source': ..., 'summary': ...}
    """
    articles = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    seen_titles = set()

    for feed in RSS_FEEDS:
        try:
            resp = requests.get(feed["url"], headers=headers, timeout=6)
            if resp.status_code != 200:
                continue

            root = ET.fromstring(resp.content)
            items = root.findall(".//item")
            for item in items[:4]:
                title_elem = item.find("title")
                desc_elem = item.find("description")
                
                title = clean_html_text(title_elem.text if title_elem is not None else "")
                desc = clean_html_text(desc_elem.text if desc_elem is not None else "")
                
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)

                # Skip non-relevant articles if any
                articles.append({
                    "title": title,
                    "source": feed["name"],
                    "summary": desc[:180] + ("..." if len(desc) > 180 else "")
                })

                if len(articles) >= limit:
                    break
        except Exception:
            continue

        if len(articles) >= limit:
            break

    return articles

def fetch_stock_specific_news(ticker: str, max_items: int = 2) -> List[str]:
    """Fetch recent news headlines specifically for a given stock ticker."""
    headlines = []
    try:
        t = yf.Ticker(ticker)
        news_items = getattr(t, "news", [])
        if news_items:
            for item in news_items[:max_items]:
                # Handle both dict formats in recent yfinance versions
                title = item.get("title") or (item.get("content", {}).get("title") if isinstance(item.get("content"), dict) else None)
                if title:
                    clean_title = clean_html_text(title)
                    if clean_title:
                        headlines.append(clean_title)
    except Exception:
        pass
    return headlines

def get_market_context_summary() -> Dict[str, Any]:
    """
    Produce comprehensive market context combining US/Singapore indices and domestic news.
    Ready to pass directly to Gemini AI.
    """
    global_cues = fetch_global_market_cues()
    news_items = fetch_indian_financial_news(limit=10)

    formatted_news = []
    for idx, item in enumerate(news_items, start=1):
        formatted_news.append(f"{idx}. [{item['source']}] {item['title']}")

    return {
        "global_cues": global_cues,
        "indian_markets": global_cues.get("indian_markets", {}),
        "indian_status": global_cues.get("indian_status", "NEUTRAL"),
        "indian_avg_pct": global_cues.get("indian_avg_pct", 0.0),
        "nifty_above_vwap": global_cues.get("nifty_above_vwap"),
        "nifty_vwap": global_cues.get("nifty_vwap"),
        "global_status": global_cues.get("global_status", "NEUTRAL"),
        "global_avg_pct": global_cues.get("global_avg_pct", 0.0),
        "news_items": news_items,
        "formatted_news_text": "\n".join(formatted_news),
        "overall_tone": global_cues.get("overall_tone", "NEUTRAL"),
        "summary_text": global_cues.get("summary_text", "")
    }


def format_market_status_lines(market_context: Optional[Dict[str, Any]]) -> List[str]:
    """Format Indian & Global market GREEN/RED status lines cleanly for Telegram/Markdown reports."""
    if not market_context:
        return []

    lines: List[str] = []
    gc = market_context.get("global_cues", {}) or {}
    ind_markets = market_context.get("indian_markets") or gc.get("indian_markets", {})
    us_markets = gc.get("us_markets", {})
    asian_markets = gc.get("asian_markets", {})

    ind_status = market_context.get("indian_status") or gc.get("indian_status", "NEUTRAL")
    ind_avg = market_context.get("indian_avg_pct", gc.get("indian_avg_pct", 0.0))
    glob_status = market_context.get("global_status") or gc.get("global_status", "NEUTRAL")
    glob_avg = market_context.get("global_avg_pct", gc.get("global_avg_pct", 0.0))

    if ind_markets:
        ind_badge = f"🟢 GREEN ({ind_avg:+.2f}%)" if ind_status == "GREEN" else (f"🔴 RED ({ind_avg:+.2f}%)" if ind_status == "RED" else "🟡 NEUTRAL")
        lines.append(f"🇮🇳 *INDIAN MARKET STATUS:* {ind_badge}")
        ind_parts = []
        for name, st in ind_markets.items():
            icon = "🟢" if st["change_pct"] >= 0 else "🔴"
            ind_parts.append(f"{icon} {name}: {st['last_close']:,.2f} ({st['change_pct']:+.2f}%)")
        if ind_parts:
            lines.append("  • " + " | ".join(ind_parts))

    tone = market_context.get("overall_tone", "NEUTRAL")
    if glob_status in ("GREEN", "RED"):
        glob_badge = f"🟢 GREEN ({glob_avg:+.2f}%)" if glob_status == "GREEN" else f"🔴 RED ({glob_avg:+.2f}%)"
    else:
        glob_badge = "🟢 GREEN (BULLISH)" if tone == "BULLISH" else ("🔴 RED (BEARISH)" if tone == "BEARISH" else "🟡 MIXED/NEUTRAL")

    lines.append(f"🌐 *GLOBAL CUES (US & SINGAPORE):* {glob_badge}")
    cue_parts = []
    for name in ["S&P 500", "Nasdaq", "Dow Jones"]:
        if name in us_markets:
            st = us_markets[name]
            icon = "🟢" if st["change_pct"] >= 0 else "🔴"
            cue_parts.append(f"{icon} {name} {st['change_pct']:+.2f}%")
    if "Singapore Straits Times" in asian_markets:
        st = asian_markets["Singapore Straits Times"]
        icon = "🟢" if st["change_pct"] >= 0 else "🔴"
        cue_parts.append(f"{icon} SGX/STI {st['change_pct']:+.2f}%")
    if cue_parts:
        lines.append("  • " + " | ".join(cue_parts))

    return lines

if __name__ == "__main__":
    print("Testing market_news module...")
    ctx = get_market_context_summary()
    print("\n🌐 Global Cues:")
    print(ctx["summary_text"])
    print(f"\nOverall Tone: {ctx['overall_tone']}")
    print("\n📰 Domestic News Headlines:")
    print(ctx["formatted_news_text"])
