import datetime
from typing import Dict, Optional, Tuple
from zoneinfo import ZoneInfo
import requests

# Official NSE India Equity Segment Trading Holidays for 2026 (Weekday Holidays)
NSE_HOLIDAYS_2026: Dict[str, str] = {
    "2026-01-15": "Municipal Corporation Election - Maharashtra",
    "2026-01-26": "Republic Day",
    "2026-03-03": "Holi",
    "2026-03-26": "Shri Ram Navami",
    "2026-03-31": "Shri Mahavir Jayanti",
    "2026-04-03": "Good Friday",
    "2026-04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "2026-05-01": "Maharashtra Day",
    "2026-05-28": "Bakri Id",
    "2026-06-26": "Muharram",
    "2026-09-14": "Ganesh Chaturthi",
    "2026-10-02": "Mahatma Gandhi Jayanti",
    "2026-10-20": "Dussehra",
    "2026-11-10": "Diwali-Balipratipada",
    "2026-11-24": "Prakash Gurpurb Sri Guru Nanak Dev",
    "2026-12-25": "Christmas",
}

# Annual fixed-date national/exchange holidays used as fallback for years not explicitly listed
FIXED_ANNUAL_HOLIDAYS: Dict[str, str] = {
    "01-26": "Republic Day",
    "05-01": "Maharashtra Day",
    "08-15": "Independence Day",
    "10-02": "Mahatma Gandhi Jayanti",
    "12-25": "Christmas",
}

_LIVE_HOLIDAY_CACHE: Optional[Dict[str, str]] = None


def fetch_nse_holidays_live(timeout: int = 3) -> Dict[str, str]:
    """
    Attempt to fetch official NSE India trading holiday calendar dynamically.
    Returns a mapping of YYYY-MM-DD -> holiday description, or {} if unavailable.
    """
    global _LIVE_HOLIDAY_CACHE
    if _LIVE_HOLIDAY_CACHE is not None:
        return _LIVE_HOLIDAY_CACHE

    holidays: Dict[str, str] = {}
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nseindia.com/resources/exchange-communication-holidays",
    }
    try:
        resp = requests.get(
            "https://www.nseindia.com/api/holiday-master?type=trading",
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            # Equity segment key on NSE holiday-master is "CM" (Capital Market)
            cm_list = data.get("CM") or []
            for item in cm_list:
                raw_date = (item.get("tradingDate") or "").strip()
                desc = (item.get("description") or "Market Holiday").strip()
                if not raw_date:
                    continue
                for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d"):
                    try:
                        parsed = datetime.datetime.strptime(raw_date, fmt).date()
                        holidays[parsed.strftime("%Y-%m-%d")] = desc
                        break
                    except ValueError:
                        continue
    except Exception:
        pass

    _LIVE_HOLIDAY_CACHE = holidays
    return holidays


def get_holiday_reason(date_obj: datetime.date, check_live: bool = True) -> Optional[str]:
    """
    Return the holiday reason if `date_obj` is a weekend or Indian stock market holiday,
    otherwise return None.
    """
    if date_obj.weekday() == 5:
        return "Weekend (Saturday)"
    if date_obj.weekday() == 6:
        return "Weekend (Sunday)"

    date_str = date_obj.strftime("%Y-%m-%d")

    if check_live:
        live = fetch_nse_holidays_live()
        if date_str in live:
            return live[date_str]

    if date_str in NSE_HOLIDAYS_2026:
        return NSE_HOLIDAYS_2026[date_str]

    if date_obj.year != 2026:
        mm_dd = date_obj.strftime("%m-%d")
        if mm_dd in FIXED_ANNUAL_HOLIDAYS:
            return FIXED_ANNUAL_HOLIDAYS[mm_dd]

    return None


def _parse_date_ist(date_str: Optional[str]) -> datetime.date:
    """Parse YYYY-MM-DD date string or return current date in Asia/Kolkata."""
    if date_str:
        return datetime.datetime.strptime(date_str.strip()[:10], "%Y-%m-%d").date()
    return datetime.datetime.now(ZoneInfo("Asia/Kolkata")).date()


def is_market_holiday(date_str: Optional[str] = None, check_live: bool = True) -> Tuple[bool, Optional[str]]:
    """
    Check whether the given date (or today IST) is a stock market holiday (weekend or NSE holiday).
    Returns (True, reason) or (False, None).
    """
    date_obj = _parse_date_ist(date_str)
    reason = get_holiday_reason(date_obj, check_live=check_live)
    return (reason is not None, reason)


def get_next_trading_day(date_str: Optional[str] = None, check_live: bool = True) -> datetime.date:
    """Find the next open NSE trading day strictly after the given date."""
    cur = _parse_date_ist(date_str)
    for _ in range(30):
        cur = cur + datetime.timedelta(days=1)
        if get_holiday_reason(cur, check_live=check_live) is None:
            return cur
    return cur


def format_market_holiday_message(date_str: Optional[str] = None, check_live: bool = True) -> str:
    """Build a user-friendly stock market holiday alert specifying when the market opens again."""
    date_obj = _parse_date_ist(date_str)
    reason = get_holiday_reason(date_obj, check_live=check_live) or "Exchange Holiday"
    next_open = get_next_trading_day(date_obj.strftime("%Y-%m-%d"), check_live=check_live)

    today_pretty = date_obj.strftime("%A, %d %b %Y")
    next_open_pretty = next_open.strftime("%A, %d %b %Y")

    return (
        f"🏛️ *STOCK MARKET HOLIDAY ALERT* 📅\n"
        f"───────────────────────────\n"
        f"Today (*{today_pretty}*) is a *stock market holiday* (*{reason}* — NSE/BSE Closed).\n\n"
        f"🔔 *Market Opens Again On:*\n"
        f"📅 *{next_open_pretty}* at *09:15 AM IST*\n\n"
        f"💰 Capital is 100% preserved. Predictions and live intraday tracking will resume when the market reopens! 🚀"
    )
