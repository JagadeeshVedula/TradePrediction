import os
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()

# Telegram Settings
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Google Gemini AI Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Supabase Cloud Settings
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
SUPABASE_BUCKET = os.getenv("SUPABASE_BUCKET", "ml-models")

# Default Universe: Broad Liquid NSE Stocks (covering all verified stocks < Rs. 500 + Nifty 50)
NIFTY_50_TICKERS = [
    "ADANIENT.NS",    # Adani Enterprises
    "ADANIPORTS.NS",  # Adani Ports & SEZ
    "APOLLOHOSP.NS",  # Apollo Hospitals
    "ASIANPAINT.NS",  # Asian Paints
    "AXISBANK.NS",    # Axis Bank
    "BAJAJ-AUTO.NS",  # Bajaj Auto
    "BAJFINANCE.NS",  # Bajaj Finance
    "BAJAJFINSV.NS",  # Bajaj Finserv
    "BEL.NS",         # Bharat Electronics
    "BHARTIARTL.NS",  # Bharti Airtel
    "BPCL.NS",        # Bharat Petroleum
    "CIPLA.NS",       # Cipla
    "COALINDIA.NS",   # Coal India
    "DRREDDY.NS",     # Dr. Reddy's Laboratories
    "EICHERMOT.NS",   # Eicher Motors
    "ETERNAL.NS",     # Eternal Ltd (Zomato)
    "GRASIM.NS",      # Grasim Industries
    "HCLTECH.NS",     # HCL Technologies
    "HDFCBANK.NS",    # HDFC Bank
    "HDFCLIFE.NS",    # HDFC Life Insurance
    "HEROMOTOCO.NS",  # Hero MotoCorp
    "HINDALCO.NS",    # Hindalco Industries
    "HINDUNILVR.NS",  # Hindustan Unilever
    "ICICIBANK.NS",   # ICICI Bank
    "INDUSINDBK.NS",  # IndusInd Bank
    "INFY.NS",        # Infosys
    "ITC.NS",         # ITC Limited
    "JIOFIN.NS",      # Jio Financial Services
    "JSWSTEEL.NS",    # JSW Steel
    "KOTAKBANK.NS",   # Kotak Mahindra Bank
    "LT.NS",          # Larsen & Toubro
    "M&M.NS",         # Mahindra & Mahindra
    "MARUTI.NS",      # Maruti Suzuki
    "NESTLEIND.NS",   # Nestle India
    "NTPC.NS",        # NTPC Limited
    "ONGC.NS",        # Oil & Natural Gas Corp
    "POWERGRID.NS",   # Power Grid Corp
    "RELIANCE.NS",    # Reliance Industries
    "SBILIFE.NS",     # SBI Life Insurance
    "SHRIRAMFIN.NS",  # Shriram Finance
    "SBIN.NS",        # State Bank of India
    "SUNPHARMA.NS",   # Sun Pharmaceutical
    "TCS.NS",         # Tata Consultancy Services
    "TMPV.NS",        # Tata Motors Passenger Vehicles
    "TATASTEEL.NS",   # Tata Steel
    "TECHM.NS",       # Tech Mahindra
    "TITAN.NS",       # Titan Company
    "TRENT.NS",       # Trent Limited
    "ULTRACEMCO.NS",  # UltraTech Cement
    "WIPRO.NS",       # Wipro
]

# Comprehensive Liquid NSE Sub-Rs. 500 Universe (PSUs, Banks, Metals, Energy, Infra, Midcaps)
SUB_500_NSE_TICKERS = [
    "ASHOKLEY.NS", "BANDHANBNK.NS", "BANKBARODA.NS", "BEL.NS", "BHEL.NS",
    "BIOCON.NS", "BPCL.NS", "BSOFT.NS", "CANBK.NS", "CASTROLIND.NS",
    "CENTRALBK.NS", "CESC.NS", "COALINDIA.NS", "CONCOR.NS", "CROMPTON.NS",
    "DABUR.NS", "DELHIVERY.NS", "DEVYANI.NS", "ENGINERSIN.NS", "ETERNAL.NS",
    "EXIDEIND.NS", "FEDERALBNK.NS", "GAIL.NS", "GMRAIRPORT.NS", "HFCL.NS",
    "HINDCOPPER.NS", "HINDPETRO.NS", "HUDCO.NS", "IDBI.NS", "IDEA.NS",
    "IDFCFIRSTB.NS", "IEX.NS", "IGL.NS", "INDUSTOWER.NS", "IOB.NS",
    "IOC.NS", "IRB.NS", "IRCON.NS", "IREDA.NS", "IRFC.NS",
    "ITC.NS", "JIOFIN.NS", "JUBLFOOD.NS", "LTF.NS", "MAHABANK.NS",
    "MANAPPURAM.NS", "MIDHANI.NS", "MOTHERSON.NS", "MRPL.NS", "NATIONALUM.NS",
    "NBCC.NS", "NCC.NS", "NHPC.NS", "NMDC.NS", "NTPC.NS",
    "NYKAA.NS", "OIL.NS", "ONGC.NS", "PETRONET.NS", "PFC.NS",
    "PNB.NS", "POWERGRID.NS", "RBLBANK.NS", "RECLTD.NS", "RPOWER.NS",
    "RVNL.NS", "SAIL.NS", "SJVN.NS", "SUZLON.NS", "SWIGGY.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "TMPV.NS", "TRIDENT.NS", "UCOBANK.NS",
    "UNIONBANK.NS", "VEDL.NS", "WIPRO.NS", "YESBANK.NS", "ZEEL.NS",
]

DEFAULT_INDIAN_TICKERS = list(dict.fromkeys(SUB_500_NSE_TICKERS + NIFTY_50_TICKERS))

# Sector mapping for portfolio diversification (prevent correlated Top-2 sector double-bets)
TICKER_SECTOR_MAP = {
    # Banking & Financial Services
    "AXISBANK.NS": "BANKING", "BANDHANBNK.NS": "BANKING", "BANKBARODA.NS": "PSU_BANK",
    "CANBK.NS": "PSU_BANK", "CENTRALBK.NS": "PSU_BANK", "FEDERALBNK.NS": "BANKING",
    "HDFCBANK.NS": "BANKING", "ICICIBANK.NS": "BANKING", "IDBI.NS": "PSU_BANK",
    "IDFCFIRSTB.NS": "BANKING", "INDUSINDBK.NS": "BANKING", "IOB.NS": "PSU_BANK",
    "KOTAKBANK.NS": "BANKING", "MAHABANK.NS": "PSU_BANK", "PNB.NS": "PSU_BANK",
    "RBLBANK.NS": "BANKING", "SBIN.NS": "PSU_BANK", "UCOBANK.NS": "PSU_BANK",
    "UNIONBANK.NS": "PSU_BANK", "YESBANK.NS": "BANKING",
    "BAJFINANCE.NS": "NBFC", "BAJAJFINSV.NS": "NBFC", "HDFCLIFE.NS": "INSURANCE",
    "HUDCO.NS": "PSU_NBFC", "IREDA.NS": "PSU_NBFC", "IRFC.NS": "PSU_NBFC",
    "JIOFIN.NS": "NBFC", "LTF.NS": "NBFC", "MANAPPURAM.NS": "NBFC",
    "PFC.NS": "PSU_NBFC", "RECLTD.NS": "PSU_NBFC", "SBILIFE.NS": "INSURANCE",
    "SHRIRAMFIN.NS": "NBFC",
    # Metals & Mining
    "COALINDIA.NS": "METALS_MINING", "HINDALCO.NS": "METALS_MINING",
    "HINDCOPPER.NS": "METALS_MINING", "JSWSTEEL.NS": "METALS_MINING",
    "MIDHANI.NS": "METALS_MINING", "NATIONALUM.NS": "METALS_MINING",
    "NMDC.NS": "METALS_MINING", "SAIL.NS": "METALS_MINING",
    "TATASTEEL.NS": "METALS_MINING", "VEDL.NS": "METALS_MINING",
    # Oil, Gas & Power / Utilities
    "BPCL.NS": "ENERGY_OIL", "CASTROLIND.NS": "ENERGY_OIL", "GAIL.NS": "ENERGY_OIL",
    "HINDPETRO.NS": "ENERGY_OIL", "IGL.NS": "ENERGY_OIL", "IOC.NS": "ENERGY_OIL",
    "MRPL.NS": "ENERGY_OIL", "OIL.NS": "ENERGY_OIL", "ONGC.NS": "ENERGY_OIL",
    "PETRONET.NS": "ENERGY_OIL", "RELIANCE.NS": "ENERGY_OIL",
    "CESC.NS": "POWER", "NHPC.NS": "POWER", "NTPC.NS": "POWER",
    "POWERGRID.NS": "POWER", "RPOWER.NS": "POWER", "SJVN.NS": "POWER",
    "SUZLON.NS": "POWER", "TATAPOWER.NS": "POWER",
    # Defence, Rail, Infra & Capital Goods
    "ADANIPORTS.NS": "INFRA", "BEL.NS": "DEFENCE", "BHEL.NS": "CAPITAL_GOODS",
    "CONCOR.NS": "LOGISTICS", "CROMPTON.NS": "CONSUMER_DURABLES", "DELHIVERY.NS": "LOGISTICS",
    "ENGINERSIN.NS": "INFRA", "GMRAIRPORT.NS": "INFRA", "IRB.NS": "INFRA",
    "IRCON.NS": "RAILWAYS", "LT.NS": "INFRA", "NBCC.NS": "INFRA",
    "NCC.NS": "INFRA", "RVNL.NS": "RAILWAYS",
    # IT, Telecom & New-Age Tech
    "BSOFT.NS": "IT", "ETERNAL.NS": "CONSUMER_TECH", "HCLTECH.NS": "IT",
    "HFCL.NS": "TELECOM", "IDEA.NS": "TELECOM", "IEX.NS": "EXCHANGE",
    "INDUSTOWER.NS": "TELECOM", "INFY.NS": "IT", "NYKAA.NS": "CONSUMER_TECH",
    "SWIGGY.NS": "CONSUMER_TECH", "TCS.NS": "IT", "TECHM.NS": "IT", "WIPRO.NS": "IT",
    "BHARTIARTL.NS": "TELECOM", "ZEEL.NS": "MEDIA",
    # Auto & Auto Ancillary
    "ASHOKLEY.NS": "AUTO", "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO",
    "EXIDEIND.NS": "AUTO", "HEROMOTOCO.NS": "AUTO", "M&M.NS": "AUTO",
    "MARUTI.NS": "AUTO", "MOTHERSON.NS": "AUTO", "TMPV.NS": "AUTO",
    # FMCG, Retail & Pharma
    "ASIANPAINT.NS": "CONSUMER", "APOLLOHOSP.NS": "PHARMA_HEALTH", "CIPLA.NS": "PHARMA_HEALTH",
    "BIOCON.NS": "PHARMA_HEALTH", "DABUR.NS": "FMCG", "DEVYANI.NS": "CONSUMER",
    "DRREDDY.NS": "PHARMA_HEALTH", "GRASIM.NS": "MATERIALS", "HINDUNILVR.NS": "FMCG",
    "ITC.NS": "FMCG", "JUBLFOOD.NS": "CONSUMER", "NESTLEIND.NS": "FMCG",
    "SUNPHARMA.NS": "PHARMA_HEALTH", "TITAN.NS": "CONSUMER", "TRENT.NS": "CONSUMER",
    "TRIDENT.NS": "TEXTILES", "ULTRACEMCO.NS": "MATERIALS", "ADANIENT.NS": "CONGLOMERATE",
}

def get_ticker_sector(ticker: str) -> str:
    """Return normalized sector tag for diversification checks."""
    return TICKER_SECTOR_MAP.get(ticker.strip().upper(), ticker.strip().upper())

# Alias for backward compatibility across modules
DEFAULT_TECH_TICKERS = DEFAULT_INDIAN_TICKERS


# Database and Model Persistence Paths
DB_PATH = "market_data.db"
MODEL_PATH = "stock_model.pkl"
SCALER_PATH = "scaler.pkl"

# Prediction and Trade Parameters (Hardened User Strategy Rules)
MAX_STOCK_PRICE = 500.0             # Maximum stock price (strictly < Rs. 500)
INVESTMENT_PER_STOCK = 25000.0      # Assumed investment per stock (Rs. 25,000)
PROFIT_TARGET_INR = 1.0             # Floor target (+Rs. 1)
PRE_10AM_PROFIT_TARGET_INR = 10.0   # Floor pre-10:00 AM target (+Rs. 10)
STOP_LOSS_INR = 1.0                 # Floor initial stop loss (-Rs. 1)
TRAILING_SL_PUSH_INR = 1.0          # Floor trailing SL push (+Rs. 1)
TRAILING_SL_STEP_INR = 1.0          # Floor trailing SL step (+Rs. 1)

# Hardened adaptive percentage risk levels (positive 1.57:1 initial R:R & fee coverage)
PROFIT_TARGET_PCT = 0.011           # +1.1% target above buy price (min Rs. 1.00)
STOP_LOSS_PCT = 0.007               # -0.7% initial stop loss below buy price (min Rs. 1.00)
TRAILING_LOCK_PCT = 0.006           # Immediately lock +0.6% profit when target hits (covers fees cleanly)
TRAILING_STEP_PCT = 0.003           # Trail +0.3% SL per +0.3% gain above target (avoids 1m noise wicks)
PRE_10AM_PROFIT_TARGET_PCT = 0.025  # +2.5% early exit target before 10:00 AM (min Rs. 10)
PRE_10AM_DISASTER_STOP_PCT = 0.015  # -1.5% emergency stop loss before 10:00 AM against opening crashes

# Transaction Costs & Execution Hardening
ESTIMATED_ROUNDTRIP_COST_PCT = 0.0012  # ~0.12% NSE intraday STT + brokerage + txn/SEBI/stamp/GST + slippage
MIN_DAILY_TURNOVER_CR = 10.0           # Minimum 20-day avg traded value (Rs. 10 Cr/day) to avoid illiquid spreads
ENTRY_CUTOFF_TIME_IST = "13:45"        # Block fresh intraday entries late in the session
MAX_PICKS_PER_SECTOR = 1               # Maximum 1 stock per sector to avoid correlated double exposure

DEFAULT_GAIN_TARGET_PCT = 1.5       # Minimum expected target gain % for model scoring
DEFAULT_STOP_LOSS_PCT = 0.7         # Fallback risk stop loss %
LOOKBACK_DAYS = 60                  # Days of historical market data for indicator computation
TOP_N_PREDICTIONS = 2               # Number of top stocks to recommend daily (up to Top 2 picks)
MIN_AI_CONFIDENCE_THRESHOLD = 90.0  # Minimum AI confidence required (>=90%) to buy/recommend trades


def estimate_trade_charges(entry_price: float, exit_price: float, quantity: int) -> float:
    """
    Estimate realistic round-trip NSE intraday charges (STT + brokerage + exchange/SEBI/stamp/GST + slippage).
    """
    if entry_price <= 0 or exit_price <= 0 or quantity <= 0:
        return 0.0
    turnover = (entry_price + exit_price) * quantity
    # Intraday charges are ~0.06% of total turnover (= ~0.12% of invested capital)
    return round(turnover * (ESTIMATED_ROUNDTRIP_COST_PCT / 2.0), 2)


def compute_trade_risk_levels(buy_price: float, atr_pct: float = None) -> dict:
    """
    Compute adaptive Target, Initial Stop Loss, Pre-10AM Disaster SL, and Trailing SL push/step
    for stocks under Rs. 500, optionally scaled by the stock's 14-day ATR%.
    Maintains positive payoff asymmetry and locks meaningful profit above fees when target is hit.
    """
    if buy_price <= 0:
        return {
            "target_rupees": PROFIT_TARGET_INR,
            "stop_loss_rupees": STOP_LOSS_INR,
            "trailing_sl_push": TRAILING_SL_PUSH_INR,
            "trailing_sl_step": TRAILING_SL_STEP_INR,
            "pre_10am_target_rupees": PRE_10AM_PROFIT_TARGET_INR,
            "pre_10am_disaster_sl_rupees": round(STOP_LOSS_INR * 1.5, 2),
        }

    # Normalize ATR scaling cleanly inside [0.85, 1.35] around a 1.8% NSE intraday baseline
    vol_scale = 1.0
    if atr_pct is not None and atr_pct > 0:
        vol_scale = min(1.35, max(0.85, float(atr_pct) / 1.8))

    target_rs = max(PROFIT_TARGET_INR, round(buy_price * PROFIT_TARGET_PCT * vol_scale, 2))
    sl_rs = max(STOP_LOSS_INR, round(buy_price * STOP_LOSS_PCT * vol_scale, 2))
    # Guarantee positive Target >= 1.3x SL even when floors interact
    if target_rs < sl_rs * 1.3:
        target_rs = round(sl_rs * 1.3, 2)

    lock_profit_rs = max(
        0.5 if buy_price < 150 else 0.0,
        round(buy_price * TRAILING_LOCK_PCT * vol_scale, 2),
    )
    push_rs = round(sl_rs + lock_profit_rs, 2)
    step_rs = max(0.5, round(buy_price * TRAILING_STEP_PCT * vol_scale, 2))
    pre_10am_rs = max(PRE_10AM_PROFIT_TARGET_INR, round(buy_price * PRE_10AM_PROFIT_TARGET_PCT, 2))
    pre_10am_disaster_rs = max(
        round(sl_rs * 1.5, 2),
        round(buy_price * PRE_10AM_DISASTER_STOP_PCT * vol_scale, 2),
    )
    return {
        "target_rupees": target_rs,
        "stop_loss_rupees": sl_rs,
        "trailing_sl_push": push_rs,
        "trailing_sl_step": step_rs,
        "pre_10am_target_rupees": pre_10am_rs,
        "pre_10am_disaster_sl_rupees": pre_10am_disaster_rs,
    }

