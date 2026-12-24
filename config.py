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

# Alias for backward compatibility across modules
DEFAULT_TECH_TICKERS = DEFAULT_INDIAN_TICKERS


# Database and Model Persistence Paths
DB_PATH = "market_data.db"
MODEL_PATH = "stock_model.pkl"
SCALER_PATH = "scaler.pkl"

# Prediction and Trade Parameters (User Strategy Rules)
MAX_STOCK_PRICE = 500.0         # Maximum stock price (strictly < Rs. 500)
INVESTMENT_PER_STOCK = 25000.0  # Assumed investment per stock (Rs. 25,000)
PROFIT_TARGET_INR = 1.0         # Floor target (+Rs. 1)
PRE_10AM_PROFIT_TARGET_INR = 10.0 # Floor pre-10:00 AM target (+Rs. 10)
STOP_LOSS_INR = 1.0             # Floor initial stop loss (-Rs. 1)
TRAILING_SL_PUSH_INR = 1.0      # Floor trailing SL push (+Rs. 1)
TRAILING_SL_STEP_INR = 1.0      # Floor trailing SL step (+Rs. 1)

# Adaptive percentage risk levels for < Rs. 500 stocks
PROFIT_TARGET_PCT = 0.008       # +0.8% target above buy price (min Rs. 1.00)
STOP_LOSS_PCT = 0.008           # -0.8% stop loss below buy price (min Rs. 1.00)
TRAILING_LOCK_PCT = 0.004       # Immediately lock +0.4% positive profit when target hits
TRAILING_STEP_PCT = 0.002       # Trail +0.2% SL for each +0.2% gain above target
PRE_10AM_PROFIT_TARGET_PCT = 0.025  # +2.5% early exit target before 10:00 AM (min Rs. 10)

DEFAULT_GAIN_TARGET_PCT = 1.5   # Minimum expected target gain % for model scoring
DEFAULT_STOP_LOSS_PCT = 0.8     # Fallback risk stop loss %
LOOKBACK_DAYS = 60              # Days of historical market data for indicator computation
TOP_N_PREDICTIONS = 2           # Number of top stocks to recommend daily (up to Top 2 picks)
MIN_AI_CONFIDENCE_THRESHOLD = 90.0  # Minimum AI confidence required (>=90%) to buy/recommend trades


def compute_trade_risk_levels(buy_price: float) -> dict:
    """
    Compute adaptive Target, Initial Stop Loss, and Trailing SL push/step for any Nifty 50 stock price.
    Locks positive profit immediately when target is achieved instead of a 0-profit breakeven trap.
    """
    if buy_price <= 0:
        return {
            "target_rupees": PROFIT_TARGET_INR,
            "stop_loss_rupees": STOP_LOSS_INR,
            "trailing_sl_push": TRAILING_SL_PUSH_INR,
            "trailing_sl_step": TRAILING_SL_STEP_INR,
            "pre_10am_target_rupees": PRE_10AM_PROFIT_TARGET_INR,
        }
    target_rs = max(PROFIT_TARGET_INR, round(buy_price * PROFIT_TARGET_PCT, 2))
    sl_rs = max(STOP_LOSS_INR, round(buy_price * STOP_LOSS_PCT, 2))
    lock_profit_rs = max(0.5 if buy_price < 150 else 0.0, round(buy_price * TRAILING_LOCK_PCT, 2))
    push_rs = round(sl_rs + lock_profit_rs, 2)
    step_rs = max(0.5, round(buy_price * TRAILING_STEP_PCT, 2))
    pre_10am_rs = max(PRE_10AM_PROFIT_TARGET_INR, round(buy_price * PRE_10AM_PROFIT_TARGET_PCT, 2))
    return {
        "target_rupees": target_rs,
        "stop_loss_rupees": sl_rs,
        "trailing_sl_push": push_rs,
        "trailing_sl_step": step_rs,
        "pre_10am_target_rupees": pre_10am_rs,
    }

