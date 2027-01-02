import sqlite3
import datetime
from typing import List, Dict, Any, Optional
from config import DB_PATH, SUPABASE_URL, SUPABASE_KEY, TOP_N_PREDICTIONS, MIN_AI_CONFIDENCE_THRESHOLD

# Optional Supabase import for cloud hosting
try:
    from supabase import create_client, Client
    HAS_SUPABASE_LIB = True
except ImportError:
    HAS_SUPABASE_LIB = False
    Client = Any

def get_supabase_client() -> Optional[Client]:
    """Return an authenticated Supabase client if configured."""
    if HAS_SUPABASE_LIB and SUPABASE_URL and SUPABASE_KEY:
        try:
            return create_client(SUPABASE_URL, SUPABASE_KEY)
        except Exception as e:
            print(f"Notice: Failed connecting to Supabase ({e}). Falling back to SQLite.")
            return None
    return None

def get_sqlite_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    """Initialize local SQLite tables if running in local mode."""
    sb = get_supabase_client()
    if sb:
        print("⚡ Connected to Supabase Cloud Database.")
        return

    # Fallback SQLite init
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                rank INTEGER NOT NULL,
                starting_price REAL NOT NULL,
                expected_gain_pct REAL NOT NULL,
                target_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                confidence_score REAL NOT NULL,
                signal_reasons TEXT,
                quantity INTEGER DEFAULT 0,
                invested_amount REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(date, ticker)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                starting_price REAL NOT NULL,
                close_price REAL NOT NULL,
                high_price REAL NOT NULL,
                low_price REAL NOT NULL,
                actual_gain_pct REAL NOT NULL,
                max_gain_pct REAL NOT NULL,
                status TEXT NOT NULL,
                quantity INTEGER DEFAULT 0,
                invested_amount REAL DEFAULT 0.0,
                exit_price REAL DEFAULT 0.0,
                exit_reason TEXT,
                exit_time TEXT,
                pnl_per_share REAL DEFAULT 0.0,
                total_pnl REAL DEFAULT 0.0,
                pnl_pct REAL DEFAULT 0.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(date, ticker)
            )
        ''')

        # Run safe migration checks for existing SQLite database
        cursor.execute("PRAGMA table_info(predictions)")
        pred_cols = [col[1] for col in cursor.fetchall()]
        if "quantity" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN quantity INTEGER DEFAULT 0")
        if "invested_amount" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN invested_amount REAL DEFAULT 0.0")
        if "selection_basis" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN selection_basis TEXT")
        if "news_impact" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN news_impact TEXT")
        if "entry_time" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN entry_time TEXT")
        if "day_open" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN day_open REAL DEFAULT 0.0")
        if "day_high" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN day_high REAL DEFAULT 0.0")
        if "day_low" not in pred_cols:
            cursor.execute("ALTER TABLE predictions ADD COLUMN day_low REAL DEFAULT 0.0")

        cursor.execute("PRAGMA table_info(outcomes)")
        out_cols = [col[1] for col in cursor.fetchall()]
        if "quantity" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN quantity INTEGER DEFAULT 0")
        if "invested_amount" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN invested_amount REAL DEFAULT 0.0")
        if "exit_price" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN exit_price REAL DEFAULT 0.0")
        if "exit_reason" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN exit_reason TEXT")
        if "exit_time" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN exit_time TEXT")
        if "pnl_per_share" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN pnl_per_share REAL DEFAULT 0.0")
        if "total_pnl" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN total_pnl REAL DEFAULT 0.0")
        if "pnl_pct" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN pnl_pct REAL DEFAULT 0.0")
        if "open_price" not in out_cols:
            cursor.execute("ALTER TABLE outcomes ADD COLUMN open_price REAL DEFAULT 0.0")
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_retraining_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                samples_count INTEGER NOT NULL,
                mae REAL,
                win_rate_pct REAL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS daily_sessions (
                date TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()

def set_daily_session_status(date_str: str, status: str, notes: str = "") -> None:
    """Record daily trading session state (e.g. AI_UNCONFIDENT, TRADING_ACTIVE, COMPLETED)."""
    sb = get_supabase_client()
    if sb:
        try:
            sb.table("daily_sessions").upsert({
                'date': date_str,
                'status': status,
                'notes': notes
            }).execute()
            print(f"☁️ Recorded session status '{status}' to Supabase for date {date_str}.")
            return
        except Exception as e:
            print(f"Notice: Supabase daily_sessions upsert failed ({e}). Falling back to SQLite.")

    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO daily_sessions (date, status, notes)
            VALUES (?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET status = excluded.status, notes = excluded.notes
        ''', (date_str, status, notes))
        conn.commit()

def get_daily_session_status(date_str: str) -> Optional[Dict[str, Any]]:
    """Retrieve daily trading session status for a given date."""
    sb = get_supabase_client()
    if sb:
        try:
            res = sb.table("daily_sessions").select("*").eq("date", date_str).execute()
            if res.data and len(res.data) > 0:
                return res.data[0]
        except Exception as e:
            print(f"Notice: Supabase daily_sessions query failed ({e}). Falling back to SQLite.")

    init_db()
    with get_sqlite_connection() as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM daily_sessions WHERE date = ?", (date_str,))
        row = cursor.fetchone()
        if row:
            return dict(row)
    return None

def save_predictions(date_str: str, predictions: List[Dict[str, Any]]) -> None:
    """Save top predicted tech stocks into Supabase or SQLite."""
    if not predictions:
        set_daily_session_status(date_str, "AI_UNCONFIDENT", f"Confidence threshold >{MIN_AI_CONFIDENCE_THRESHOLD:.0f}% not met for 2 stocks")
    else:
        set_daily_session_status(date_str, "TRADING_ACTIVE", f"{len(predictions)} stocks selected")

    sb = get_supabase_client()
    if sb:
        try:
            sb.table("predictions").delete().eq("date", date_str).execute()
            records = []
            for p in predictions:
                rec = {
                    'date': date_str,
                    'ticker': p['ticker'],
                    'rank': p['rank'],
                    'starting_price': float(p['starting_price']),
                    'expected_gain_pct': float(p['expected_gain_pct']),
                    'target_price': float(p['target_price']),
                    'stop_loss': float(p['stop_loss']),
                    'confidence_score': float(p['confidence_score']),
                    'signal_reasons': p.get('signal_reasons', ''),
                    'quantity': int(p.get('quantity', 0)),
                    'invested_amount': float(p.get('invested_amount', 0.0))
                }
                if p.get('selection_basis'):
                    rec['selection_basis'] = p['selection_basis']
                if p.get('news_impact'):
                    rec['news_impact'] = p['news_impact']
                if p.get('entry_time'):
                    rec['entry_time'] = p['entry_time']
                if p.get('day_open') is not None:
                    rec['day_open'] = float(p['day_open'])
                if p.get('day_high') is not None:
                    rec['day_high'] = float(p['day_high'])
                if p.get('day_low') is not None:
                    rec['day_low'] = float(p['day_low'])
                records.append(rec)
            if records:
                try:
                    sb.table("predictions").insert(records).execute()
                except Exception as inner_e:
                    # Retry with core schema columns in case custom columns don't exist yet on Supabase
                    print(f"Notice: Supabase insert with extended columns failed ({inner_e}). Retrying with base columns...")
                    base_records = []
                    for r in records:
                        base_records.append({
                            'date': r['date'],
                            'ticker': r['ticker'],
                            'rank': r['rank'],
                            'starting_price': r['starting_price'],
                            'expected_gain_pct': r['expected_gain_pct'],
                            'target_price': r['target_price'],
                            'stop_loss': r['stop_loss'],
                            'confidence_score': r['confidence_score'],
                            'signal_reasons': r.get('signal_reasons', '')
                        })
                    sb.table("predictions").insert(base_records).execute()
            print(f"☁️ Saved {len(records)} predictions to Supabase for date {date_str}.")
            return
        except Exception as e:
            print(f"Error saving predictions to Supabase ({e}). Falling back to SQLite.")

    # SQLite Fallback
    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM predictions WHERE date = ?", (date_str,))
        for p in predictions:
            cursor.execute('''
                INSERT INTO predictions 
                (date, ticker, rank, starting_price, expected_gain_pct, target_price, stop_loss, confidence_score, signal_reasons, quantity, invested_amount, selection_basis, news_impact, entry_time, day_open, day_high, day_low)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                date_str,
                p['ticker'],
                p['rank'],
                p['starting_price'],
                p['expected_gain_pct'],
                p['target_price'],
                p['stop_loss'],
                p['confidence_score'],
                p.get('signal_reasons', ''),
                p.get('quantity', 0),
                p.get('invested_amount', 0.0),
                p.get('selection_basis', ''),
                p.get('news_impact', ''),
                p.get('entry_time', ''),
                float(p.get('day_open') or p['starting_price']),
                float(p.get('day_high') or p['starting_price']),
                float(p.get('day_low') or p['starting_price'])
            ))
        conn.commit()

def get_predictions_by_date(date_str: str) -> List[Dict[str, Any]]:
    """Retrieve predictions stored for a given date."""
    sb = get_supabase_client()
    if sb:
        try:
            res = sb.table("predictions").select("*").eq("date", date_str).order("rank", desc=False).limit(TOP_N_PREDICTIONS).execute()
            if res.data:
                return res.data
        except Exception as e:
            print(f"Error fetching predictions from Supabase ({e}). Falling back to SQLite.")

    # SQLite Fallback
    init_db()
    with get_sqlite_connection() as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM predictions WHERE date = ? ORDER BY rank ASC LIMIT ?", (date_str, TOP_N_PREDICTIONS))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def update_prediction_executed_entry(
    date_str: str,
    ticker: str,
    entry_price: float,
    entry_time: str,
    target_price: float,
    stop_loss: float,
    quantity: int,
    invested_amount: float,
    signal_reasons: Optional[str] = None,
) -> None:
    """Update stored prediction row with actual candle-confirmed buy price, time, and bracket levels."""
    sb = get_supabase_client()
    if sb:
        try:
            payload: Dict[str, Any] = {
                'starting_price': float(entry_price),
                'target_price': float(target_price),
                'stop_loss': float(stop_loss),
                'quantity': int(quantity),
                'invested_amount': float(invested_amount),
                'entry_time': str(entry_time),
            }
            if signal_reasons:
                payload['signal_reasons'] = signal_reasons
            sb.table("predictions").update(payload).eq("date", date_str).eq("ticker", ticker).execute()
            return
        except Exception as e:
            print(f"Notice: Supabase prediction entry update failed ({e}). Falling back to SQLite.")

    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        if signal_reasons:
            cursor.execute('''
                UPDATE predictions
                SET starting_price = ?, target_price = ?, stop_loss = ?, quantity = ?, invested_amount = ?, entry_time = ?, signal_reasons = ?
                WHERE date = ? AND ticker = ?
            ''', (
                float(entry_price), float(target_price), float(stop_loss),
                int(quantity), float(invested_amount), str(entry_time), signal_reasons,
                date_str, ticker
            ))
        else:
            cursor.execute('''
                UPDATE predictions
                SET starting_price = ?, target_price = ?, stop_loss = ?, quantity = ?, invested_amount = ?, entry_time = ?
                WHERE date = ? AND ticker = ?
            ''', (
                float(entry_price), float(target_price), float(stop_loss),
                int(quantity), float(invested_amount), str(entry_time),
                date_str, ticker
            ))
        conn.commit()

def get_latest_predictions() -> List[Dict[str, Any]]:
    """Retrieve the most recent predictions recorded in database."""
    sb = get_supabase_client()
    if sb:
        try:
            res = sb.table("predictions").select("date").order("date", desc=True).limit(1).execute()
            if res.data and len(res.data) > 0:
                latest_date = res.data[0]['date']
                return get_predictions_by_date(latest_date)
        except Exception as e:
            print(f"Error fetching latest predictions date from Supabase ({e}).")

    init_db()
    with get_sqlite_connection() as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT date FROM predictions ORDER BY date DESC LIMIT 1")
        row = cursor.fetchone()
        if row:
            return get_predictions_by_date(row['date'])
    return []

def save_outcomes(date_str: str, outcomes: List[Dict[str, Any]]) -> None:
    """Save post-close market actual outcomes."""
    sb = get_supabase_client()
    if sb:
        try:
            sb.table("outcomes").delete().eq("date", date_str).execute()
            records = []
            for o in outcomes:
                records.append({
                    'date': date_str,
                    'ticker': o['ticker'],
                    'starting_price': float(o['starting_price']),
                    'close_price': float(o['close_price']),
                    'high_price': float(o['high_price']),
                    'low_price': float(o['low_price']),
                    'actual_gain_pct': float(o['actual_gain_pct']),
                    'max_gain_pct': float(o['max_gain_pct']),
                    'status': o['status'],
                    'quantity': int(o.get('quantity', 0)),
                    'invested_amount': float(o.get('invested_amount', 0.0)),
                    'exit_price': float(o.get('exit_price', o['close_price'])),
                    'exit_reason': o.get('exit_reason', 'MARKET_CLOSE'),
                    'exit_time': o.get('exit_time', '15:30'),
                    'pnl_per_share': float(o.get('pnl_per_share', 0.0)),
                    'total_pnl': float(o.get('total_pnl', 0.0)),
                    'pnl_pct': float(o.get('pnl_pct', 0.0)),
                    'open_price': float(o.get('open_price') or o['starting_price'])
                })
            if records:
                try:
                    sb.table("outcomes").insert(records).execute()
                except Exception as inner_e:
                    print(f"Notice: Supabase outcomes insert with extended columns failed ({inner_e}). Retrying with core columns...")
                    core_records = []
                    for r in records:
                        core_records.append({
                            'date': r['date'],
                            'ticker': r['ticker'],
                            'starting_price': r['starting_price'],
                            'close_price': r['close_price'],
                            'high_price': r['high_price'],
                            'low_price': r['low_price'],
                            'actual_gain_pct': r['actual_gain_pct'],
                            'max_gain_pct': r['max_gain_pct'],
                            'status': r['status']
                        })
                    sb.table("outcomes").insert(core_records).execute()
            print(f"☁️ Saved {len(records)} outcomes to Supabase for date {date_str}.")
            return
        except Exception as e:
            print(f"Error saving outcomes to Supabase ({e}). Falling back to SQLite.")

    # SQLite Fallback
    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM outcomes WHERE date = ?", (date_str,))
        for o in outcomes:
            cursor.execute('''
                INSERT INTO outcomes 
                (date, ticker, starting_price, close_price, high_price, low_price, actual_gain_pct, max_gain_pct, status,
                 quantity, invested_amount, exit_price, exit_reason, exit_time, pnl_per_share, total_pnl, pnl_pct, open_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                date_str,
                o['ticker'],
                o['starting_price'],
                o['close_price'],
                o['high_price'],
                o['low_price'],
                o['actual_gain_pct'],
                o['max_gain_pct'],
                o['status'],
                o.get('quantity', 0),
                o.get('invested_amount', 0.0),
                o.get('exit_price', o['close_price']),
                o.get('exit_reason', 'MARKET_CLOSE'),
                o.get('exit_time', '15:30'),
                o.get('pnl_per_share', 0.0),
                o.get('total_pnl', 0.0),
                o.get('pnl_pct', 0.0),
                float(o.get('open_price') or o['starting_price'])
            ))
        conn.commit()


def get_outcomes_by_date(date_str: str) -> List[Dict[str, Any]]:
    """Retrieve actual outcomes recorded for a given date."""
    sb = get_supabase_client()
    if sb:
        try:
            res = sb.table("outcomes").select("*").eq("date", date_str).execute()
            if res.data:
                return res.data
        except Exception as e:
            print(f"Error fetching outcomes from Supabase ({e}). Falling back to SQLite.")

    # SQLite Fallback
    init_db()
    with get_sqlite_connection() as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM outcomes WHERE date = ?", (date_str,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def update_prediction_executed_entry(
    date_str: str,
    ticker: str,
    entry_price: float,
    entry_time: str,
    target_price: float,
    stop_loss: float,
    quantity: int,
    invested_amount: float,
    signal_reasons: Optional[str] = None,
) -> None:
    """Update stored prediction row with actual candle-confirmed buy price, time, and bracket levels."""
    sb = get_supabase_client()
    if sb:
        try:
            payload: Dict[str, Any] = {
                'starting_price': float(entry_price),
                'target_price': float(target_price),
                'stop_loss': float(stop_loss),
                'quantity': int(quantity),
                'invested_amount': float(invested_amount),
                'entry_time': str(entry_time),
            }
            if signal_reasons:
                payload['signal_reasons'] = signal_reasons
            sb.table("predictions").update(payload).eq("date", date_str).eq("ticker", ticker).execute()
            return
        except Exception as e:
            print(f"Notice: Supabase prediction entry update failed ({e}). Falling back to SQLite.")

    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        if signal_reasons:
            cursor.execute('''
                UPDATE predictions
                SET starting_price = ?, target_price = ?, stop_loss = ?, quantity = ?, invested_amount = ?, entry_time = ?, signal_reasons = ?
                WHERE date = ? AND ticker = ?
            ''', (
                float(entry_price), float(target_price), float(stop_loss),
                int(quantity), float(invested_amount), str(entry_time), signal_reasons,
                date_str, ticker
            ))
        else:
            cursor.execute('''
                UPDATE predictions
                SET starting_price = ?, target_price = ?, stop_loss = ?, quantity = ?, invested_amount = ?, entry_time = ?
                WHERE date = ? AND ticker = ?
            ''', (
                float(entry_price), float(target_price), float(stop_loss),
                int(quantity), float(invested_amount), str(entry_time),
                date_str, ticker
            ))
        conn.commit()

def log_retraining(date_str: str, samples_count: int, mae: float, win_rate_pct: float, notes: str = "") -> None:
    """Log retraining metrics into audit table."""
    sb = get_supabase_client()
    if sb:
        try:
            record = {
                'date': date_str,
                'samples_count': samples_count,
                'mae': float(mae),
                'win_rate_pct': float(win_rate_pct),
                'notes': notes
            }
            sb.table("model_retraining_log").insert(record).execute()
            print(f"☁️ Logged retraining performance to Supabase for date {date_str}.")
            return
        except Exception as e:
            print(f"Error logging retraining to Supabase ({e}). Falling back to SQLite.")

    # SQLite Fallback
    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO model_retraining_log (date, samples_count, mae, win_rate_pct, notes)
            VALUES (?, ?, ?, ?, ?)
        ''', (date_str, samples_count, mae, win_rate_pct, notes))
        conn.commit()

def get_all_matched_records() -> List[Dict[str, Any]]:
    """Get paired prediction and outcome history for retraining evaluations."""
    sb = get_supabase_client()
    if sb:
        try:
            preds = sb.table("predictions").select("date, ticker, starting_price, expected_gain_pct, confidence_score").execute().data or []
            outs = sb.table("outcomes").select("date, ticker, close_price, high_price, low_price, actual_gain_pct, status").execute().data or []
            
            out_dict = {(o['date'], o['ticker']): o for o in outs}
            matched = []
            for p in preds:
                key = (p['date'], p['ticker'])
                if key in out_dict:
                    o = out_dict[key]
                    combined = {**p, **o}
                    matched.append(combined)
            return sorted(matched, key=lambda x: x['date'])
        except Exception as e:
            print(f"Error fetching matched records from Supabase ({e}). Falling back to SQLite.")

    # SQLite Fallback
    init_db()
    with get_sqlite_connection() as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('''
            SELECT p.date, p.ticker, p.starting_price, p.expected_gain_pct, p.confidence_score,
                   o.close_price, o.high_price, o.low_price, o.actual_gain_pct, o.status
            FROM predictions p
            INNER JOIN outcomes o ON p.date = o.date AND p.ticker = o.ticker
            ORDER BY p.date ASC
        ''')
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def update_prediction_executed_entry(
    date_str: str,
    ticker: str,
    entry_price: float,
    entry_time: str,
    target_price: float,
    stop_loss: float,
    quantity: int,
    invested_amount: float,
    signal_reasons: Optional[str] = None,
) -> None:
    """Update stored prediction row with actual candle-confirmed buy price, time, and bracket levels."""
    sb = get_supabase_client()
    if sb:
        try:
            payload: Dict[str, Any] = {
                'starting_price': float(entry_price),
                'target_price': float(target_price),
                'stop_loss': float(stop_loss),
                'quantity': int(quantity),
                'invested_amount': float(invested_amount),
                'entry_time': str(entry_time),
            }
            if signal_reasons:
                payload['signal_reasons'] = signal_reasons
            sb.table("predictions").update(payload).eq("date", date_str).eq("ticker", ticker).execute()
            return
        except Exception as e:
            print(f"Notice: Supabase prediction entry update failed ({e}). Falling back to SQLite.")

    init_db()
    with get_sqlite_connection() as conn:
        cursor = conn.cursor()
        if signal_reasons:
            cursor.execute('''
                UPDATE predictions
                SET starting_price = ?, target_price = ?, stop_loss = ?, quantity = ?, invested_amount = ?, entry_time = ?, signal_reasons = ?
                WHERE date = ? AND ticker = ?
            ''', (
                float(entry_price), float(target_price), float(stop_loss),
                int(quantity), float(invested_amount), str(entry_time), signal_reasons,
                date_str, ticker
            ))
        else:
            cursor.execute('''
                UPDATE predictions
                SET starting_price = ?, target_price = ?, stop_loss = ?, quantity = ?, invested_amount = ?, entry_time = ?
                WHERE date = ? AND ticker = ?
            ''', (
                float(entry_price), float(target_price), float(stop_loss),
                int(quantity), float(invested_amount), str(entry_time),
                date_str, ticker
            ))
        conn.commit()
