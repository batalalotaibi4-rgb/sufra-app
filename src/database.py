"""
database.py
قاعدة بيانات SQLite: تحفظ المطاعم، المحادثات (الذاكرة)، المفضلة، التقييمات، وسجل البحث.
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from . import config
from .errors import DatabaseUnavailableError

SCHEMA = """
CREATE TABLE IF NOT EXISTS restaurants (
    restaurant_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL, category TEXT, price_level REAL, price_label TEXT,
    rating REAL, rating_scale INTEGER, likes REAL, address TEXT, lat REAL, lng REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT
);
CREATE TABLE IF NOT EXISTS favorites (
    session_id TEXT NOT NULL, restaurant_id INTEGER NOT NULL, created_at TEXT,
    PRIMARY KEY (session_id, restaurant_id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT, restaurant_id INTEGER, liked INTEGER, created_at TEXT
);
CREATE TABLE IF NOT EXISTS search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT, query TEXT, n_results INTEGER, latency_ms INTEGER,
    status TEXT, created_at TEXT
);
"""

RESTAURANT_COLS = ["restaurant_id", "name", "category", "price_level", "price_label",
                   "rating", "rating_scale", "likes", "address", "lat", "lng"]


def _now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path=None):
    """يفتح اتصال ويقفله، ويحوّل أي خطأ SQLite إلى DatabaseUnavailableError."""
    db_path = db_path or config.DB_PATH
    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        raise DatabaseUnavailableError(str(exc)) from exc
    finally:
        if conn is not None:
            conn.close()


def init_db(db_path=None):
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


def load_restaurants(df: pd.DataFrame, db_path=None):
    """يحفظ جدول المطاعم النظيف (يمسح القديم ويكتب الجديد)."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM restaurants")
        df[RESTAURANT_COLS].to_sql("restaurants", conn, if_exists="append", index=False)


def count_restaurants(db_path=None) -> int:
    with get_connection(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]


def get_restaurants(ids, db_path=None) -> dict:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    with get_connection(db_path) as conn:
        rows = conn.execute(f"SELECT * FROM restaurants WHERE restaurant_id IN ({marks})",
                            list(ids)).fetchall()
    return {row["restaurant_id"]: dict(row) for row in rows}


# ---------- الذاكرة (Conversation History) ----------
def add_message(session_id, role, content, db_path=None):
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO messages (session_id, role, content, created_at) VALUES (?,?,?,?)",
                     (session_id, role, content, _now()))


def get_history(session_id, limit=config.HISTORY_MESSAGES, db_path=None):
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT role, content FROM messages WHERE session_id=? "
                            "ORDER BY id DESC LIMIT ?", (session_id, limit)).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_history(session_id, db_path=None):
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))


# ---------- المفضلة والتقييم ----------
def add_favorite(session_id, restaurant_id, db_path=None):
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR IGNORE INTO favorites VALUES (?,?,?)",
                     (session_id, int(restaurant_id), _now()))


def list_favorites(session_id, db_path=None):
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT r.* FROM favorites f JOIN restaurants r "
                            "ON r.restaurant_id=f.restaurant_id WHERE f.session_id=? "
                            "ORDER BY f.created_at DESC", (session_id,)).fetchall()
    return [dict(r) for r in rows]


def add_feedback(session_id, restaurant_id, liked: bool, db_path=None):
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO feedback (session_id, restaurant_id, liked, created_at) "
                     "VALUES (?,?,?,?)", (session_id, int(restaurant_id), int(liked), _now()))


# ---------- سجل البحث (نستخدمه في النتائج) ----------
def log_search(session_id, query, n_results, latency_ms, status, db_path=None):
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO search_log (session_id, query, n_results, latency_ms, status, "
                     "created_at) VALUES (?,?,?,?,?,?)",
                     (session_id, query, n_results, int(latency_ms), status, _now()))


def search_stats(db_path=None) -> dict:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) n, AVG(latency_ms) avg_ms, "
                           "SUM(status='ok') ok FROM search_log").fetchone()
    return {"searches": row["n"] or 0, "avg_latency_ms": round(row["avg_ms"] or 0),
            "successful": row["ok"] or 0}
