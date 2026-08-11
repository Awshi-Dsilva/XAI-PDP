# database.py
# SQLite database for storing prediction history permanently
import sqlite3
from datetime import datetime

DB_PATH = "xai_pdp.db"


def init_db():
    """Creates the predictions table if it does not already exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp     TEXT NOT NULL,
            input_type    TEXT NOT NULL,
            input_text    TEXT NOT NULL,
            result        TEXT NOT NULL,
            confidence    REAL NOT NULL,
            risk_score    INTEGER NOT NULL,
            top_feature   TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(input_type, input_text, result, confidence, risk_score, top_feature):
    """Saves one prediction permanently to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions
        (timestamp, input_type, input_text, result, confidence, risk_score, top_feature)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        input_type, input_text[:200], result, confidence, risk_score, top_feature
    ))
    conn.commit()
    conn.close()


def get_recent_predictions(limit=10):
    """Returns the most recent predictions, newest first."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT timestamp, input_type, input_text, result, confidence, risk_score
        FROM predictions ORDER BY id DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [{
        "time": r[0], "type": r[1], "input": r[2],
        "result": r[3], "confidence": r[4], "risk_score": r[5]
    } for r in rows]


def get_stats():
    """Returns total counts for the admin dashboard."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM predictions")
    total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM predictions WHERE result = 'Phishing'")
    phishing = cursor.fetchone()[0]
    conn.close()
    return {"total": total, "phishing": phishing, "legitimate": total - phishing}