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


# ─── User feedback / review queue (opt-in, separate from predictions) ───────────────
def _ensure_feedback_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp      TEXT NOT NULL,
            input_type     TEXT NOT NULL,
            input_text     TEXT NOT NULL,
            model_result   TEXT NOT NULL,
            user_label     TEXT NOT NULL,
            reviewer_label TEXT
        )
    """)


def save_feedback(input_type, input_text, model_result, user_label):
    """Stores one user report ("this result is wrong"). Returns the new row id."""
    conn = sqlite3.connect(DB_PATH)
    try:
        _ensure_feedback_table(conn)
        cur = conn.execute(
            "INSERT INTO feedback (timestamp, input_type, input_text, model_result, user_label) VALUES (?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), input_type, input_text[:3000], model_result, user_label))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_pending_feedback(limit=50):
    conn = sqlite3.connect(DB_PATH)
    try:
        _ensure_feedback_table(conn)
        return conn.execute(
            "SELECT id, timestamp, input_type, input_text, model_result, user_label FROM feedback "
            "WHERE reviewer_label IS NULL ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    finally:
        conn.close()


def review_feedback(feedback_id, reviewer_label):
    """reviewer_label: 'phishing', 'legitimate' or 'discard'. Returns True if a row was updated."""
    if reviewer_label not in ("phishing", "legitimate", "discard"):
        return False
    conn = sqlite3.connect(DB_PATH)
    try:
        _ensure_feedback_table(conn)
        cur = conn.execute("UPDATE feedback SET reviewer_label = ? WHERE id = ?", (reviewer_label, feedback_id))
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


def get_reviewed_feedback():
    """Only human-reviewed, non-discarded rows: (input_type, input_text, label 0/1) for retraining."""
    conn = sqlite3.connect(DB_PATH)
    try:
        _ensure_feedback_table(conn)
        rows = conn.execute(
            "SELECT input_type, input_text, reviewer_label FROM feedback "
            "WHERE reviewer_label IN ('phishing','legitimate') ORDER BY id").fetchall()
        return [(t, x, 1 if lab == "phishing" else 0) for t, x, lab in rows]
    finally:
        conn.close()
