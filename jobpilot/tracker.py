"""Suivi des candidatures (SQLite). Appelé uniquement APRÈS validation de l'utilisateur."""
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tracker.db"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS applications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, job_id TEXT, title TEXT, company TEXT,
        score INTEGER, letter TEXT, status TEXT)""")
    return conn


def save_application(job_id, title, company, score, letter, status="Validée par l'utilisateur (à envoyer)") -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO applications (created_at, job_id, title, company, score, letter, status) VALUES (?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), job_id, title, company, score, letter, status))
        return cur.lastrowid


def list_applications() -> list[dict]:
    with _conn() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute("SELECT id, created_at, title, company, score, status FROM applications ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]
