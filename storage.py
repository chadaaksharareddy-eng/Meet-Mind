"""SQLite storage for saved meeting sessions."""
import json
import sqlite3
import time
from contextlib import closing

from config import DB_PATH


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS meetings (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created REAL,
               title TEXT,
               transcript TEXT,
               analysis TEXT)"""
    )
    return conn


def save_meeting(title: str, transcript: str, analysis: dict) -> int:
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO meetings (created, title, transcript, analysis) VALUES (?, ?, ?, ?)",
            (time.time(), title, transcript, json.dumps(analysis)),
        )
        return cur.lastrowid


def list_meetings() -> list[tuple]:
    with closing(_connect()) as conn:
        return conn.execute("SELECT id, created, title FROM meetings ORDER BY id DESC").fetchall()


def get_meeting(meeting_id: int) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT id, created, title, transcript, analysis FROM meetings WHERE id = ?",
            (meeting_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "created": row[1],
        "title": row[2],
        "transcript": row[3],
        "analysis": json.loads(row[4]),
    }