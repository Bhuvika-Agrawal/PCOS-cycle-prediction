"""
SQLite Persistence Layer for PCOS Period Tracking.
"""

from datetime import datetime, timezone
import os
import sqlite3

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pcos_tracker.db")


def get_db_path() -> str:
    """Resolve database path, allowing override via PCOS_DB_PATH env var."""
    return os.getenv("PCOS_DB_PATH", DEFAULT_DB_PATH)


def _connect(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or get_db_path())
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create the cycles table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cycles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_date TEXT NOT NULL UNIQUE,
                stress_level INTEGER NOT NULL DEFAULT 5,
                sleep_quality INTEGER NOT NULL DEFAULT 3,
                medication_taken INTEGER NOT NULL DEFAULT 0,
                ovulation_date TEXT NULL,
                symptoms TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def list_cycles(db_path: str | None = None) -> list[dict]:
    """Return logged periods sorted chronologically with derived cycle lengths."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, start_date, stress_level, sleep_quality,
                   medication_taken, ovulation_date, symptoms, notes, created_at
            FROM cycles
            ORDER BY start_date ASC
            """
        ).fetchall()

    items = [dict(row) for row in rows]
    for idx, item in enumerate(items):
        if idx + 1 < len(items):
            d1 = datetime.strptime(item["start_date"], "%Y-%m-%d").date()
            d2 = datetime.strptime(items[idx + 1]["start_date"], "%Y-%m-%d").date()
            item["cycle_length"] = (d2 - d1).days
        else:
            item["cycle_length"] = None
    return items


def add_cycle(
    start_date: str,
    stress_level: int = 5,
    sleep_quality: int = 3,
    medication_taken: int = 0,
    ovulation_date: str | None = None,
    symptoms: str = "",
    notes: str = "",
    db_path: str | None = None,
) -> dict:
    """Insert a new period start date and return the created row."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO cycles (
                start_date, stress_level, sleep_quality, medication_taken,
                ovulation_date, symptoms, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                start_date,
                stress_level,
                sleep_quality,
                medication_taken,
                ovulation_date,
                symptoms,
                notes,
                now_iso,
            ),
        )
        conn.commit()
        row_id = cur.lastrowid
        row = conn.execute("SELECT * FROM cycles WHERE id = ?", (row_id,)).fetchone()
    return dict(row)


def delete_cycle(cycle_id: int, db_path: str | None = None) -> bool:
    """Delete a logged period record by ID. Returns True if a row was deleted."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM cycles WHERE id = ?", (cycle_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_cycles(db_path: str | None = None) -> int:
    """Remove all logged period records."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM cycles")
        conn.commit()
        return cur.rowcount


def seed_demo_cycles(db_path: str | None = None) -> list[dict]:
    """Replace current records with a realistic sample PCOS history ending 2026-11-30."""
    clear_cycles(db_path)
    demo_entries = [
        ("2026-03-10", 6, 3, 0, None, "Fatigue", "Baseline irregular cycle"),
        ("2026-04-27", 8, 2, 0, None, "Acne flare, bloating", "Exam stress week"),
        ("2026-06-21", 7, 3, 0, None, "Cramps", "Prolonged 55-day gap"),
        ("2026-08-08", 5, 4, 1, None, "Mild cramps", "Started inositol consistently"),
        ("2026-09-21", 4, 4, 1, None, "Energy improved", "Cycle stabilizing"),
        ("2026-10-29", 5, 4, 1, None, "Mild PMS", "38-day cycle"),
        ("2026-11-30", 6, 3, 1, None, "Light cramps", "Latest logged period"),
    ]
    for entry in demo_entries:
        add_cycle(*entry, db_path=db_path)
    return list_cycles(db_path)
