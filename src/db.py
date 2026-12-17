import sqlite3
from datetime import datetime
from typing import List, Dict, Any

DB_PATH = "terraspectra_audit.db"


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scan_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                scan_type TEXT NOT NULL,
                sector TEXT NOT NULL,
                affected_pct REAL NOT NULL,
                affected_acres REAL,
                severity TEXT NOT NULL,
                notes TEXT
            )
        """)
        conn.commit()


def log_scan(
    scan_type: str,
    sector: str,
    affected_pct: float,
    severity: str,
    affected_acres: float = 0.0,
    notes: str = "",
) -> None:
    init_db()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO scan_logs (timestamp, scan_type, sector, affected_pct, affected_acres, severity, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, scan_type, sector, round(float(affected_pct), 2), round(float(affected_acres), 2), severity, notes),
        )
        conn.commit()


def fetch_scan_logs(limit: int = 25) -> List[Dict[str, Any]]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT timestamp, scan_type, sector, affected_pct, affected_acres, severity, notes "
            "FROM scan_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
