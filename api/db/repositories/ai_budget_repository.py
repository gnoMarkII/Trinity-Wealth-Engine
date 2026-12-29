"""SQL for the monthly AI budget, one row kept as text. The caller owns the transaction."""
from __future__ import annotations

import sqlite3
from typing import Optional


def load(conn: sqlite3.Connection) -> Optional[str]:
    row = conn.execute("SELECT usd FROM ai_budget WHERE id = 1").fetchone()
    return row["usd"] if row else None


def save(conn: sqlite3.Connection, usd: Optional[str]) -> None:
    if usd is None:
        conn.execute("DELETE FROM ai_budget")
    else:
        conn.execute("INSERT INTO ai_budget(id, usd) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET usd = excluded.usd", (usd,))
