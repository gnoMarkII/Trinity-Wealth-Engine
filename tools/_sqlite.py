"""Shared helper for opening SQLite files."""
import sqlite3
import time

_PAUSE_SECONDS = 0.02


def switch_to_wal(conn: sqlite3.Connection, wait_seconds: float = 30.0) -> None:
    """Put the database in WAL mode, waiting while another connection holds it.

    SQLite does not apply its busy timeout to this switch: when several connections open
    a new file together, all but one get "database is locked" at once.
    """
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() >= deadline:
                raise
        time.sleep(_PAUSE_SECONDS)
