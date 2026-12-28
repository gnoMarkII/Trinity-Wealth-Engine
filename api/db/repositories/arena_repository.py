"""SQL for the simulated stock league. The caller owns the transaction. Decimals are kept as text."""
from __future__ import annotations

import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def latest_season(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM arena_seasons ORDER BY season_id DESC LIMIT 1").fetchone()


def seasons(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return conn.execute("SELECT * FROM arena_seasons ORDER BY season_id").fetchall()


def is_active(conn: sqlite3.Connection, season_id: int) -> bool:
    row = conn.execute("SELECT status FROM arena_seasons WHERE season_id = ?", (season_id,)).fetchone()
    return row is not None and row["status"] == "active"


def insert_season(
    conn: sqlite3.Connection, practice: bool, first_month: str, rules_json: str, created_at: str, ai_json: Optional[str]
) -> int:
    cursor = conn.execute(
        "INSERT INTO arena_seasons(status, practice, first_month, rules_json, created_at, ai_json)"
        " VALUES ('active', ?, ?, ?, ?, ?)",
        (int(practice), first_month, rules_json, created_at, ai_json),
    )
    return int(cursor.lastrowid or 0)


def end_season(conn: sqlite3.Connection, season_id: int, status: str, ended_at: str) -> bool:
    cursor = conn.execute(
        "UPDATE arena_seasons SET status = ?, ended_at = ? WHERE season_id = ? AND status = 'active'",
        (status, ended_at, season_id),
    )
    return cursor.rowcount == 1


def note_run(conn: sqlite3.Connection, season_id: int, ran_at: str, error: Optional[str]) -> None:
    conn.execute("UPDATE arena_seasons SET last_run_at = ?, last_error = ? WHERE season_id = ?", (ran_at, error, season_id))


# Columns after season_id, in the order rows are written and read.
_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "arena_contestants": ("seq", "contestant_id", "name", "kind", "recipe"),
    "arena_rounds": ("number", "month", "submitted_at", "fill_on", "list_as_of", "recipe_version"),
    "arena_packets": ("round_number", "payload_json"),
    "arena_decisions": ("round_number", "contestant_id", "picks_json", "seed", "status"),
    "arena_preparations": ("day", "part", "payload_json"),
    "arena_ai_answers": (
        "day", "contestant_id", "step", "attempt", "status", "answered_at", "model", "content_json", "problems_json",
    ),
    "arena_announcements": ("number", "title", "detail", "link", "made_at"),
    "arena_events": ("number", "round_number", "day", "found_at", "payload_json"),
    "arena_event_answers": ("event_number", "contestant_id", "status", "answered_at", "fill_on", "payload_json"),
    "arena_predictions": ("round_number", "who", "champion", "below_monkey", "made_at"),
    "arena_prices": ("day", "symbol", "open", "close", "dividend", "split"),
    "arena_corrections": ("symbol", "ex_day", "kind", "amount", "booked_on"),
    "arena_settlements": ("symbol", "price", "source", "confirmed_at", "effective_on"),
    "arena_daily_values": ("day", "contestant_id", "value", "cash"),
    "arena_random_values": ("day", "values_json"),
    "arena_trades": ("seq", "contestant_id", "day", "symbol", "side", "reason", "shares", "price", "cost"),
}


def insert(conn: sqlite3.Connection, table: str, season_id: int, rows: Iterable[Sequence[Any]]) -> None:
    columns = _COLUMNS[table]
    conn.executemany(
        f"INSERT INTO {table}(season_id, {', '.join(columns)}) VALUES (?{', ?' * len(columns)})",
        [(season_id, *row) for row in rows],
    )


def rows(conn: sqlite3.Connection, table: str, season_id: int) -> List[sqlite3.Row]:
    """All rows of a season in the order of their first two columns."""
    columns = _COLUMNS[table]
    return conn.execute(
        f"SELECT {', '.join(columns)} FROM {table} WHERE season_id = ? ORDER BY {', '.join(columns[:2])}", (season_id,)
    ).fetchall()


def rows_of_day(conn: sqlite3.Connection, table: str, season_id: int, day: str) -> List[sqlite3.Row]:
    return conn.execute(
        f"SELECT {', '.join(_COLUMNS[table])} FROM {table} WHERE season_id = ? AND day = ? ORDER BY rowid", (season_id, day)
    ).fetchall()


def part_of_day(conn: sqlite3.Connection, season_id: int, day: str, part: str) -> List[sqlite3.Row]:
    return conn.execute(
        "SELECT part, payload_json FROM arena_preparations WHERE season_id = ? AND day = ? AND part = ?", (season_id, day, part)
    ).fetchall()


def parts_named(conn: sqlite3.Connection, season_id: int, day: str, prefix: str) -> List[sqlite3.Row]:
    return conn.execute(
        "SELECT part, payload_json FROM arena_preparations"
        " WHERE season_id = ? AND day = ? AND substr(part, 1, ?) = ? ORDER BY rowid",
        (season_id, day, len(prefix), prefix),
    ).fetchall()


def take_lease(conn: sqlite3.Connection, season_id: int, holder: str, now: str, until: str) -> bool:
    """Times are ISO text in UTC, so they compare as text."""
    cursor = conn.execute(
        "INSERT INTO arena_leases(season_id, holder, expires_at) VALUES (?, ?, ?)"
        " ON CONFLICT(season_id) DO UPDATE SET holder = excluded.holder, expires_at = excluded.expires_at"
        " WHERE arena_leases.holder = excluded.holder OR arena_leases.expires_at <= ?",
        (season_id, holder, until, now),
    )
    return cursor.rowcount == 1


def end_lease(conn: sqlite3.Connection, season_id: int, holder: str) -> None:
    conn.execute("DELETE FROM arena_leases WHERE season_id = ? AND holder = ?", (season_id, holder))


def has_lease(conn: sqlite3.Connection, season_id: int, holder: str) -> bool:
    row = conn.execute("SELECT holder FROM arena_leases WHERE season_id = ?", (season_id,)).fetchone()
    return row is not None and row["holder"] == holder


def next_seq(conn: sqlite3.Connection, season_id: int) -> int:
    return conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM arena_trades WHERE season_id = ?", (season_id,)).fetchone()[0]


def last_day(conn: sqlite3.Connection, season_id: int) -> Optional[str]:
    return conn.execute("SELECT MAX(day) FROM arena_random_values WHERE season_id = ?", (season_id,)).fetchone()[0]
