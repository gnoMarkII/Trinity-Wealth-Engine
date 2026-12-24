"""SQL for the state of outside data sources. The caller owns the transaction."""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, Iterable, List, Tuple


def load_states(conn: sqlite3.Connection) -> Dict[str, Dict[str, Any]]:
    return {row["dataset"]: json.loads(row["state_json"]) for row in conn.execute("SELECT dataset, state_json FROM data_health_state")}


def save_states(conn: sqlite3.Connection, states: Dict[str, Dict[str, Any]]) -> None:
    conn.executemany(
        "INSERT INTO data_health_state(dataset, state_json) VALUES (?, ?) "
        "ON CONFLICT(dataset) DO UPDATE SET state_json = excluded.state_json",
        [(dataset, json.dumps(state, ensure_ascii=False)) for dataset, state in states.items()],
    )


def add_daily(conn: sqlite3.Connection, totals: Iterable[Tuple[str, str, str, int]]) -> None:
    """Rows of dataset, day, outcome and count, added to what is there."""
    conn.executemany(
        "INSERT INTO data_health_daily(dataset, day, outcome, times) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(dataset, day, outcome) DO UPDATE SET times = times + excluded.times",
        totals,
    )


def delete_daily_before(conn: sqlite3.Connection, day: str) -> None:
    conn.execute("DELETE FROM data_health_daily WHERE day < ?", (day,))


def load_daily(conn: sqlite3.Connection, since: str) -> List[sqlite3.Row]:
    return conn.execute("SELECT dataset, day, outcome, times FROM data_health_daily WHERE day >= ?", (since,)).fetchall()
