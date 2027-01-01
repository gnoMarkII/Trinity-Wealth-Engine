"""How one portfolio event is kept on disk.

Most saves change prices only, so a snapshot names its trade list by hash and each
distinct list is stored once, in ``portfolio_ledgers``. Snapshots and lists are
compressed. Events written before this format hold everything as plain JSON text;
both kinds are read here, and readers always get the whole payload.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import zlib
from typing import Any, Mapping, Optional, Union

StoredPayload = Union[str, bytes]


class PortfolioHistoryError(RuntimeError):
    """A stored event cannot be read back whole. Never treat it as an empty trade list."""


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS portfolio_ledgers (ledger_hash TEXT PRIMARY KEY, rows_blob BLOB NOT NULL)")
    if not _has_ledger_column(conn):
        try:
            conn.execute("ALTER TABLE portfolio_events ADD COLUMN ledger_hash TEXT")
        except sqlite3.OperationalError:
            # Another process may have added it between the two statements.
            if not _has_ledger_column(conn):
                raise


def _has_ledger_column(conn: sqlite3.Connection) -> bool:
    return any(row[1] == "ledger_hash" for row in conn.execute("PRAGMA table_info(portfolio_events)"))


def encode_payload(conn: sqlite3.Connection, payload: Mapping[str, Any]) -> tuple[StoredPayload, Optional[str]]:
    """What goes into ``payload_json`` and ``ledger_hash``; saves the trade list if it is a new one."""
    if not isinstance(payload.get("ledger_rows"), list):
        return canonical(dict(payload)), None
    rows = canonical(payload["ledger_rows"]).encode("utf-8")
    ledger_hash = hashlib.sha256(rows).hexdigest()
    conn.execute(
        "INSERT OR IGNORE INTO portfolio_ledgers(ledger_hash, rows_blob) VALUES (?, ?)",
        (ledger_hash, zlib.compress(rows)),
    )
    rest = {key: value for key, value in payload.items() if key != "ledger_rows"}
    return zlib.compress(canonical(rest).encode("utf-8")), ledger_hash


def decode_payload(stored: StoredPayload, ledger_hash: Optional[str], rows_blob: Optional[bytes]) -> dict[str, Any]:
    try:
        payload = json.loads(zlib.decompress(stored) if isinstance(stored, bytes) else stored)
        if ledger_hash is None:
            return payload
        if rows_blob is None:
            raise PortfolioHistoryError(f"the trade list {ledger_hash} of a portfolio event is missing")
        rows = zlib.decompress(rows_blob)
    except (zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PortfolioHistoryError(f"a portfolio event is damaged: {exc}") from exc
    if hashlib.sha256(rows).hexdigest() != ledger_hash:
        raise PortfolioHistoryError(f"the trade list {ledger_hash} of a portfolio event was altered")
    payload["ledger_rows"] = json.loads(rows)
    return payload


# The type is checked first: SQLite cannot look inside a compressed payload.
CARRIES_LEDGER = (
    "(ledger_hash IS NOT NULL OR CASE WHEN typeof(payload_json)='text'"
    " THEN json_type(payload_json, '$.ledger_rows') IS NOT NULL ELSE 0 END)"
)


def select_events(conn: sqlite3.Connection, tail: str = "", params: Any = ()) -> list[dict[str, Any]]:
    """Whole events, oldest format or newest. ``tail`` is the WHERE and ORDER BY part."""
    # A backup made before this format has neither the column nor the table.
    ledger = (
        "ledger_hash, (SELECT rows_blob FROM portfolio_ledgers l WHERE l.ledger_hash = portfolio_events.ledger_hash)"
        if _has_ledger_column(conn)
        else "NULL, NULL"
    )
    rows = conn.execute(
        f"SELECT event_id, portfolio_id, sequence, event_type, payload_json, occurred_at, {ledger}"
        f" FROM portfolio_events {tail}",
        params,
    ).fetchall()
    return [
        {
            "event_id": str(row[0]),
            "portfolio_id": str(row[1]),
            "sequence": int(row[2]),
            "event_type": str(row[3]),
            "payload": decode_payload(row[4], row[6], row[7]),
            "occurred_at": str(row[5]),
        }
        for row in rows
    ]
