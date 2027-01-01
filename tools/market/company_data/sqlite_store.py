"""Keeps every different answer about a company, so an older analysis can be worked out again."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import gzip
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Optional

from core.company_data.models import CompanyAnswer, Part, to_text
from core.data_health import Outcome, reason_of, report
from tools._sqlite import switch_to_wal

log = logging.getLogger(__name__)

DEFAULT_PATH = "data/company_data.sqlite"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS company_answers (
    id               TEXT PRIMARY KEY,
    symbol           TEXT NOT NULL,
    part             TEXT NOT NULL,
    source           TEXT NOT NULL,
    is_whole         INTEGER NOT NULL,
    first_fetched_at TEXT NOT NULL,
    last_fetched_at  TEXT NOT NULL,
    content_gz       BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_company_answers_latest ON company_answers(symbol, part, last_fetched_at);
"""


def _written(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


class SqliteCompanyStore:
    """Implements CompanyStorePort."""

    def __init__(self, path: Optional[str] = None) -> None:
        self._path = Path(path or os.getenv("COMPANY_DATA_DB_PATH") or DEFAULT_PATH)

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path, timeout=30)
        switch_to_wal(conn)
        conn.executescript(_SCHEMA)
        return conn

    def latest(self, symbol: str, part: Part) -> Optional[CompanyAnswer]:
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT source, last_fetched_at, content_gz FROM company_answers"
                    " WHERE symbol = ? AND part = ? AND is_whole = 1 ORDER BY last_fetched_at DESC LIMIT 1",
                    (symbol, part.value),
                ).fetchone()
            if row is None:
                return None
            return CompanyAnswer(symbol, part, row[0], datetime.fromisoformat(row[1]), True, json.loads(gzip.decompress(row[2])))
        except (sqlite3.Error, OSError, ValueError, EOFError) as exc:
            log.warning("[COMPANY DATA] | %s %s | not read, asking the source: %s", symbol, part.value, exc)
            report("equity.company_store", Outcome.FAILED, reason=reason_of(exc))
            return None

    def save(self, answer: CompanyAnswer) -> None:
        moment = _written(answer.fetched_at)
        try:
            content = gzip.compress(to_text(answer.content).encode("utf-8"), mtime=0)
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    "INSERT INTO company_answers VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(id) DO UPDATE SET last_fetched_at = MAX(last_fetched_at, excluded.last_fetched_at)",
                    (answer.id, answer.symbol, answer.part.value, answer.source, int(answer.is_whole), moment, moment, content),
                )
            report("equity.company_store", Outcome.OK)
        except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
            log.warning("[COMPANY DATA] | %s %s | not saved: %s", answer.symbol, answer.part.value, exc)
            report("equity.company_store", Outcome.FAILED, reason=reason_of(exc))
