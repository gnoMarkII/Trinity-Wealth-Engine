"""The connection lifecycle every SQLite adapter shares."""
from contextlib import closing, contextmanager
import sqlite3
from typing import Iterator, Optional

import api.db.connection as _db_connection


class _SqliteAdapterBase:
    """Shared connection lifecycle for SQLite driven adapters."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        if conn is not None and db_path is not None:
            raise ValueError("Provide either conn or db_path, not both")
        self._db_path = db_path
        self._conn = conn

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Yield a connection and commit only when this adapter owns it."""
        if self._conn is not None:
            yield self._conn
            return

        with closing(_db_connection.get_connection(self._db_path)) as conn:
            try:
                if write and not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                yield conn
                if write:
                    conn.commit()
            except Exception:
                if write:
                    conn.rollback()
                raise
