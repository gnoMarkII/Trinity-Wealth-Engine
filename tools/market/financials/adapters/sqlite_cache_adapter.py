"""SQLite Persistence Adapter for Financial Statements Cache."""
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from datetime import datetime, timezone
import json
import logging
from typing import Any, Optional
from tools.market.financials.domain.models import FINANCIALS_SCHEMA_VERSION, FinancialStatementsDTO
from tools.market.financials.ports.cache_port import CacheEntry, FinancialCachePort

log = logging.getLogger(__name__)


class SQLiteCacheAdapter(FinancialCachePort):
    """Driven Adapter: จัดเก็บและดึงงบการเงินจาก SQLite table `financial_statements_cache`"""

    def __init__(self, conn_factory: Optional[Any] = None, db_path: Optional[str] = None):
        self._conn_factory = conn_factory
        self._db_path = db_path

    def _get_conn(self) -> Any:
        if self._conn_factory:
            return self._conn_factory()
        path = self._db_path or os.getenv("WEBUI_STATE_DB_PATH", "./data/webui_state.db")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS financial_statements_cache (
                market           TEXT NOT NULL,
                provider_symbol  TEXT NOT NULL,
                provider         TEXT NOT NULL,
                data_json        TEXT NOT NULL,
                synced_at        REAL NOT NULL,
                PRIMARY KEY (market, provider_symbol)
            )
            """
        )
        return conn

    def get(self, market: str, provider_symbol: str) -> Optional[CacheEntry]:
        conn = self._get_conn()
        owns_conn = self._conn_factory is None
        try:
            cur = conn.execute(
                """
                SELECT data_json, synced_at, provider
                FROM financial_statements_cache
                WHERE market = ? AND provider_symbol = ?
                """,
                (market.upper(), provider_symbol.upper()),
            )
            row = cur.fetchone()
        finally:
            if owns_conn:
                conn.close()
        if not row:
            return None

        data_json = row["data_json"]
        synced_at = float(row["synced_at"])
        provider = str(row["provider"])

        try:
            parsed = json.loads(data_json)
            # ตรวจสอบ Schema Version ปัจจุบัน
            if parsed.get("schema_version") != FINANCIALS_SCHEMA_VERSION:
                log.info("Invalidating legacy/corrupted cache (schema_version != %s) for %s:%s", FINANCIALS_SCHEMA_VERSION, market, provider_symbol)
                self.delete(market, provider_symbol)
                return None

            dto = FinancialStatementsDTO.model_validate(parsed)
            if not dto.synced_at and synced_at > 0:
                dto.synced_at = datetime.fromtimestamp(synced_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return CacheEntry(statements=dto, provider=provider, synced_at=synced_at)
        except Exception as e:
            log.warning("Failed to deserialize financial statements cache for %s:%s: %s", market, provider_symbol, e)
            self.delete(market, provider_symbol)
            return None

    def get_read_only(self, market: str, provider_symbol: str) -> Optional[CacheEntry]:
        """Read retained statements without creating, repairing, or deleting data.

        Export uses a separate SQLite connection in mode=ro. Invalid retained
        payloads raise an error for export coverage warnings; normal cache get()
        keeps its existing refresh/invalidation behavior for interactive queries.
        """
        if self._conn_factory is not None:
            raise ValueError("Read-only cache reads require a file-backed db_path")
        path = Path(self._db_path or os.getenv("WEBUI_STATE_DB_PATH", "./data/webui_state.db")).resolve()
        if not path.is_file():
            return None
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)) as conn:
            conn.row_factory = sqlite3.Row
            try:
                row = conn.execute(
                    "SELECT data_json, synced_at, provider FROM financial_statements_cache "
                    "WHERE market = ? AND provider_symbol = ?",
                    (market.upper(), provider_symbol.upper()),
                ).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table: financial_statements_cache" in str(exc):
                    return None
                raise
        if row is None:
            return None
        try:
            parsed = json.loads(row["data_json"])
            if not isinstance(parsed, dict) or parsed.get("schema_version") != FINANCIALS_SCHEMA_VERSION:
                raise ValueError(f"Expected retained financial cache schema version {FINANCIALS_SCHEMA_VERSION}")
            dto = FinancialStatementsDTO.model_validate(parsed)
            synced_at = float(row["synced_at"])
            if not dto.synced_at and synced_at > 0:
                dto.synced_at = datetime.fromtimestamp(synced_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return CacheEntry(statements=dto, provider=str(row["provider"]), synced_at=synced_at)
        except Exception as exc:
            raise ValueError(f"Cannot decode retained financial cache for {market.upper()}:{provider_symbol.upper()}") from exc

    def save(self, market: str, provider_symbol: str, entry: CacheEntry) -> None:
        conn = self._get_conn()
        owns_conn = self._conn_factory is None
        data_json = entry.statements.model_dump_json()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO financial_statements_cache (market, provider_symbol, provider, data_json, synced_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(market, provider_symbol) DO UPDATE SET
                        provider = excluded.provider,
                        data_json = excluded.data_json,
                        synced_at = excluded.synced_at
                    """,
                    (market.upper(), provider_symbol.upper(), entry.provider, data_json, entry.synced_at),
                )
        finally:
            if owns_conn:
                conn.close()

    def delete(self, market: str, provider_symbol: str) -> None:
        conn = self._get_conn()
        owns_conn = self._conn_factory is None
        try:
            with conn:
                conn.execute(
                    """
                    DELETE FROM financial_statements_cache
                    WHERE market = ? AND provider_symbol = ?
                    """,
                    (market.upper(), provider_symbol.upper()),
                )
        finally:
            if owns_conn:
                conn.close()
