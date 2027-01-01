"""Stocks: analyst answers, valuations and insider trades."""
from datetime import datetime
from typing import Any, Dict, List, Optional

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.cache_repository as cache_repo_dao
import api.db.repositories.dcf_repository as dcf_repo_dao
import api.db.repositories.insider_repository as insider_repo_dao
from application.equity.ports import (
    AnalystCachePort,
    InsiderHistoryProviderPort,
    InsiderLedgerPort,
    InsiderSyncPort,
    ValuationLedgerPort,
)


class SqliteAnalystCacheAdapter(_SqliteAdapterBase, AnalystCachePort):
    """SQLite adapter for analyst context cache reads and writes."""

    def get(self, ticker: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            return cache_repo_dao.get_analyst_context_cache(conn, ticker)

    def upsert(self, ticker: str, data: Dict[str, Any]) -> None:
        payload = dict(data)
        synced_at = payload.get("synced_at")
        if isinstance(synced_at, str):
            from datetime import datetime

            payload["synced_at"] = datetime.fromisoformat(synced_at.replace("Z", "+00:00")).timestamp()
        with self._connection(write=True) as conn:
            cache_repo_dao.upsert_analyst_context_cache(conn, ticker, payload)


class SqliteValuationLedgerAdapter(_SqliteAdapterBase, ValuationLedgerPort):
    """SQLite adapter for the immutable DCF evaluation ledger."""

    def latest(self, ticker: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = dcf_repo_dao.get_latest_dcf_evaluation(conn, ticker)
            return dict(row) if row else None

    def record(self, **kwargs: Any) -> None:
        with self._connection(write=True) as conn:
            dcf_repo_dao.record_dcf_evaluation(conn, **kwargs)


class SqliteInsiderLedgerAdapter(_SqliteAdapterBase, InsiderLedgerPort):
    """SQLite adapter for canonical SEC Form 4 records."""

    def list_records(self, ticker: str, since_date: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return insider_repo_dao.get_sec_insider_filings_and_transactions(
                conn, ticker, since_date=since_date
            )


class SqliteInsiderSyncAdapter(InsiderSyncPort):
    """Persist normalized insider history atomically through the SQLite UoW."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        provider: InsiderHistoryProviderPort,
    ) -> None:
        self._db_path = db_path
        self._provider = provider

    def sync(self, ticker: str) -> None:
        from api.db.uow import DbUnitOfWork
        from tools.market.sec_form4_pipeline import derive_canonical_transactions

        records = self._provider.fetch(ticker)
        has_amendment = any(isinstance(parsed, dict) and parsed.get("is_amendment") for parsed in records)
        canonical_accessions = None
        if has_amendment:
            canonical_lots, q_meta = derive_canonical_transactions(records)
            if not q_meta.get("requires_review"):
                canonical_accessions = {
                    lot.get("accession_number")
                    for lot in canonical_lots
                    if lot.get("accession_number")
                }

        with DbUnitOfWork(db_path=self._db_path) as uow:
            for parsed in records:
                payload = parsed
                if has_amendment and isinstance(parsed, dict) and not parsed.get("is_amendment"):
                    acc = parsed.get("accession_number")
                    if canonical_accessions is None or (acc and acc not in canonical_accessions):
                        payload = {**parsed, "transactions": []}
                insider_repo_dao.record_parsed_filing(uow.conn, payload)
