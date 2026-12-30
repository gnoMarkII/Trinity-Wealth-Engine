"""SQLite driven adapters for application repository ports.

The adapters deliberately support two lifecycles:

* standalone calls (the historical API) open and commit their own connection;
* a connection-bound instance is created by :class:`DbUnitOfWork` and never
  commits or rolls back, so several repositories can participate in one
  transaction.

Raw SQL remains in ``api.db.repositories``.  This module is the outbound
adapter boundary and contains only connection/row mapping concerns.
"""

from collections import Counter
from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, List, Mapping, Optional, Dict, Sequence

from application.arena.ports import (
    AiAnswer,
    AiSetup,
    Announcement,
    ArenaStorePort,
    Booking,
    Decision,
    EventAnswer,
    EventBatch,
    LeaseLostError,
    Prediction,
    Round,
    RoundPacket,
    Season,
    SeasonConflictError,
)
from application.equity.notebooklm_export_ports import (
    EquityExportRecord,
    EquityExportRepositoryPort,
)
from application.macro.notebooklm_export_ports import (
    MacroExportRecord,
    MacroExportRepositoryPort,
)
from application.manager.ports import AdvisorSessionRepoPort, PMReviewSignoffRepoPort
from application.net_worth.ports import NetWorthItemsPort
from application.resilience.ai_cost_service import AiBudgetPort
from application.resilience.data_health_service import DataHealthStorePort
from application.resilience.health_service import DatabaseHealthPort
from application.roundtable.ports import RoundtableSessionRepoPort
from application.thesis.ports import ThesisExceptionStorePort
from core.arena.events import Happening
from core.arena.models import (
    Bar,
    Change,
    Contestant,
    Correction,
    DayValue,
    Pick,
    Rules,
    Session,
    Settlement,
    Stock,
    Trade,
)
from core.data_health.state import Report, SourceState
from core.portfolio.net_worth import DatedAmount, GoldPrice, NetWorthItem
from core.roundtable.models import RoundtableSession, RoundtableTurn
from core.sandbox.models import AdvisorChatMessage, AdvisorSessionSummary
import api.db.repositories.advisor_chat_repository as advisor_chat_repo_dao
import api.db.repositories.arena_repository as arena_repo_dao
import api.db.repositories.ai_budget_repository as ai_budget_repo_dao
import api.db.repositories.data_health_repository as data_health_repo_dao
import api.db.repositories.equity_export_repository as equity_export_repo_dao
import api.db.repositories.macro_export_repository as macro_export_repo_dao
import api.db.repositories.net_worth_repository as net_worth_repo_dao
import api.db.repositories.roundtable_repository as roundtable_repo_dao
import tools.thesis.thesis_sqlite_dao as thesis_sqlite_dao

from application.jobs.ports import JobRepositoryPort
from application.kanban.ports import KanbanRepositoryPort
from application.notebooklm.ports import (
    NotebookLMJobRepositoryPort,
    NotebookLMCardRepositoryPort,
    NotebookLMNotificationOutboxPort,
)
from application.equity.ports import (
    AnalystCachePort,
    InsiderHistoryProviderPort,
    InsiderLedgerPort,
    ValuationLedgerPort,
    InsiderSyncPort,
)
import api.db.connection as _db_connection
from api.config import get_state_db_path
from tools._atomic_io import _atomic_write_to
import api.db.repositories.institutional_ledger_repository as institutional_ledger_dao
import api.db.repositories.job_repository as job_repo_dao
import api.db.repositories.kanban_repository as kanban_repo_dao
import api.db.repositories.cache_repository as cache_repo_dao
import api.db.repositories.dcf_repository as dcf_repo_dao
import api.db.repositories.insider_repository as insider_repo_dao
import api.db.repositories.outbox_repository as outbox_repo_dao
import api.db.repositories.earnings_call_repository as earnings_call_repo_dao
import api.db.repositories.earnings_call_outbox_repository as earnings_call_outbox_repo_dao
from application.earnings_call.ports import EarningsCallWorkflowPort
from application.earnings_call.errors import (
    EarningsCallLeaseExpiredError,
    EarningsCallRunNotReadyError,
)
from application.earnings_call.dto import (
    ClaimDTO,
    EarningsCallRunDTO,
    EarningsCallOutboxEventDTO,
    LeaseDTO,
)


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

    @property
    def is_connection_bound(self) -> bool:
        return self._conn is not None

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


class SqliteJobRepositoryAdapter(_SqliteAdapterBase, JobRepositoryPort):
    """Concrete SQLite adapter for :class:`JobRepositoryPort`."""

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = job_repo_dao.get_job(conn, job_id)
            return dict(row) if row else None

    def find_job_by_idempotency_key(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = job_repo_dao.find_job_by_idempotency_key(conn, idempotency_key)
            return dict(row) if row else None

    def create_job(
        self,
        job_id: str,
        thread_id: str,
        card_id: Optional[str],
        idempotency_key: str,
        instruction: str,
        status: str = "queued",
        flow: str = "manager",
        scope: str = "both",
    ) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.create_job(
                conn,
                job_id,
                thread_id,
                card_id,
                idempotency_key,
                instruction,
                status=status,
                flow=flow,
                scope=scope,
            )

    def update_job_status(self, job_id: str, status: str, error_message: Optional[str] = None) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.update_job_status(conn, job_id, status, error_message)

    def cas_job_status(self, job_id: str, old_status: str, new_status: str) -> bool:
        with self._connection(write=True) as conn:
            return bool(job_repo_dao.cas_job_status(conn, job_id, old_status, new_status))

    def set_job_awaiting_approval(self, job_id: str, interrupt_payload_json: str) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.set_job_awaiting_approval(conn, job_id, interrupt_payload_json)

    def clear_job_resume_value(self, job_id: str) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.clear_job_resume_value(conn, job_id)

    def cancel_job_approval(self, job_id: str, reason: str) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.cancel_job_approval(conn, job_id, reason)

    def append_job_log(
        self,
        job_id: str,
        node_name: str,
        content: str,
        role: str = "reply",
        label: Optional[str] = None,
    ) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.append_job_log(conn, job_id, node_name, content, role, label)

    def get_job_reply_logs(self, job_id: str) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = job_repo_dao.get_job_reply_logs(conn, job_id)
            return [dict(r) for r in rows]

    def get_job_logs_since(self, job_id: str, after_seq: int) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = job_repo_dao.get_job_logs_since(conn, job_id, after_seq)
            return [dict(r) for r in rows]

    def claim_job_resume(
        self,
        job_id: str,
        resume_value_json: str,
    ) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.claim_job_resume(
                conn=conn,
                job_id=job_id,
                resume_value_json=resume_value_json,
            )

    def get_latest_job_log_node(self, job_id: str) -> Optional[str]:
        with self._connection() as conn:
            return job_repo_dao.get_latest_job_log_node(conn, job_id)

    def get_job_log_count(self, job_id: str) -> int:
        with self._connection() as conn:
            return job_repo_dao.get_job_log_count(conn, job_id)

    def list_jobs_by_status(
        self, statuses: List[str], flows: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = job_repo_dao.list_jobs_by_status(conn, statuses, flows=flows)
            return [dict(row) for row in rows]


class SqliteKanbanRepositoryAdapter(_SqliteAdapterBase, KanbanRepositoryPort):
    """Concrete SQLite adapter for :class:`KanbanRepositoryPort`."""

    def list_kanban_cards(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = kanban_repo_dao.list_kanban_cards(conn)
            return [dict(r) for r in rows]

    def list_kanban_card_versions(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return [dict(row) for row in kanban_repo_dao.list_kanban_card_versions(conn)]

    def get_kanban_card(self, card_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None

    def find_kanban_card_by_title_in_column(
        self, title: str, column_name: str, prompt: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.find_kanban_card_by_title_in_column(
                conn, title, column_name, prompt=prompt
            )
            return dict(row) if row else None

    def find_kanban_card_by_source_key(
        self, source_key: str
    ) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.find_kanban_card_by_source_key(conn, source_key)
            return dict(row) if row else None

    def create_kanban_card(
        self,
        card_id: str,
        title: str,
        column_name: str,
        flow: str = "manager",
        prompt: Optional[str] = None,
        source_key: Optional[str] = None,
        scope: str = "both",
        discord_notify: bool = True,
        is_verified: bool = True,
    ) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.create_kanban_card(
                conn=conn,
                card_id=card_id,
                title=title,
                column_name=column_name,
                flow=flow,
                prompt=prompt,
                source_key=source_key,
                scope=scope,
                is_verified=is_verified,
                discord_notify=discord_notify,
            )

    def update_kanban_card(
        self,
        card_id: str,
        title: str,
        flow: str,
        prompt: Optional[str] = None,
        scope: str = "both",
        discord_notify: Optional[bool] = None,
    ) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.update_kanban_card(
                conn=conn,
                card_id=card_id,
                title=title,
                flow=flow,
                prompt=prompt,
                scope=scope,
                discord_notify=discord_notify,
            )

    def delete_kanban_card(self, card_id: str) -> bool:
        with self._connection(write=True) as conn:
            existing = kanban_repo_dao.get_kanban_card(conn, card_id)
            if existing is None:
                return False
            kanban_repo_dao.delete_kanban_card(conn, card_id)
            return True

    def move_kanban_card(
        self,
        card_id: str,
        target_column: str,
        job_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._connection(write=True) as conn:
            kanban_repo_dao.move_kanban_card(conn, card_id, target_column, job_id=job_id)
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None

    def update_kanban_display_seq(self, card_id: str, new_seq: int) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.update_kanban_display_seq(conn, card_id, new_seq)

    def toggle_discord(
        self, card_id: str, enabled: Optional[bool] = None
    ) -> Optional[Dict[str, Any]]:
        with self._connection(write=True) as conn:
            kanban_repo_dao.toggle_kanban_card_discord(
                conn, card_id, enabled=enabled if enabled is not None else True
            )
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None


class SqliteNotebookLMJobRepositoryAdapter(_SqliteAdapterBase, NotebookLMJobRepositoryPort):
    """Concrete SQLite adapter for NotebookLM job status queries."""

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = job_repo_dao.get_job(conn, job_id)
            return dict(row) if row else None


class SqliteNotebookLMCardRepositoryAdapter(_SqliteAdapterBase, NotebookLMCardRepositoryPort):
    """Connection adapter for the small Kanban surface used by NotebookLM."""

    def get_card(self, card_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None

    def set_source(self, card_id: str, prompt: str, is_verified: bool) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.set_kanban_card_source(conn, card_id, prompt, is_verified)

    def move_card(self, card_id: str, column_name: str, job_id: Optional[str] = None) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.move_kanban_card(conn, card_id, column_name, job_id=job_id)


class SqliteNotificationOutboxAdapter(_SqliteAdapterBase, NotebookLMNotificationOutboxPort):
    """Durable notification outbox adapter used by post-production workers."""

    def enqueue(
        self,
        *,
        event_id: str,
        idempotency_key: str,
        aggregate_type: str,
        aggregate_id: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        with self._connection(write=True) as conn:
            return dict(
                outbox_repo_dao.enqueue_event(
                    conn,
                    event_id=event_id,
                    idempotency_key=idempotency_key,
                    aggregate_type=aggregate_type,
                    aggregate_id=aggregate_id,
                    event_type=event_type,
                    payload=payload,
                )
            )

    def mark_sent(self, idempotency_key: str) -> None:
        with self._connection(write=True) as conn:
            outbox_repo_dao.mark_sent(conn, idempotency_key)

    def mark_failed(self, idempotency_key: str, error: str) -> None:
        with self._connection(write=True) as conn:
            outbox_repo_dao.mark_failed(conn, idempotency_key, error)

    def get(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = outbox_repo_dao.get_event(conn, idempotency_key)
            return dict(row) if row else None

    def list_pending(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return [dict(row) for row in outbox_repo_dao.list_pending(conn, limit=limit)]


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


class SqliteEarningsCallWorkflowAdapter(_SqliteAdapterBase, EarningsCallWorkflowPort):
    """SQLite driven adapter for managing Earnings Call Saga state and Transactional Outbox."""

    def claim_or_resume(
        self,
        source_key: str,
        ticker: str,
        period: str,
        transcript_hash: str,
        prompt_version: str,
        lease_seconds: int = 60,
    ) -> ClaimDTO:
        with self._connection(write=True) as conn:
            return earnings_call_repo_dao.claim_or_resume(
                conn=conn,
                source_key=source_key,
                ticker=ticker,
                period=period,
                transcript_hash=transcript_hash,
                prompt_version=prompt_version,
                lease_seconds=lease_seconds,
            )

    def renew_execution_lease(
        self, run_id: str, execution_token: str, extension_seconds: int = 60
    ) -> Optional[ClaimDTO]:
        with self._connection(write=True) as conn:
            return earnings_call_repo_dao.renew_execution_lease(
                conn=conn,
                run_id=run_id,
                execution_token=execution_token,
                extension_seconds=extension_seconds,
            )

    def save_summary(
        self, run_id: str, execution_token: str, highlights: str
    ) -> EarningsCallRunDTO:
        with self._connection(write=True) as conn:
            return earnings_call_repo_dao.save_summary(
                conn=conn,
                run_id=run_id,
                execution_token=execution_token,
                highlights=highlights,
            )

    def record_note_and_enqueue(
        self,
        run_id: str,
        execution_token: str,
        vault_path: str,
        revision_ref: Optional[str] = None,
        content_sha256: Optional[str] = None,
        outbox_lease_seconds: int = 60,
    ) -> tuple[EarningsCallRunDTO, EarningsCallOutboxEventDTO, LeaseDTO]:
        with self._connection(write=True) as conn:
            run_dto = earnings_call_repo_dao.mark_note_written(
                conn=conn,
                run_id=run_id,
                execution_token=execution_token,
                vault_path=vault_path,
                revision_ref=revision_ref,
                content_sha256=content_sha256,
            )
            event_dto, lease_dto = earnings_call_outbox_repo_dao.enqueue_event(
                conn=conn,
                run_id=run_id,
                source_key=run_dto.source_key,
                event_type="deliver_kanban",
                outbox_lease_seconds=outbox_lease_seconds,
            )
            return run_dto, event_dto, lease_dto

    def complete_kanban_delivery(
        self,
        run_id: str,
        event_id: str,
        lease_token: str,
        card_id: str,
        is_existing: bool,
    ) -> EarningsCallRunDTO:
        with self._connection(write=True) as conn:
            completed = earnings_call_outbox_repo_dao.complete_event(
                conn=conn,
                event_id=event_id,
                lease_token=lease_token,
            )
            if not completed:
                raise EarningsCallLeaseExpiredError(
                    f"Outbox lease for event '{event_id}' has expired or is invalid"
                )
            return earnings_call_repo_dao.complete_kanban_delivery(
                conn=conn,
                run_id=run_id,
                card_id=card_id,
                is_existing=is_existing,
            )

    def schedule_kanban_retry(
        self,
        run_id: str,
        event_id: str,
        lease_token: str,
        error_code: str,
        retry_delay_seconds: int,
    ) -> EarningsCallRunDTO:
        with self._connection(write=True) as conn:
            scheduled = earnings_call_outbox_repo_dao.schedule_retry(
                conn=conn,
                event_id=event_id,
                lease_token=lease_token,
                error_code=error_code,
                retry_delay_seconds=retry_delay_seconds,
            )
            if not scheduled:
                raise EarningsCallLeaseExpiredError(
                    f"Outbox lease for event '{event_id}' has expired or is invalid"
                )
            return earnings_call_repo_dao.schedule_kanban_retry(
                conn=conn,
                run_id=run_id,
                error_code=error_code,
            )

    def mark_terminal_failure(
        self,
        run_id: str,
        event_id: str,
        lease_token: str,
        error_code: str,
    ) -> EarningsCallRunDTO:
        with self._connection(write=True) as conn:
            dead_lettered = earnings_call_outbox_repo_dao.mark_dead_letter(
                conn=conn,
                event_id=event_id,
                lease_token=lease_token,
                error_code=error_code,
            )
            if not dead_lettered:
                raise EarningsCallLeaseExpiredError(
                    f"Outbox lease for event '{event_id}' has expired or is invalid"
                )
            return earnings_call_repo_dao.mark_terminal_failure(
                conn=conn,
                run_id=run_id,
                error_code=error_code,
            )

    def get_run(self, run_id: str) -> Optional[EarningsCallRunDTO]:
        with self._connection() as conn:
            return earnings_call_repo_dao.get_run(conn=conn, run_id=run_id)

    def list_pending_outbox(self, limit: int = 10) -> list[EarningsCallOutboxEventDTO]:
        with self._connection() as conn:
            return earnings_call_outbox_repo_dao.list_pending(conn=conn, limit=limit)

    def lease_outbox_event(
        self, event_id: str, lease_seconds: int = 60
    ) -> Optional[LeaseDTO]:
        with self._connection(write=True) as conn:
            return earnings_call_outbox_repo_dao.lease_event(
                conn=conn,
                event_id=event_id,
                lease_seconds=lease_seconds,
            )

    def reset_run_for_manual_retry(
        self, run_id: str, lease_seconds: int = 60
    ) -> tuple[EarningsCallRunDTO, EarningsCallOutboxEventDTO, LeaseDTO]:
        with self._connection(write=True) as conn:
            run_dto = earnings_call_repo_dao.get_run(conn=conn, run_id=run_id)
            if not run_dto:
                raise EarningsCallRunNotReadyError(f"Run '{run_id}' not found")
            try:
                event_dto, lease_dto = earnings_call_outbox_repo_dao.reset_for_manual_retry(
                    conn=conn,
                    run_id=run_id,
                    source_key=run_dto.source_key,
                    lease_seconds=lease_seconds,
                )
            except RuntimeError as exc:
                # A live lease belongs to another worker (or the event is
                # already completed).  Surface a typed application error so
                # the inbound adapter can return a deterministic 409 rather
                # than leaking an infrastructure failure as HTTP 500.
                raise EarningsCallRunNotReadyError(str(exc)) from exc
            return run_dto, event_dto, lease_dto


def _row_to_macro_export_record(row: sqlite3.Row) -> MacroExportRecord:
    return MacroExportRecord(
        export_id=row["export_id"],
        request_key=row["request_key"],
        content_hash=row["content_hash"],
        job_id=row["job_id"],
        state=row["state"],
        stage=row["stage"],
        snapshot_at=row["snapshot_at"],
        strategy_report_id=row["strategy_report_id"],
        notebook_id=row["notebook_id"],
        notebook_url=row["notebook_url"],
        manifest_path=row["manifest_path"],
        inventory=json.loads(row["inventory_json"]) if row["inventory_json"] else {},
        warnings=json.loads(row["warnings_json"]) if row["warnings_json"] else [],
        error_code=row["error_code"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class SqliteMacroExportRepositoryAdapter(_SqliteAdapterBase, MacroExportRepositoryPort):
    """Adapter implementing MacroExportRepositoryPort backed by SQLite."""

    def __init__(self, conn: Optional[sqlite3.Connection] = None, db_path: Optional[str] = None) -> None:
        super().__init__(db_path=db_path, conn=conn)

    def create(self, record: MacroExportRecord) -> MacroExportRecord:
        with self._connection(write=True) as conn:
            row = macro_export_repo_dao.insert_export(
                conn=conn,
                export_id=record.export_id,
                request_key=record.request_key,
                content_hash=record.content_hash,
                snapshot_at=record.snapshot_at,
                strategy_report_id=record.strategy_report_id,
                job_id=record.job_id,
                state=record.state,
                stage=record.stage,
                manifest_path=record.manifest_path,
                inventory=record.inventory,
                warnings=record.warnings,
            )
            return _row_to_macro_export_record(row)

    def get_by_id(self, export_id: str) -> Optional[MacroExportRecord]:
        with self._connection() as conn:
            row = macro_export_repo_dao.get_export_by_id(conn=conn, export_id=export_id)
            return _row_to_macro_export_record(row) if row else None

    def get_by_request_key(self, request_key: str) -> Optional[MacroExportRecord]:
        with self._connection() as conn:
            row = macro_export_repo_dao.get_export_by_request_key(conn=conn, request_key=request_key)
            return _row_to_macro_export_record(row) if row else None

    def get_by_content_hash(self, content_hash: str) -> Optional[MacroExportRecord]:
        with self._connection() as conn:
            row = macro_export_repo_dao.get_export_by_content_hash(conn=conn, content_hash=content_hash)
            return _row_to_macro_export_record(row) if row else None

    def get_latest(self) -> Optional[MacroExportRecord]:
        with self._connection() as conn:
            row = macro_export_repo_dao.get_latest_export(conn=conn)
            return _row_to_macro_export_record(row) if row else None

    def claim_for_execution(
        self, export_id: str, job_id: str
    ) -> Optional[MacroExportRecord]:
        with self._connection(write=True) as conn:
            row = macro_export_repo_dao.claim_export_for_execution(
                conn=conn, export_id=export_id, job_id=job_id
            )
            return _row_to_macro_export_record(row) if row else None

    def update_state(
        self,
        export_id: str,
        state: str,
        stage: str,
        *,
        job_id: Optional[str] = None,
        notebook_id: Optional[str] = None,
        notebook_url: Optional[str] = None,
        manifest_path: Optional[str] = None,
        inventory: Optional[Dict[str, Any]] = None,
        warnings: Optional[List[str]] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        expected_states: Optional[tuple[str, ...]] = None,
    ) -> Optional[MacroExportRecord]:
        with self._connection(write=True) as conn:
            row = macro_export_repo_dao.update_export_state(
                conn=conn,
                export_id=export_id,
                state=state,
                stage=stage,
                job_id=job_id,
                notebook_id=notebook_id,
                notebook_url=notebook_url,
                manifest_path=manifest_path,
                inventory=inventory,
                warnings=warnings,
                error_code=error_code,
                error_message=error_message,
                expected_states=expected_states,
            )
            return _row_to_macro_export_record(row) if row else None


def _row_to_equity_export_record(row: sqlite3.Row) -> EquityExportRecord:
    return EquityExportRecord(
        export_id=row["export_id"],
        request_key=row["request_key"],
        ticker=row["ticker"],
        market=row["market"],
        content_hash=row["content_hash"],
        job_id=row["job_id"],
        state=row["state"],
        stage=row["stage"],
        snapshot_at=row["snapshot_at"],
        notebook_id=row["notebook_id"],
        notebook_url=row["notebook_url"],
        manifest_path=row["manifest_path"],
        inventory=json.loads(row["inventory_json"]) if row["inventory_json"] else {},
        warnings=json.loads(row["warnings_json"]) if row["warnings_json"] else [],
        error_code=row["error_code"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class SqliteEquityExportRepositoryAdapter(_SqliteAdapterBase, EquityExportRepositoryPort):
    """Adapter implementing EquityExportRepositoryPort backed by SQLite."""

    def __init__(self, conn: Optional[sqlite3.Connection] = None, db_path: Optional[str] = None) -> None:
        super().__init__(db_path=db_path, conn=conn)

    def create(self, record: EquityExportRecord) -> EquityExportRecord:
        with self._connection(write=True) as conn:
            row = equity_export_repo_dao.insert_export(
                conn=conn,
                export_id=record.export_id,
                request_key=record.request_key,
                ticker=record.ticker,
                market=record.market,
                content_hash=record.content_hash,
                snapshot_at=record.snapshot_at,
                job_id=record.job_id,
                state=record.state,
                stage=record.stage,
                manifest_path=record.manifest_path,
                inventory=record.inventory,
                warnings=record.warnings,
            )
            return _row_to_equity_export_record(row)

    def get_by_id(self, export_id: str) -> Optional[EquityExportRecord]:
        with self._connection() as conn:
            row = equity_export_repo_dao.get_export_by_id(conn=conn, export_id=export_id)
            return _row_to_equity_export_record(row) if row else None

    def get_by_request_key(self, request_key: str) -> Optional[EquityExportRecord]:
        with self._connection() as conn:
            row = equity_export_repo_dao.get_export_by_request_key(conn=conn, request_key=request_key)
            return _row_to_equity_export_record(row) if row else None

    def get_by_content_hash(
        self, ticker: str, market: str, content_hash: str
    ) -> Optional[EquityExportRecord]:
        with self._connection() as conn:
            row = equity_export_repo_dao.get_export_by_content_hash(
                conn=conn, ticker=ticker, market=market, content_hash=content_hash
            )
            return _row_to_equity_export_record(row) if row else None

    def get_latest(self, ticker: str, market: str = "US") -> Optional[EquityExportRecord]:
        with self._connection() as conn:
            row = equity_export_repo_dao.get_latest_export(conn=conn, ticker=ticker, market=market)
            return _row_to_equity_export_record(row) if row else None

    def claim_for_execution(
        self, export_id: str, job_id: str
    ) -> Optional[EquityExportRecord]:
        with self._connection(write=True) as conn:
            row = equity_export_repo_dao.claim_export_for_execution(
                conn=conn, export_id=export_id, job_id=job_id
            )
            return _row_to_equity_export_record(row) if row else None

    def update_state(
        self,
        export_id: str,
        state: str,
        stage: str,
        *,
        job_id: Optional[str] = None,
        notebook_id: Optional[str] = None,
        notebook_url: Optional[str] = None,
        manifest_path: Optional[str] = None,
        inventory: Optional[Dict[str, Any]] = None,
        warnings: Optional[List[str]] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        expected_states: Optional[tuple[str, ...]] = None,
    ) -> Optional[EquityExportRecord]:
        with self._connection(write=True) as conn:
            row = equity_export_repo_dao.update_export_state(
                conn=conn,
                export_id=export_id,
                state=state,
                stage=stage,
                job_id=job_id,
                notebook_id=notebook_id,
                notebook_url=notebook_url,
                manifest_path=manifest_path,
                inventory=inventory,
                warnings=warnings,
                error_code=error_code,
                error_message=error_message,
                expected_states=expected_states,
            )
            return _row_to_equity_export_record(row) if row else None


class SqliteAdvisorSessionRepositoryAdapter(_SqliteAdapterBase, AdvisorSessionRepoPort):
    """Concrete SQLite adapter for AdvisorSessionRepoPort."""

    def list_sessions(self, limit: int = 30) -> list[AdvisorSessionSummary]:
        with self._connection() as conn:
            return advisor_chat_repo_dao.list_sessions(conn, limit=limit)

    def create_session(
        self, title: str = "บทสนทนาใหม่", session_id: Optional[str] = None
    ) -> AdvisorSessionSummary:
        actual_id = session_id or f"session_{uuid.uuid4().hex[:12]}"
        with self._connection(write=True) as conn:
            return advisor_chat_repo_dao.create_session(conn, actual_id, title)

    def update_session_title(self, session_id: str, title: str) -> None:
        with self._connection(write=True) as conn:
            advisor_chat_repo_dao.update_session_title(conn, session_id, title)

    def get_session(self, session_id: str) -> Optional[AdvisorSessionSummary]:
        with self._connection() as conn:
            return advisor_chat_repo_dao.get_session(conn, session_id)

    def get_messages(self, session_id: str) -> list[AdvisorChatMessage]:
        with self._connection() as conn:
            return advisor_chat_repo_dao.get_messages(conn, session_id)

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        citations: Sequence[str] = (),
    ) -> AdvisorChatMessage:
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        citations_json = json.dumps(list(citations), ensure_ascii=False)
        with self._connection(write=True) as conn:
            return advisor_chat_repo_dao.append_message(
                conn, msg_id, session_id, role, content, citations_json
            )

    def search_messages(
        self,
        query: str,
        limit: int = 8,
        exclude_session_id: Optional[str] = None,
    ) -> list[dict[str, str]]:
        with self._connection() as conn:
            return advisor_chat_repo_dao.search_messages(
                conn, query=query, limit=limit, exclude_session_id=exclude_session_id
            )

    def delete_last_turn(self, session_id: str) -> int:
        with self._connection(write=True) as conn:
            return advisor_chat_repo_dao.delete_last_turn(conn, session_id=session_id)


class SqlitePMReviewSignoffRepositoryAdapter(_SqliteAdapterBase, PMReviewSignoffRepoPort):
    """Concrete SQLite adapter for PMReviewSignoffRepoPort."""

    def get_signoff(
        self,
        review_date: str,
        portfolio_id: str = "default",
        packet_sha256: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._connection() as conn:
            return thesis_sqlite_dao.get_signoff(
                conn,
                review_date=review_date,
                portfolio_id=portfolio_id,
                packet_sha256=packet_sha256,
            )

    def save_signoff(
        self,
        signoff_id: str,
        review_date: str,
        signed_off_by: str,
        signed_off_at_utc: str,
        acknowledged_exceptions_count: int,
        notes: Optional[str],
        packet_sha256: str,
        portfolio_id: str = "default",
        verified_sample_ids: Optional[Sequence[str]] = None,
        acknowledged_exception_ids: Optional[Sequence[str]] = None,
        packet_id: Optional[str] = None,
        request_digest: Optional[str] = None,
        principal_subject_id: Optional[str] = None,
        principal_session_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        with self._connection(write=True) as conn:
            return thesis_sqlite_dao.insert_signoff(
                conn,
                signoff_id=signoff_id,
                review_date=review_date,
                signed_off_by=signed_off_by,
                signed_off_at_utc=signed_off_at_utc,
                acknowledged_exceptions_count=acknowledged_exceptions_count,
                notes=notes,
                packet_sha256=packet_sha256,
                portfolio_id=portfolio_id,
                verified_sample_ids=verified_sample_ids,
                acknowledged_exception_ids=acknowledged_exception_ids,
                packet_id=packet_id,
                request_digest=request_digest,
                principal_subject_id=principal_subject_id,
                principal_session_id=principal_session_id,
            )

    def save_packet_snapshot(
        self,
        *,
        packet_id: str,
        portfolio_id: str,
        review_date: str,
        cutoff_utc: str,
        input_fingerprint_sha256: str,
        policy_version: str,
        packet_sha256: str,
        payload: Dict[str, Any],
    ) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return thesis_sqlite_dao.save_packet_snapshot(
                conn,
                packet_id=packet_id,
                portfolio_id=portfolio_id,
                review_date=review_date,
                cutoff_utc=cutoff_utc,
                input_fingerprint_sha256=input_fingerprint_sha256,
                policy_version=policy_version,
                packet_sha256=packet_sha256,
                payload=payload,
            )

    def get_packet_snapshot(self, portfolio_id: str, packet_sha256: str) -> Optional[dict[str, Any]]:
        with self._connection() as conn:
            return thesis_sqlite_dao.get_packet_snapshot(conn, portfolio_id, packet_sha256)

    def list_signoffs(self, limit: int = 30, portfolio_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return thesis_sqlite_dao.list_signoffs(conn, limit=limit, portfolio_id=portfolio_id)


class SqliteThesisExceptionRepositoryAdapter(_SqliteAdapterBase, ThesisExceptionStorePort):
    """Concrete SQLite adapter for ThesisExceptionStorePort."""

    def insert_exception(self, exc: Any) -> None:
        with self._connection(write=True) as conn:
            thesis_sqlite_dao.insert_exception(conn, exc)

    def list_pending_exceptions(self, ticker: Optional[str] = None, limit: int = 50) -> list[Any]:
        with self._connection() as conn:
            return thesis_sqlite_dao.list_pending_exceptions(conn, ticker=ticker, limit=limit)

    def acknowledge_exception(self, exception_id: str) -> None:
        with self._connection(write=True) as conn:
            thesis_sqlite_dao.acknowledge_exception(conn, exception_id)

    def supersede_exceptions(self, claim_ids: Sequence[str]) -> int:
        with self._connection(write=True) as conn:
            return thesis_sqlite_dao.supersede_exceptions(conn, claim_ids)

    def resolve_exceptions(self, exception_ids: Sequence[str]) -> int:
        with self._connection(write=True) as conn:
            return thesis_sqlite_dao.resolve_exceptions(conn, exception_ids)



class SqliteEnteredFigureRepositoryAdapter(_SqliteAdapterBase):
    """Company figures entered by hand for thesis rules."""

    def latest_figure(self, ticker: str, metric_name: str) -> Any:
        with self._connection() as conn:
            return thesis_sqlite_dao.latest_entered_figure(conn, ticker, metric_name)

    def add_figure(self, ticker: str, metric_name: str, figure: Any) -> None:
        with self._connection(write=True) as conn:
            thesis_sqlite_dao.add_entered_figure(conn, ticker, metric_name, figure)


class SqliteInstitutionalLedgerRepositoryAdapter(_SqliteAdapterBase):
    """Production SQLite adapter for durable routine, catalyst, source and estimate state."""

    def __init__(self, db_path: Optional[str] = None, *, conn: Optional[sqlite3.Connection] = None, artifact_root: Optional[str | Path] = None) -> None:
        super().__init__(db_path, conn=conn)
        resolved_db = Path(db_path or get_state_db_path()).resolve()
        self.artifact_root = Path(artifact_root).resolve() if artifact_root else resolved_db.parent / "source-artifacts"

    def append_routine_event(self, execution_id: str, event_type: str, payload: Dict[str, Any], portfolio_id: Optional[str] = None) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.append_routine_event(
                conn, execution_id=execution_id, event_type=event_type, payload=payload, portfolio_id=portfolio_id
            )

    def list_routine_events(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_routine_events(conn)

    def save_catalyst_revision(self, catalyst: Dict[str, Any], portfolio_id: Optional[str] = None) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.append_catalyst_revision(
                conn, catalyst, portfolio_id=portfolio_id
            )

    def list_latest_catalysts(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_latest_catalysts(conn)

    def _materialize_source(self, source: Dict[str, Any]) -> dict[str, Any]:
        content = str(source.get("content") or source.get("content_snippet") or "")
        if not content.strip():
            raise ValueError("source capture body is required; a locator alone is not evidence")
        content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        supplied_sha = str(source.get("content_sha256") or source.get("content_hash") or "").strip()
        if supplied_sha and supplied_sha != content_sha:
            raise ValueError("source capture content hash does not match the supplied body")
        relative_ref = Path("sha256") / content_sha[:2] / f"{content_sha}.txt"
        target = (self.artifact_root / relative_ref).resolve()
        if not target.is_relative_to(self.artifact_root):
            raise ValueError("source artifact path escaped the configured artifact root")
        if target.exists():
            existing = target.read_bytes()
            if hashlib.sha256(existing).hexdigest() != content_sha:
                raise ValueError("content-addressed source artifact is corrupt")
        else:
            _atomic_write_to(target, content)
            if hashlib.sha256(target.read_bytes()).hexdigest() != content_sha:
                raise IOError("source artifact failed post-write hash verification")
        captured_at = str(source.get("captured_at_utc") or "")
        source_id = str(source.get("source_id") or "").strip()
        if not source_id or not captured_at:
            raise ValueError("source_id and captured_at_utc are required")
        revision = str(source.get("revision") or source.get("source_revision") or content_sha)
        locator = str(source.get("source_locator") or source.get("source_url") or "").strip()
        if not locator:
            raise ValueError("source_locator is required")
        metadata = {
            "entity_id": source.get("entity_id"),
            "source_type": source.get("source_type"),
            "effective_period": source.get("effective_period"),
            "is_untrusted_instruction": bool(source.get("is_untrusted_instruction", False)),
        }
        return {
            "source_id": source_id,
            "revision": revision,
            "issuer_id": source.get("issuer_id") or source.get("entity_id"),
            "ticker": source.get("ticker") or source.get("entity_id"),
            "document_type": str(source.get("document_type") or source.get("source_type") or "UNKNOWN"),
            "fiscal_period": source.get("fiscal_period") or source.get("effective_period"),
            "source_locator": locator,
            "artifact_ref": relative_ref.as_posix(),
            "content_sha256": content_sha,
            "captured_at_utc": captured_at,
            "available_at_utc": source.get("available_at_utc") or captured_at,
            "metadata": metadata,
            "content_snippet": content,
        }

    def capture_source(self, source: Dict[str, Any]) -> dict[str, Any]:
        materialized = self._materialize_source(dict(source))
        stored_fields = {k: v for k, v in materialized.items() if k != "content_snippet"}
        with self._connection(write=True) as conn:
            stored = institutional_ledger_dao.insert_source_capture(conn, stored_fields)
        return {**stored, **materialized}

    def list_source_captures(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = institutional_ledger_dao.list_source_captures(conn)
        result = []
        for row in rows:
            target = (self.artifact_root / Path(row["artifact_ref"])).resolve()
            if not target.is_relative_to(self.artifact_root) or not target.is_file():
                raise FileNotFoundError(f"source artifact unavailable: {row['artifact_ref']}")
            content = target.read_bytes()
            if hashlib.sha256(content).hexdigest() != row["content_sha256"]:
                raise ValueError(f"source artifact hash mismatch: {row['artifact_ref']}")
            metadata = row.get("metadata") or {}
            result.append({
                **row,
                "entity_id": metadata.get("entity_id") or row.get("ticker") or row.get("issuer_id") or "",
                "source_type": metadata.get("source_type") or row["document_type"],
                "effective_period": metadata.get("effective_period") or row.get("fiscal_period") or "",
                "is_untrusted_instruction": bool(metadata.get("is_untrusted_instruction", False)),
                "content_snippet": content.decode("utf-8"),
                "content_hash": row["content_sha256"],
            })
        return result

    def save_catalyst_assessment(self, assessment: Dict[str, Any]) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.insert_catalyst_assessment(conn, assessment)

    def list_catalyst_assessments(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_catalyst_assessments(conn)

    def save_estimate_record(self, record: Dict[str, Any]) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.insert_estimate_record(conn, record)

    def list_estimate_records(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_estimate_records(conn)

    def import_legacy_records(self, source_digest: str, record_family: str, records: list[Dict[str, Any]]) -> dict[str, int]:
        """Idempotently import a validated legacy JSON list in one DB transaction."""
        if record_family not in {"routine", "catalyst", "estimate", "source"}:
            raise ValueError(f"unsupported legacy record family: {record_family}")
        prepared_sources = []
        if record_family == "source":
            prepared_sources = [self._materialize_source(dict(row)) for row in records]
        imported = skipped = 0
        with self._connection(write=True) as conn:
            for index, original in enumerate(records):
                record = dict(original)
                if record_family == "routine":
                    legacy_id = str(
                        record.get("event_id") or record.get("routine_event_id")
                        or f"{record.get('execution_id', '')}:{record.get('event_sequence', index)}"
                    )
                    record.setdefault(
                        "event_id",
                        "LEGACY-" + hashlib.sha256(
                            json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
                        ).hexdigest()[:32],
                    )
                elif record_family == "source":
                    legacy_id = f"{record.get('source_id', '')}:{record.get('revision') or record.get('source_revision') or index}"
                elif record_family == "catalyst":
                    legacy_id = str(record.get("catalyst_id") or index)
                else:
                    legacy_id = str(record.get("estimate_id") or index)
                payload_json = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
                payload_sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
                existing = conn.execute(
                    """SELECT payload_sha256 FROM state_import_receipts
                       WHERE source_digest=? AND record_family=? AND legacy_record_id=?""",
                    (source_digest, record_family, legacy_id),
                ).fetchone()
                if existing:
                    existing_sha = existing[0]
                    if existing_sha != payload_sha:
                        raise ValueError(f"import conflict for {record_family}:{legacy_id}")
                    skipped += 1
                    continue
                if record_family == "routine":
                    institutional_ledger_dao.append_routine_event(
                        conn, execution_id=str(record["execution_id"]),
                        event_type=str(record.get("event_type") or record.get("status") or "legacy_import"), payload=record
                    )
                    target_id = legacy_id
                elif record_family == "catalyst":
                    row = institutional_ledger_dao.append_catalyst_revision(conn, record)
                    target_id = str(row["catalyst_id"])
                elif record_family == "estimate":
                    row = institutional_ledger_dao.insert_estimate_record(conn, record)
                    target_id = str(row["estimate_id"])
                else:
                    materialized = prepared_sources[index]
                    fields = {k: v for k, v in materialized.items() if k != "content_snippet"}
                    row = institutional_ledger_dao.insert_source_capture(conn, fields)
                    target_id = f"{row['source_id']}:{row['revision']}"
                institutional_ledger_dao.insert_import_receipt(
                    conn, source_digest=source_digest, record_family=record_family,
                    legacy_record_id=legacy_id, payload_sha256=payload_sha,
                    target_record_id=target_id,
                )
                imported += 1
        return {"imported": imported, "skipped": skipped}


class SqliteRoundtableRepositoryAdapter(_SqliteAdapterBase, RoundtableSessionRepoPort):
    """Concrete SQLite adapter for RoundtableSessionRepoPort."""

    def create_session(
        self,
        *,
        session_id: str,
        title: str,
        primary_ticker: Optional[str],
        benchmark_ticker: Optional[str],
        entry_price_at_session: Optional[str],
        agenda_prompt: str,
        context_refs: Sequence[str],
        frozen_packet_json: str,
        packet_fingerprint_sha256: str,
        final_rating: str = "REVIEW",
        status: str = "active",
    ) -> RoundtableSession:
        with self._connection(write=True) as conn:
            return roundtable_repo_dao.create_roundtable_session(
                conn,
                session_id=session_id,
                title=title,
                primary_ticker=primary_ticker,
                benchmark_ticker=benchmark_ticker,
                entry_price_at_session=entry_price_at_session,
                agenda_prompt=agenda_prompt,
                context_refs=context_refs,
                frozen_packet_json=frozen_packet_json,
                packet_fingerprint_sha256=packet_fingerprint_sha256,
                final_rating=final_rating,
                status=status,
            )

    def get_session(self, session_id: str) -> Optional[RoundtableSession]:
        with self._connection() as conn:
            return roundtable_repo_dao.get_roundtable_session(conn, session_id)

    def list_sessions(self, limit: int = 30) -> List[RoundtableSession]:
        with self._connection() as conn:
            return roundtable_repo_dao.list_roundtable_sessions(conn, limit=limit)

    def list_sessions_by_ticker(self, ticker: str, limit: int = 10) -> List[RoundtableSession]:
        with self._connection() as conn:
            return roundtable_repo_dao.list_roundtable_sessions_by_ticker(conn, ticker=ticker, limit=limit)

    def update_session_playbook(
        self,
        *,
        session_id: str,
        decision_playbook_json: str,
        final_rating: str,
        status: str = "completed",
    ) -> Optional[RoundtableSession]:
        with self._connection(write=True) as conn:
            return roundtable_repo_dao.update_roundtable_session_playbook(
                conn,
                session_id=session_id,
                decision_playbook_json=decision_playbook_json,
                final_rating=final_rating,
                status=status,
            )

    def update_session_context(
        self,
        *,
        session_id: str,
        frozen_packet_json: str,
        packet_fingerprint_sha256: str,
        entry_price_at_session: Optional[str] = None,
    ) -> Optional[RoundtableSession]:
        with self._connection(write=True) as conn:
            return roundtable_repo_dao.update_roundtable_session_context(
                conn,
                session_id=session_id,
                frozen_packet_json=frozen_packet_json,
                packet_fingerprint_sha256=packet_fingerprint_sha256,
                entry_price_at_session=entry_price_at_session,
            )

    def update_session_settlement(
        self,
        *,
        session_id: str,
        settlement_status: str,
        settled_return_pct: Optional[str],
        settled_alpha_pct: Optional[str],
        settled_at_date: Optional[str],
        reflection_lesson: Optional[str],
    ) -> Optional[RoundtableSession]:
        with self._connection(write=True) as conn:
            return roundtable_repo_dao.update_roundtable_session_settlement(
                conn,
                session_id=session_id,
                settlement_status=settlement_status,
                settled_return_pct=settled_return_pct,
                settled_alpha_pct=settled_alpha_pct,
                settled_at_date=settled_at_date,
                reflection_lesson=reflection_lesson,
            )

    def append_turn(
        self,
        *,
        turn_id: str,
        session_id: str,
        seq: int,
        speaker_id: str,
        round_stage: str,
        replying_to: Optional[str],
        spoken_dialogue: str,
        evidence_bullets: Sequence[str],
        stance_tag: str,
        audio_cache_key: Optional[str],
        sizing_posture: Optional[str] = None,
    ) -> RoundtableTurn:
        with self._connection(write=True) as conn:
            return roundtable_repo_dao.append_roundtable_turn(
                conn,
                turn_id=turn_id,
                session_id=session_id,
                seq=seq,
                speaker_id=speaker_id,
                round_stage=round_stage,
                replying_to=replying_to,
                spoken_dialogue=spoken_dialogue,
                evidence_bullets=evidence_bullets,
                stance_tag=stance_tag,
                audio_cache_key=audio_cache_key,
                sizing_posture=sizing_posture,
            )

    def update_turn_audio_key(self, turn_id: str, audio_cache_key: str) -> None:
        with self._connection(write=True) as conn:
            roundtable_repo_dao.update_roundtable_turn_audio_key(conn, turn_id, audio_cache_key)

    def get_turns(self, session_id: str) -> List[RoundtableTurn]:
        with self._connection() as conn:
            return roundtable_repo_dao.get_roundtable_turns(conn, session_id)

    def get_next_seq(self, session_id: str) -> int:
        with self._connection() as conn:
            return roundtable_repo_dao.get_next_roundtable_turn_seq(conn, session_id)

    def list_guru_profiles(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return roundtable_repo_dao.list_roundtable_guru_profiles(conn)

    def upsert_guru_profiles(self, profiles: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        with self._connection(write=True) as conn:
            return roundtable_repo_dao.upsert_roundtable_guru_profiles(conn, profiles)

    def reset_guru_profiles(self, speaker_id: Optional[str] = None) -> None:
        with self._connection(write=True) as conn:
            roundtable_repo_dao.reset_roundtable_guru_profiles(conn, speaker_id=speaker_id)


class SqliteDatabaseHealthAdapter(_SqliteAdapterBase, DatabaseHealthPort):
    """Concrete SQLite adapter implementing DatabaseHealthPort with guaranteed connection closing."""

    def ping(self) -> bool:
        with self._connection() as conn:
            conn.execute("SELECT 1").fetchone()
            return True


class SqliteDataHealthAdapter(_SqliteAdapterBase, DataHealthStorePort):
    """States and daily totals of outside sources; several programs may add to them at once."""

    def add(self, reports: Sequence[Report], day_of: Callable[[Report], date], keep_from: date) -> None:
        totals = Counter((r.dataset, day_of(r).isoformat(), r.outcome.value) for r in reports)
        with self._connection(write=True) as conn:
            stored = data_health_repo_dao.load_states(conn)
            changed: Dict[str, SourceState] = {}
            for r in reports:
                if r.dataset not in changed:
                    changed[r.dataset] = SourceState.from_dict(stored.get(r.dataset, {}))
                changed[r.dataset].apply(r)
            data_health_repo_dao.save_states(conn, {name: state.to_dict() for name, state in changed.items()})
            data_health_repo_dao.add_daily(conn, [(*key, times) for key, times in totals.items()])
            data_health_repo_dao.delete_daily_before(conn, keep_from.isoformat())

    def load_states(self) -> Dict[str, SourceState]:
        with self._connection() as conn:
            return {name: SourceState.from_dict(raw) for name, raw in data_health_repo_dao.load_states(conn).items()}

    def load_daily(self, since: date) -> Dict[str, Dict[str, Dict[str, int]]]:
        out: Dict[str, Dict[str, Dict[str, int]]] = {}
        with self._connection() as conn:
            for row in data_health_repo_dao.load_daily(conn, since.isoformat()):
                out.setdefault(row["dataset"], {}).setdefault(row["day"], {})[row["outcome"]] = row["times"]
        return out


class SqliteAiBudgetAdapter(_SqliteAdapterBase, AiBudgetPort):
    """The most the user wants to spend on AI in a month, in US dollars."""

    def load(self) -> Optional[Decimal]:
        with self._connection() as conn:
            usd = ai_budget_repo_dao.load(conn)
        return Decimal(usd) if usd is not None else None

    def save(self, usd: Optional[Decimal]) -> None:
        with self._connection(write=True) as conn:
            ai_budget_repo_dao.save(conn, None if usd is None else str(usd))


class SqliteNetWorthItemsAdapter(_SqliteAdapterBase, NetWorthItemsPort):
    """Assets and debts typed in by the user. Each call is one transaction."""

    def items(self) -> List[NetWorthItem]:
        amounts: Dict[str, List[DatedAmount]] = {}
        with self._connection() as conn:
            for row in net_worth_repo_dao.amounts(conn):
                weight = Decimal(row["gold_baht"]) if row["gold_baht"] is not None else None
                amount = DatedAmount(date.fromisoformat(row["day"]), Decimal(row["amount_thb"]), weight)
                amounts.setdefault(row["item_id"], []).append(amount)
            rows = net_worth_repo_dao.items(conn)
        return [
            NetWorthItem(
                item_id=r["item_id"], kind=r["kind"], name=r["name"], category=r["category"],
                amounts=tuple(amounts[r["item_id"]]),
                closed_on=date.fromisoformat(r["closed_on"]) if r["closed_on"] else None,
            )
            for r in rows if r["item_id"] in amounts  # one added between the two reads waits for the next
        ]

    def add(self, item: NetWorthItem) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.insert_item(conn, item.item_id, item.kind, item.name, item.category)
            for amount in item.amounts:
                self._put(conn, item.item_id, amount)

    def describe(self, item_id: str, name: str, category: str) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.describe(conn, item_id, name, category)

    @staticmethod
    def _put(conn: sqlite3.Connection, item_id: str, amount: DatedAmount) -> None:
        weight = None if amount.gold_baht is None else str(amount.gold_baht)
        net_worth_repo_dao.put_amount(conn, item_id, amount.day.isoformat(), str(amount.amount_thb), weight)

    def set_amount(self, item_id: str, amount: DatedAmount) -> None:
        with self._connection(write=True) as conn:
            self._put(conn, item_id, amount)

    def gold_prices(self) -> List[GoldPrice]:
        with self._connection() as conn:
            return [GoldPrice(date.fromisoformat(r["day"]), Decimal(r["buy_thb"])) for r in net_worth_repo_dao.gold_prices(conn)]

    def record_gold_price(self, price: GoldPrice) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.put_gold_price(conn, price.day.isoformat(), str(price.buy_thb))

    def remove_amount(self, item_id: str, day: date) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.delete_amount(conn, item_id, day.isoformat())

    def set_closed(self, item_id: str, day: Optional[date]) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.set_closed(conn, item_id, day.isoformat() if day else None)

    def delete(self, item_id: str) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.delete_item(conn, item_id)


def _prediction_row(p: Prediction) -> Sequence[Any]:
    return p.round_number, p.who, p.champion, p.below_monkey, p.made_at.isoformat()


def _number_json(value: Any) -> str:
    """Decimals as plain numbers; the ones kept this way have been rounded, so nothing is lost."""
    return json.dumps(value, ensure_ascii=False, default=lambda v: float(v) if isinstance(v, Decimal) else str(v))


def _exact_json(text: str) -> Any:
    return json.loads(text, parse_float=Decimal, parse_int=Decimal)


class SqliteArenaStoreAdapter(_SqliteAdapterBase, ArenaStorePort):
    """The simulated stock league. Each call is one transaction."""

    def latest_season(self) -> Optional[Season]:
        with self._connection() as conn:
            row = arena_repo_dao.latest_season(conn)
        return None if row is None else self._season(row)

    def seasons(self) -> List[Season]:
        with self._connection() as conn:
            return [self._season(row) for row in arena_repo_dao.seasons(conn)]

    @staticmethod
    def _season(row: sqlite3.Row) -> Season:
        return Season(
            id=row["season_id"],
            status=row["status"],
            practice=bool(row["practice"]),
            first_month=row["first_month"],
            rules=Rules.from_dict(json.loads(row["rules_json"])),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_run_at=datetime.fromisoformat(row["last_run_at"]) if row["last_run_at"] else None,
            last_error=row["last_error"],
            ai=AiSetup(**json.loads(row["ai_json"])) if row["ai_json"] else None,
        )

    def create_season(
        self, practice: bool, first_month: str, rules: Rules, contestants: Sequence[Contestant], now: datetime,
        ai: Optional[AiSetup] = None,
    ) -> Season:
        frozen = None if ai is None else json.dumps({"model": ai.model, "prompts": dict(ai.prompts)}, ensure_ascii=False)
        try:
            with self._connection(write=True) as conn:
                season_id = arena_repo_dao.insert_season(
                    conn, practice, first_month, json.dumps(rules.to_dict()), now.isoformat(), frozen
                )
                arena_repo_dao.insert(
                    conn, "arena_contestants", season_id,
                    [(i, c.id, c.name, c.kind, c.recipe) for i, c in enumerate(contestants)],
                )
        except sqlite3.IntegrityError as exc:
            raise SeasonConflictError("มีฤดูกาลที่กำลังแข่งอยู่แล้ว") from exc
        return Season(season_id, "active", practice, first_month, rules, now, ai=ai)

    def end_season(self, season_id: int, status: str, now: datetime) -> bool:
        with self._connection(write=True) as conn:
            return arena_repo_dao.end_season(conn, season_id, status, now.isoformat())

    def note_run(self, season_id: int, now: datetime, error: Optional[str]) -> None:
        with self._connection(write=True) as conn:
            arena_repo_dao.note_run(conn, season_id, now.isoformat(), error)

    def _rows(self, table: str, season_id: int) -> List[sqlite3.Row]:
        with self._connection() as conn:
            return arena_repo_dao.rows(conn, table, season_id)

    def contestants(self, season_id: int) -> List[Contestant]:
        return [
            Contestant(r["contestant_id"], r["name"], r["kind"], r["recipe"])
            for r in self._rows("arena_contestants", season_id)
        ]

    def rounds(self, season_id: int) -> List[Round]:
        return [
            Round(
                r["number"], r["month"], datetime.fromisoformat(r["submitted_at"]), date.fromisoformat(r["fill_on"]),
                date.fromisoformat(r["list_as_of"]), r["recipe_version"],
            )
            for r in self._rows("arena_rounds", season_id)
        ]

    def open_round(
        self, season_id: int, opened: Round, packet: RoundPacket, decisions: Sequence[Decision], guess: Prediction
    ) -> bool:
        def stocks(items: Sequence[Stock]) -> List[Dict[str, Any]]:
            return [
                {"symbol": s.symbol, "name": s.name, "sector": s.sector, "ranks": dict(s.ranks), "member_of": s.member_of}
                for s in items
            ]

        payload = {
            "pool": stocks(packet.pool),
            "outside_pool": stocks(packet.outside_pool),
            "random_books": packet.random_books,
            "random_seed": packet.random_seed,
        }
        with self._connection(write=True) as conn:
            months = {r["month"] for r in arena_repo_dao.rows(conn, "arena_rounds", season_id)}
            if opened.month in months or not arena_repo_dao.is_active(conn, season_id):
                return False
            arena_repo_dao.insert(conn, "arena_rounds", season_id, [(
                opened.number, opened.month, opened.submitted_at.isoformat(), opened.fill_on.isoformat(),
                opened.list_as_of.isoformat(), opened.recipe_version,
            )])
            arena_repo_dao.insert(
                conn, "arena_packets", season_id, [(opened.number, json.dumps(payload, ensure_ascii=False))]
            )
            arena_repo_dao.insert(conn, "arena_decisions", season_id, [
                (
                    d.round_number, d.contestant_id,
                    json.dumps([[p.symbol, str(p.weight), p.reason, p.hold, p.untouched] for p in d.picks], ensure_ascii=False),
                    d.seed, d.status,
                )
                for d in decisions
            ])
            arena_repo_dao.insert(conn, "arena_predictions", season_id, [_prediction_row(guess)])
        return True

    def predictions(self, season_id: int) -> List[Prediction]:
        return [
            Prediction(
                r["round_number"], r["who"], r["champion"], r["below_monkey"], datetime.fromisoformat(r["made_at"])
            )
            for r in self._rows("arena_predictions", season_id)
        ]

    def add_prediction(self, season_id: int, prediction: Prediction) -> bool:
        try:
            with self._connection(write=True) as conn:
                arena_repo_dao.insert(conn, "arena_predictions", season_id, [_prediction_row(prediction)])
        except sqlite3.IntegrityError:
            return False
        return True

    def take_lease(self, season_id: int, holder: str, now: datetime, until: datetime) -> bool:
        with self._connection(write=True) as conn:
            return arena_repo_dao.take_lease(
                conn, season_id, holder, *(t.astimezone(timezone.utc).isoformat() for t in (now, until))
            )

    def end_lease(self, season_id: int, holder: str) -> None:
        with self._connection(write=True) as conn:
            arena_repo_dao.end_lease(conn, season_id, holder)

    def preparation(self, season_id: int, day: date, part: Optional[str] = None) -> Dict[str, Any]:
        with self._connection() as conn:
            if part is None:
                found = arena_repo_dao.rows_of_day(conn, "arena_preparations", season_id, day.isoformat())
            else:
                found = arena_repo_dao.part_of_day(conn, season_id, day.isoformat(), part)
        return {r["part"]: _exact_json(r["payload_json"]) for r in found}

    def parts_named(self, season_id: int, day: date, prefix: str) -> Dict[str, Any]:
        with self._connection() as conn:
            found = arena_repo_dao.parts_named(conn, season_id, day.isoformat(), prefix)
        return {r["part"]: _exact_json(r["payload_json"]) for r in found}

    def add_request(self, season_id: int, day: date, part: str, payload: Mapping[str, Any]) -> bool:
        try:
            with self._connection(write=True) as conn:
                if not arena_repo_dao.is_active(conn, season_id):
                    return False
                arena_repo_dao.insert(conn, "arena_preparations", season_id, [(day.isoformat(), part, _number_json(payload))])
        except sqlite3.IntegrityError:
            return False
        return True

    def _insert_as_holder(
        self, season_id: int, holder: str, table: str, row: Sequence[Any], not_booked: Optional[str] = None
    ) -> None:
        try:
            with self._connection(write=True) as conn:
                if not arena_repo_dao.has_lease(conn, season_id, holder):
                    raise LeaseLostError("งานอีกชุดกำลังเตรียมรอบนี้อยู่")
                if not_booked is not None and (arena_repo_dao.last_day(conn, season_id) or "") >= not_booked:
                    raise LeaseLostError(f"ปิดบัญชีวันที่ {not_booked} ไปแล้ว คำสั่งนี้มาช้าเกินไป")
                arena_repo_dao.insert(conn, table, season_id, [row])
        except sqlite3.IntegrityError as exc:
            raise LeaseLostError("งานอีกชุดบันทึกขั้นนี้ไปแล้ว") from exc

    def save_preparation(self, season_id: int, holder: str, day: date, part: str, payload: Mapping[str, Any]) -> None:
        self._insert_as_holder(season_id, holder, "arena_preparations", (day.isoformat(), part, _number_json(payload)))

    def answers(self, season_id: int, day: date) -> List[AiAnswer]:
        with self._connection() as conn:
            found = arena_repo_dao.rows_of_day(conn, "arena_ai_answers", season_id, day.isoformat())
        return sorted(
            (
                AiAnswer(
                    r["contestant_id"], r["step"], r["attempt"], r["status"], datetime.fromisoformat(r["answered_at"]),
                    r["model"], _exact_json(r["content_json"]), json.loads(r["problems_json"]),
                )
                for r in found
            ),
            key=lambda a: (a.contestant_id, a.step, a.attempt),
        )

    def save_answer(self, season_id: int, holder: str, day: date, answer: AiAnswer) -> None:
        self._insert_as_holder(season_id, holder, "arena_ai_answers", (
            day.isoformat(), answer.contestant_id, answer.step, answer.attempt, answer.status,
            answer.answered_at.isoformat(), answer.model, _number_json(answer.content),
            json.dumps(list(answer.problems), ensure_ascii=False),
        ))

    def decisions(self, season_id: int) -> List[Decision]:
        return [
            Decision(
                r["round_number"], r["contestant_id"],
                tuple(Pick(symbol, Decimal(weight), *rest) for symbol, weight, *rest in json.loads(r["picks_json"])),
                r["seed"], r["status"],
            )
            for r in self._rows("arena_decisions", season_id)
        ]

    def announcements(self, season_id: int) -> List[Announcement]:
        return [
            Announcement(r["number"], r["title"], r["detail"], r["link"], datetime.fromisoformat(r["made_at"]))
            for r in self._rows("arena_announcements", season_id)
        ]

    def add_announcement(self, season_id: int, title: str, detail: str, link: str, now: datetime) -> Optional[Announcement]:
        with self._connection(write=True) as conn:
            if not arena_repo_dao.is_active(conn, season_id):
                return None
            number = len(arena_repo_dao.rows(conn, "arena_announcements", season_id)) + 1
            arena_repo_dao.insert(conn, "arena_announcements", season_id, [(number, title, detail, link, now.isoformat())])
        return Announcement(number, title, detail, link, now)

    def events(self, season_id: int) -> List[EventBatch]:
        found = []
        for r in self._rows("arena_events", season_id):
            raw = _exact_json(r["payload_json"])
            found.append(EventBatch(
                r["number"], r["round_number"], date.fromisoformat(r["day"]), datetime.fromisoformat(r["found_at"]),
                tuple(
                    Happening(**{
                        **h, "day": date.fromisoformat(h["day"]),
                        "number": None if h["number"] is None else int(h["number"]),
                        "facts": {name: Decimal(value) for name, value in h["facts"].items()},
                    })
                    for h in raw["happenings"]
                ),
                raw["missed"],
            ))
        return found

    def add_event(self, season_id: int, holder: str, batch: EventBatch) -> None:
        payload = {
            "missed": batch.missed,
            "happenings": [
                {
                    "kind": h.kind, "day": h.day.isoformat(), "symbol": h.symbol,
                    "facts": {name: str(value) for name, value in h.facts.items()},
                    "title": h.title, "detail": h.detail, "link": h.link, "number": h.number,
                }
                for h in batch.happenings
            ],
        }
        self._insert_as_holder(season_id, holder, "arena_events", (
            batch.number, batch.round_number, batch.day.isoformat(), batch.found_at.isoformat(), _number_json(payload),
        ))

    def event_answers(self, season_id: int) -> List[EventAnswer]:
        found = []
        for r in self._rows("arena_event_answers", season_id):
            raw = _exact_json(r["payload_json"])
            found.append(EventAnswer(
                r["event_number"], r["contestant_id"], r["status"], datetime.fromisoformat(r["answered_at"]),
                tuple(Change(s, Decimal(before), Decimal(after), why) for s, before, after, why in raw["changes"]),
                raw["why"], date.fromisoformat(r["fill_on"]) if r["fill_on"] else None, raw["cites"],
                None if raw["seed"] is None else int(raw["seed"]), raw["model"],
                tuple(Stock(s["symbol"], s["name"], s["sector"], {}, ()) for s in raw["stocks"]),
            ))
        return found

    def add_event_answer(self, season_id: int, holder: str, answer: EventAnswer) -> None:
        payload = {
            "changes": [[c.symbol, str(c.from_weight), str(c.to_weight), c.reason] for c in answer.changes],
            "why": answer.why, "cites": dict(answer.cites), "seed": answer.seed, "model": answer.model,
            "stocks": [{"symbol": s.symbol, "name": s.name, "sector": s.sector} for s in answer.stocks],
        }
        fill_on = answer.fill_on.isoformat() if answer.fill_on else None
        self._insert_as_holder(season_id, holder, "arena_event_answers", (
            answer.event_number, answer.contestant_id, answer.status, answer.answered_at.isoformat(), fill_on, _number_json(payload),
        ), not_booked=fill_on)

    def packets(self, season_id: int) -> Dict[int, RoundPacket]:
        def stocks(items: List[Dict[str, Any]]) -> List[Stock]:
            return [Stock(**{**s, "member_of": tuple(s["member_of"])}) for s in items]

        found = {}
        for r in self._rows("arena_packets", season_id):
            raw = json.loads(r["payload_json"])
            found[r["round_number"]] = RoundPacket(
                stocks(raw["pool"]), stocks(raw["outside_pool"]), raw["random_books"], raw["random_seed"]
            )
        return found

    def sessions(self, season_id: int) -> List[Session]:
        by_day: Dict[str, Dict[str, Bar]] = {}
        for r in self._rows("arena_prices", season_id):
            by_day.setdefault(r["day"], {})[r["symbol"]] = Bar(
                None if r["open"] is None else Decimal(r["open"]),
                Decimal(r["close"]), Decimal(r["dividend"]), Decimal(r["split"]),
            )
        return [Session(date.fromisoformat(day), bars) for day, bars in by_day.items()]

    def corrections(self, season_id: int) -> List[Correction]:
        return [
            Correction(
                r["symbol"], date.fromisoformat(r["ex_day"]), r["kind"], Decimal(r["amount"]),
                date.fromisoformat(r["booked_on"]),
            )
            for r in self._rows("arena_corrections", season_id)
        ]

    def settlements(self, season_id: int) -> List[Settlement]:
        return [
            Settlement(
                r["symbol"], Decimal(r["price"]), r["source"], datetime.fromisoformat(r["confirmed_at"]),
                date.fromisoformat(r["effective_on"]),
            )
            for r in self._rows("arena_settlements", season_id)
        ]

    def add_settlement(self, season_id: int, settlement: Settlement) -> bool:
        try:
            with self._connection(write=True) as conn:
                arena_repo_dao.insert(conn, "arena_settlements", season_id, [(
                    settlement.symbol, str(settlement.price), settlement.source,
                    settlement.confirmed_at.isoformat(), settlement.effective_on.isoformat(),
                )])
        except sqlite3.IntegrityError:
            return False
        return True

    def book(self, season_id: int, after: Optional[date], booking: Booking) -> bool:
        with self._connection(write=True) as conn:
            last = arena_repo_dao.last_day(conn, season_id)
            if last != (after.isoformat() if after else None) or not arena_repo_dao.is_active(conn, season_id):
                return False
            arena_repo_dao.insert(conn, "arena_prices", season_id, [
                (
                    s.day.isoformat(), symbol, None if bar.open is None else str(bar.open),
                    str(bar.close), str(bar.dividend), str(bar.split),
                )
                for s in booking.sessions for symbol, bar in s.bars.items()
            ])
            arena_repo_dao.insert(conn, "arena_corrections", season_id, [
                (c.symbol, c.ex_day.isoformat(), c.kind, str(c.amount), c.booked_on.isoformat())
                for c in booking.corrections
            ])
            arena_repo_dao.insert(conn, "arena_daily_values", season_id, [
                (d.day.isoformat(), name, str(d.value), str(d.cash)) for name, days in booking.values.items() for d in days
            ])
            seq = arena_repo_dao.next_seq(conn, season_id)
            trades = [(name, t) for name, made in booking.trades.items() for t in made]
            arena_repo_dao.insert(conn, "arena_trades", season_id, [
                (
                    seq + i, name, t.day.isoformat(), t.symbol, t.side, t.reason,
                    str(t.shares), str(t.price), str(t.cost),
                )
                for i, (name, t) in enumerate(trades)
            ])
            arena_repo_dao.insert(conn, "arena_random_values", season_id, [
                (day.isoformat(), json.dumps([str(v) for v in values])) for day, values in booking.random_values.items()
            ])
        return True

    def values(self, season_id: int) -> Dict[str, List[DayValue]]:
        found: Dict[str, List[DayValue]] = {}
        for r in self._rows("arena_daily_values", season_id):
            found.setdefault(r["contestant_id"], []).append(
                DayValue(date.fromisoformat(r["day"]), Decimal(r["value"]), Decimal(r["cash"]))
            )
        return found

    def trades(self, season_id: int) -> Dict[str, List[Trade]]:
        found: Dict[str, List[Trade]] = {}
        for r in self._rows("arena_trades", season_id):
            found.setdefault(r["contestant_id"], []).append(Trade(
                date.fromisoformat(r["day"]), r["symbol"], r["side"], r["reason"],
                Decimal(r["shares"]), Decimal(r["price"]), Decimal(r["cost"]),
            ))
        return found

    def random_values(self, season_id: int) -> Dict[date, List[Decimal]]:
        return {
            date.fromisoformat(r["day"]): [Decimal(v) for v in json.loads(r["values_json"])]
            for r in self._rows("arena_random_values", season_id)
        }


class SqliteNotebookLMWorkerStateAdapter(_SqliteAdapterBase):
    """Connection-bound worker state adapter backed by DbUnitOfWork/SQLite DAOs (zero api.state_db)."""

    def append_log(self, job_id: str, node: str, message: str) -> None:
        with self._connection(write=True) as conn:
            job_repo_dao.append_job_log(conn, job_id, node, message, role="reply", label=node)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = job_repo_dao.get_job(conn, job_id)
            return dict(row) if row is not None else None

    def get_card(self, card_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row is not None else None

    def mark_discord_events_sent(self, card_id: str, event_ids: List[str]) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.mark_discord_events_sent(conn, card_id, event_ids)


class SqliteNotificationOutboxAdapter(_SqliteAdapterBase):
    """Connection-bound transactional outbox adapter with BEGIN IMMEDIATE and CAS delivery fencing."""

    def enqueue(self, **kwargs: Any) -> Dict[str, Any]:
        from api.db.repositories import outbox_repository
        with self._connection(write=True) as conn:
            row = outbox_repository.enqueue_event(conn, **kwargs)
            return dict(row)

    def get(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        from api.db.repositories import outbox_repository
        with self._connection() as conn:
            row = outbox_repository.get_event(conn, idempotency_key)
            return dict(row) if row is not None else None

    def list_pending(self, limit: int = 100, max_attempts: int = 5) -> List[Dict[str, Any]]:
        from api.db.repositories import outbox_repository
        with self._connection() as conn:
            return [dict(row) for row in outbox_repository.list_pending(conn, limit=limit, max_attempts=max_attempts)]

    def claim_for_delivery(self, idempotency_key: str, max_attempts: int = 5) -> bool:
        from api.db.repositories import outbox_repository
        with self._connection(write=True) as conn:
            return outbox_repository.claim_for_delivery(conn, idempotency_key, max_attempts=max_attempts)

    def mark_sent(self, idempotency_key: str) -> None:
        from api.db.repositories import outbox_repository
        with self._connection(write=True) as conn:
            outbox_repository.mark_sent(conn, idempotency_key)

    def mark_skipped(self, idempotency_key: str, reason: str) -> None:
        from api.db.repositories import outbox_repository
        with self._connection(write=True) as conn:
            outbox_repository.mark_skipped(conn, idempotency_key, reason)

    def mark_failed(self, idempotency_key: str, error: str) -> None:
        from api.db.repositories import outbox_repository
        with self._connection(write=True) as conn:
            outbox_repository.mark_failed(conn, idempotency_key, error)


class SqliteNewsFunnelCardAdapter(_SqliteAdapterBase):
    """Connection-bound Kanban adapter for News Funnel approval cards (zero api.state_db)."""

    def upsert_open_card(self, card: Dict[str, Any]) -> Dict[str, Any]:
        with self._connection(write=True) as conn:
            row = kanban_repo_dao.upsert_open_card(conn, card)
            return dict(row)

    def list_cards(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return [dict(row) for row in kanban_repo_dao.list_kanban_cards(conn)]

    def find_open_card(self, flow: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM kanban_cards WHERE flow = ? AND column_name IN ('backlog', 'approval') "
                "ORDER BY created_at ASC LIMIT 1",
                (flow,),
            ).fetchone()
            return dict(row) if row is not None else None

    def create_card(self, card: Dict[str, Any]) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.create_kanban_card(
                conn=conn,
                card_id=str(card.get("card_id") or ""),
                title=str(card.get("title") or ""),
                column_name=str(card.get("column_name") or "backlog"),
                flow=str(card.get("flow") or "news_funnel"),
                prompt=str(card.get("prompt")) if card.get("prompt") is not None else None,
                source_key=str(card.get("source_key")) if card.get("source_key") is not None else None,
                scope=str(card.get("scope") or "both"),
                is_verified=bool(card.get("is_verified", True)),
            )

    def update_card(self, card_id: str, card: Dict[str, Any]) -> None:
        with self._connection(write=True) as conn:
            existing = kanban_repo_dao.get_kanban_card(conn, card_id)
            kanban_repo_dao.update_kanban_card(
                conn=conn,
                card_id=card_id,
                title=str(card.get("title") or (existing["title"] if existing else "")),
                prompt=str(card.get("prompt")) if card.get("prompt") is not None else (existing["prompt"] if existing else None),
                flow=str(card.get("flow") or (existing["flow"] if existing else "news_funnel")),
                scope=str(card.get("scope") or (existing["scope"] if existing else "both")),
            )

