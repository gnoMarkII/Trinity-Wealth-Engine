"""Runs and outbox of the earnings call workflow."""
from typing import Optional

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.earnings_call_outbox_repository as earnings_call_outbox_repo_dao
import api.db.repositories.earnings_call_repository as earnings_call_repo_dao
from application.earnings_call.dto import ClaimDTO, EarningsCallOutboxEventDTO, EarningsCallRunDTO, LeaseDTO
from application.earnings_call.errors import EarningsCallLeaseExpiredError, EarningsCallRunNotReadyError
from application.earnings_call.ports import EarningsCallWorkflowPort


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
