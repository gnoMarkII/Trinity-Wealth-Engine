"""Jobs and the messages waiting to be delivered."""
from typing import Any, Dict, List, Optional

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.job_repository as job_repo_dao
from application.jobs.ports import JobRepositoryPort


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
