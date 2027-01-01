"""Talks with the advisor, signed-off reviews, and what the user decided or entered for a thesis."""
import json
from typing import Any, Dict, Optional, Sequence
import uuid

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.advisor_chat_repository as advisor_chat_repo_dao
from application.manager.ports import AdvisorSessionRepoPort, PMReviewSignoffRepoPort
from application.thesis.ports import ThesisExceptionStorePort
from core.sandbox.models import AdvisorChatMessage, AdvisorSessionSummary
import tools.thesis.thesis_sqlite_dao as thesis_sqlite_dao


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
