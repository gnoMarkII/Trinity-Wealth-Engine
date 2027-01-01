"""NotebookLM: its jobs and cards, its worker, and the records of exported files."""
import json
import sqlite3
from typing import Any, Dict, List, Optional

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.equity_export_repository as equity_export_repo_dao
import api.db.repositories.job_repository as job_repo_dao
import api.db.repositories.kanban_repository as kanban_repo_dao
import api.db.repositories.macro_export_repository as macro_export_repo_dao
from application.equity.notebooklm_export_ports import EquityExportRecord, EquityExportRepositoryPort
from application.macro.notebooklm_export_ports import MacroExportRecord, MacroExportRepositoryPort
from application.notebooklm.ports import NotebookLMCardRepositoryPort, NotebookLMJobRepositoryPort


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
