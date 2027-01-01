"""Jobs, Kanban cards and the NotebookLM exports."""
from typing import Optional

from fastapi import Request

from api.composition.entrance import wiring
from api.db.adapters import (
    SqliteJobRepositoryAdapter,
    SqliteKanbanRepositoryAdapter,
    SqliteNotebookLMCardRepositoryAdapter,
    SqliteNotebookLMJobRepositoryAdapter,
)
from application.jobs.service import JobApplicationService
from application.kanban.service import KanbanApplicationService
from application.notebooklm.bootstrap import build_notebooklm_service
from application.notebooklm.ports import NotebookLMBinaryPort, NotebookLMDispatchPort
from application.notebooklm.service import NotebookLMApplicationService, NotebookLMPreflightError
from tools.content.notebooklm.adapters.filesystem import (
    FilesystemManifestAdapter,
    FilesystemSourceCatalogAdapter,
)


def get_job_service() -> JobApplicationService:
    """Dependency provider for JobApplicationService."""
    return JobApplicationService(repo=SqliteJobRepositoryAdapter())


def get_kanban_service() -> KanbanApplicationService:
    """Dependency provider for KanbanApplicationService."""
    return KanbanApplicationService(repo=SqliteKanbanRepositoryAdapter())


class _JobQueueDispatchAdapter(NotebookLMDispatchPort):
    def __init__(self, queue) -> None:
        self._queue = queue

    def dispatch(
        self,
        instruction: str,
        card_id: Optional[str] = None,
        flow: str = "notebooklm",
        scope: str = "both",
    ) -> str:
        if self._queue is None:
            raise RuntimeError("NotebookLM job queue is not running")
        return self._queue.dispatch(instruction, card_id, flow=flow, scope=scope)


class _NotebookLMBinaryAdapter(NotebookLMBinaryPort):
    def __init__(self, checker) -> None:
        self._checker = checker

    def check_available(self) -> None:
        try:
            self._checker()
        except Exception as exc:
            # Translate the concrete CLI adapter's exception into an
            # application-owned error before it crosses the port boundary.
            raise NotebookLMPreflightError(str(exc)) from exc


def get_notebooklm_service(request: Request) -> NotebookLMApplicationService:
    """Dependency provider for NotebookLMApplicationService."""
    return build_notebooklm_service(
        repo=SqliteNotebookLMJobRepositoryAdapter(),
        source_catalog=FilesystemSourceCatalogAdapter(wiring().NOTEBOOKLM_SOURCES_DIR),
        manifest_port=FilesystemManifestAdapter(),
        card_repo=SqliteNotebookLMCardRepositoryAdapter(),
        dispatcher=wiring()._JobQueueDispatchAdapter(getattr(request.app.state, "notebooklm_job_queue", None)),
        binary=wiring()._NotebookLMBinaryAdapter(wiring().check_binary_available),
    )


def get_macro_notebooklm_export_service(
    request: Request,
) -> "MacroNotebookLMExportService":
    """Dependency provider for MacroNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return wiring().build_macro_notebooklm_export_service(queue=queue)


def get_equity_notebooklm_export_service(
    request: Request,
) -> "EquityNotebookLMExportService":
    """Dependency provider for EquityNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return wiring().build_equity_notebooklm_export_service(queue=queue)


def get_pvd_notebooklm_export_service(
    request: Request,
) -> "PvdNotebookLMExportService":
    """Dependency provider for PvdNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return wiring().build_pvd_notebooklm_export_service(queue=queue)
