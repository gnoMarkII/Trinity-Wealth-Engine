"""Macro NotebookLM Research Export Application Service.

Hexagonal Architecture Invariant:
Depends solely on domain protocols defined in application.macro.notebooklm_export_ports.
Does NOT import database connections, frameworks, or concrete adapters directly.
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from application.macro.notebooklm_export_ports import (
    MacroCorpusReaderPort,
    MacroCorpusSnapshot,
    MacroExportBundlePort,
    MacroExportDispatchPort,
    MacroExportPipelinePort,
    MacroExportRecord,
    MacroExportRepositoryPort,
)

log = logging.getLogger(__name__)


class MacroNotebookLMExportService:
    """Coordinates Macro research bundle preparation, deduplication, and export execution."""

    def __init__(
        self,
        corpus_reader: MacroCorpusReaderPort,
        bundle_builder: MacroExportBundlePort,
        repo: MacroExportRepositoryPort,
        dispatcher: MacroExportDispatchPort,
        pipeline: Optional[MacroExportPipelinePort] = None,
    ) -> None:
        self._corpus_reader = corpus_reader
        self._bundle_builder = bundle_builder
        self._repo = repo
        self._dispatcher = dispatcher
        self._pipeline = pipeline

    def request_export(self, mode: str = "all_retained") -> MacroExportRecord:
        """Capture current macro corpus, generate frozen bundle, and dispatch export."""
        if mode != "all_retained":
            raise ValueError(f"Unsupported export mode: '{mode}'. Only 'all_retained' is allowed.")

        # 1. Capture snapshot and build bundle with deterministic content hash
        snapshot = self._corpus_reader.capture_snapshot()
        preliminary_id = f"macro_export_{uuid.uuid4().hex[:12]}"
        bundle_dir, content_hash, inventory = self._bundle_builder.build_bundle(preliminary_id, snapshot)

        # 2. Idempotency Check: if identical content hash is already active or ready, reuse it
        existing = self._repo.get_by_content_hash(content_hash)
        if existing is not None and existing.state in (
            "queued",
            "preparing",
            "uploading",
            "verifying",
            "ready",
            "ready_with_warnings",
        ):
            try:
                if hasattr(self._bundle_builder, "cleanup_bundle"):
                    self._bundle_builder.cleanup_bundle(
                        bundle_dir, keep_manifest_path=existing.manifest_path
                    )
            except Exception:
                pass
            if existing.state in ("ready", "ready_with_warnings"):
                # Transition to 'queued' BEFORE dispatch so the worker CAS fence succeeds reliably
                queued_rec = self._repo.update_state(
                    export_id=existing.export_id, state="queued", stage="revalidating",
                )
                try:
                    job_id = self._dispatcher.dispatch(
                        instruction=existing.export_id, card_id=None,
                        flow="macro_notebooklm", scope="both",
                    )
                except Exception as exc:
                    self._repo.update_state(
                        export_id=existing.export_id,
                        state="failed",
                        stage="dispatch_failed",
                        error_code="dispatch_error",
                        error_message=str(exc),
                    )
                    raise
                updated = self._update_dispatched_job_id(existing.export_id, stage="revalidating", job_id=job_id)
                return updated or queued_rec or existing
            if existing.state == "queued" and not existing.job_id:
                try:
                    job_id = self._dispatcher.dispatch(
                        instruction=existing.export_id,
                        card_id=None,
                        flow="macro_notebooklm",
                        scope="both",
                    )
                except Exception as exc:
                    self._repo.update_state(
                        export_id=existing.export_id,
                        state="failed",
                        stage="dispatch_failed",
                        error_code="dispatch_error",
                        error_message=str(exc),
                    )
                    raise
                updated = self._update_dispatched_job_id(existing.export_id, stage="dispatched", job_id=job_id)
                return self._reconcile_with_manifest(updated or existing)
            return self._reconcile_with_manifest(existing)

        # 3. Create new durable export record (recover cleanly from concurrent TOCTOU duplicate create)
        export_id = preliminary_id
        request_key = f"macro_notebooklm:{content_hash}"
        record = MacroExportRecord(
            export_id=export_id,
            request_key=request_key,
            content_hash=content_hash,
            job_id=None,
            state="queued",
            stage="bundle_frozen",
            snapshot_at=snapshot.snapshot_at,
            strategy_report_id=snapshot.strategy_report_id,
            notebook_id=None,
            notebook_url=None,
            manifest_path=str(bundle_dir / "manifest.json"),
            inventory=inventory,
            warnings=snapshot.metadata.get("warnings", []),
            error_code=None,
            error_message=None,
            created_at=time.time(),
            updated_at=time.time(),
        )
        try:
            created_record = self._repo.create(record)
        except Exception:
            raced = self._repo.get_by_content_hash(content_hash)
            if raced is not None:
                try:
                    if hasattr(self._bundle_builder, "cleanup_bundle"):
                        self._bundle_builder.cleanup_bundle(bundle_dir, keep_manifest_path=raced.manifest_path)
                except Exception:
                    pass
                return self._reconcile_with_manifest(raced)
            raise

        # 4. Dispatch to background queue (with Saga compensating failure state if dispatch raises)
        try:
            job_id = self._dispatcher.dispatch(
                instruction=export_id,
                card_id=None,
                flow="macro_notebooklm",
                scope="both",
            )
        except Exception as exc:
            self._repo.update_state(
                export_id=export_id,
                state="failed",
                stage="dispatch_failed",
                error_code="dispatch_error",
                error_message=str(exc),
            )
            raise

        updated = self._update_dispatched_job_id(export_id, stage="dispatched", job_id=job_id)
        return updated or created_record

    def _update_dispatched_job_id(
        self, export_id: str, *, stage: str, job_id: str
    ) -> Optional[MacroExportRecord]:
        """Record dispatched job_id via CAS guard so an already-uploading worker state is never clobbered."""
        try:
            return self._repo.update_state(
                export_id=export_id,
                state="queued",
                stage=stage,
                job_id=job_id,
                expected_states=("queued", "preparing", "retrying"),
            )
        except TypeError:
            current = self._repo.get_by_id(export_id)
            if current is not None and current.state not in ("queued", "preparing", "retrying"):
                return current
            return self._repo.update_state(
                export_id=export_id,
                state="queued",
                stage=stage,
                job_id=job_id,
            )

    def get_export(self, export_id: str) -> Optional[MacroExportRecord]:
        """Fetch export record by ID, reconciling with on-disk manifest progress."""
        record = self._repo.get_by_id(export_id)
        if record is None:
            return None
        return self._reconcile_with_manifest(record)

    def get_latest_export(self) -> Optional[MacroExportRecord]:
        """Fetch latest export record, reconciling with on-disk manifest progress."""
        record = self._repo.get_latest()
        if record is None:
            return None
        return self._reconcile_with_manifest(record)

    def retry_export(self, export_id: str) -> MacroExportRecord:
        """Retry a failed or partial export from its existing frozen bundle."""
        record = self._repo.get_by_id(export_id)
        if record is None:
            raise LookupError(f"Macro export '{export_id}' not found")

        # If already in flight, return without duplicate dispatch
        if record.state in ("queued", "uploading", "verifying"):
            return record

        # Transition to 'queued' BEFORE dispatch so the worker CAS fence succeeds
        queued_rec = self._repo.update_state(
            export_id=export_id,
            state="queued",
            stage="retrying",
            error_code=None,
            error_message=None,
        )
        try:
            job_id = self._dispatcher.dispatch(
                instruction=export_id,
                card_id=None,
                flow="macro_notebooklm",
                scope="both",
            )
        except Exception as exc:
            self._repo.update_state(
                export_id=export_id,
                state="failed",
                stage="dispatch_failed",
                error_code="dispatch_error",
                error_message=str(exc),
            )
            raise

        updated = self._update_dispatched_job_id(export_id, stage="retrying", job_id=job_id)
        return updated or queued_rec or record

    async def execute_worker_job(
        self,
        job_id: str,
        instruction: str,
        on_step: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        """Executed by background worker for flow='macro_notebooklm'."""
        export_id = instruction.strip()
        record = self._repo.get_by_id(export_id)
        if record is None:
            raise LookupError(f"Export record '{export_id}' not found for job '{job_id}'")

        if not self._pipeline:
            raise RuntimeError("MacroExportPipelinePort is not configured on this worker")

        # Optimistic CAS execution fence prevents duplicate concurrent uploads
        claim_fn = getattr(self._repo, "claim_for_execution", None)
        if callable(claim_fn):
            claimed = claim_fn(export_id=export_id, job_id=job_id)
            if claimed is None:
                log.warning(
                    "MACRO_EXPORT_FENCE | export_id=%s job_id=%s | skipped_already_claimed_or_terminal",
                    export_id,
                    job_id,
                )
                return
            if not isinstance(claimed, MacroExportRecord):
                self._repo.update_state(
                    export_id=export_id,
                    state="uploading",
                    stage="uploading_sources",
                    job_id=job_id,
                )
        else:
            self._repo.update_state(
                export_id=export_id,
                state="uploading",
                stage="uploading_sources",
                job_id=job_id,
            )

        resolve_fn = getattr(self._bundle_builder, "resolve_bundle_dir", None)
        bundle_dir: Optional[Path] = None
        if callable(resolve_fn):
            resolved = resolve_fn(record.manifest_path)
            if isinstance(resolved, Path):
                bundle_dir = resolved
            elif resolved is None:
                bundle_dir = None
            elif record.manifest_path:
                # Bare test MagicMock returning non-Path sentinel
                bundle_dir = Path(record.manifest_path).parent
        elif record.manifest_path:
            bundle_dir = Path(record.manifest_path).parent

        if bundle_dir is None:
            self._repo.update_state(
                export_id=export_id,
                state="failed",
                stage="error",
                error_code="bundle_missing",
                error_message=f"Export bundle directory not found for manifest: {record.manifest_path}",
            )
            return

        try:
            result = await self._pipeline.execute_export(
                export_id=export_id,
                bundle_dir=bundle_dir,
                on_step=on_step,
            )
            final_status = result.get("status", "failed")
            stage = "completed" if final_status in ("ready", "ready_with_warnings") else "partial"
            self._repo.update_state(
                export_id=export_id,
                state=final_status,
                stage=stage,
                notebook_id=result.get("notebook_id"),
                notebook_url=result.get("notebook_url"),
            )
        except Exception as exc:
            self._repo.update_state(
                export_id=export_id,
                state="failed",
                stage="error",
                error_code="pipeline_error",
                error_message=str(exc),
            )
            raise

    def execute_sync(
        self,
        job_id: str,
        instruction: str,
        on_step: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        """Synchronous runner for worker thread execution."""
        import asyncio

        asyncio.run(self.execute_worker_job(job_id=job_id, instruction=instruction, on_step=on_step))

    def _reconcile_with_manifest(self, record: MacroExportRecord) -> MacroExportRecord:
        """Syncs the in-memory/DB record with on-disk manifest via bundle port if available."""
        if record.state == "queued" and record.stage in ("dispatched", "retrying", "revalidating"):
            return record
        if not record.manifest_path:
            return record
        read_fn = getattr(self._bundle_builder, "read_manifest", None)
        if not callable(read_fn):
            return record

        try:
            data = read_fn(record.manifest_path)
            if not isinstance(data, dict):
                return record
            m_status = data.get("status")
            m_nb_id = data.get("notebook_id")
            m_nb_url = data.get("notebook_url")

            needs_update = False
            state = record.state
            if m_status and m_status != record.state and record.state != "failed":
                state = m_status
                needs_update = True
            nb_id = record.notebook_id or m_nb_id
            nb_url = record.notebook_url or m_nb_url
            if nb_id != record.notebook_id or nb_url != record.notebook_url:
                needs_update = True

            if needs_update:
                updated = self._repo.update_state(
                    export_id=record.export_id,
                    state=state,
                    stage="updated_from_manifest",
                    notebook_id=nb_id,
                    notebook_url=nb_url,
                )
                if updated:
                    return updated
        except Exception:
            pass
        return record
