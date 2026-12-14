"""PVD Allocation NotebookLM Research Export Application Service.

Hexagonal Architecture Invariant:
Depends solely on domain protocols defined in application.portfolio.pvd_notebooklm_export_ports.
Does NOT import database connections, frameworks, or concrete adapters directly.
"""
from __future__ import annotations

import logging
from pathlib import Path
import time
import uuid
from dataclasses import replace
from typing import Any, Callable, Dict, Optional

from application.portfolio.pvd_notebooklm_export_ports import (
    PvdCorpusReaderPort,
    PvdExportBundlePort,
    PvdExportDispatchPort,
    PvdExportPipelinePort,
    PvdExportRecord,
    PvdExportRepositoryPort,
)

log = logging.getLogger(__name__)


class PvdNotebookLMExportService:
    """Coordinates PVD Allocation research bundle preparation, deduplication, and NotebookLM export."""

    def __init__(
        self,
        corpus_reader: PvdCorpusReaderPort,
        bundle_builder: PvdExportBundlePort,
        repo: PvdExportRepositoryPort,
        dispatcher: PvdExportDispatchPort,
        pipeline: Optional[PvdExportPipelinePort] = None,
    ) -> None:
        self._corpus_reader = corpus_reader
        self._bundle_builder = bundle_builder
        self._repo = repo
        self._dispatcher = dispatcher
        self._pipeline = pipeline

    def request_export(
        self,
        portfolio_id: str = "default",
        mode: str = "all_retained",
    ) -> PvdExportRecord:
        """Capture current PVD allocation corpus, generate frozen bundle, and dispatch export."""
        if mode != "all_retained":
            raise ValueError(f"Unsupported export mode: '{mode}'. Only 'all_retained' is allowed.")

        pid = (portfolio_id or "default").strip() or "default"
        snapshot = self._corpus_reader.capture_snapshot(portfolio_id=pid)
        preliminary_id = f"pvd_export_{uuid.uuid4().hex[:12]}"
        bundle_dir, content_hash, inventory = self._bundle_builder.build_bundle(preliminary_id, snapshot)

        # Idempotency check by (portfolio_id, content_hash)
        existing = self._repo.get_by_content_hash(pid, content_hash)
        if existing is not None and existing.state in (
            "queued",
            "preparing",
            "uploading",
            "verifying",
            "ready",
            "ready_with_warnings",
        ):
            try:
                self._bundle_builder.cleanup_bundle(
                    bundle_dir, keep_manifest_path=existing.manifest_path
                )
            except Exception:
                pass
            if existing.state in ("ready", "ready_with_warnings"):
                queued_rec = self._repo.update_state(
                    export_id=existing.export_id,
                    state="queued",
                    stage="revalidating",
                )
                try:
                    job_id = self._dispatcher.dispatch(
                        instruction=existing.export_id,
                        card_id=None,
                        flow="pvd_notebooklm",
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
                updated = self._update_dispatched_job_id(existing.export_id, stage="revalidating", job_id=job_id)
                return updated or queued_rec or existing
            if existing.state == "queued" and not existing.job_id:
                try:
                    job_id = self._dispatcher.dispatch(
                        instruction=existing.export_id,
                        card_id=None,
                        flow="pvd_notebooklm",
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

        export_id = preliminary_id
        request_key = f"pvd_notebooklm:{pid}:{content_hash}"
        record = PvdExportRecord(
            export_id=export_id,
            portfolio_id=pid,
            request_key=request_key,
            content_hash=content_hash,
            job_id=None,
            state="queued",
            stage="bundle_frozen",
            snapshot_at=snapshot.snapshot_at,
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
            raced = self._repo.get_by_content_hash(pid, content_hash)
            if raced is not None:
                try:
                    self._bundle_builder.cleanup_bundle(bundle_dir, keep_manifest_path=raced.manifest_path)
                except Exception:
                    pass
                return self._reconcile_with_manifest(raced)
            raise

        try:
            job_id = self._dispatcher.dispatch(
                instruction=export_id,
                card_id=None,
                flow="pvd_notebooklm",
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
    ) -> Optional[PvdExportRecord]:
        """Record dispatched job_id via CAS guard so an already-uploading worker state is never clobbered."""
        return self._repo.update_state(
            export_id=export_id,
            state="queued",
            stage=stage,
            job_id=job_id,
            expected_states=("queued", "preparing", "retrying"),
        )

    def get_export(self, export_id: str) -> Optional[PvdExportRecord]:
        """Fetch export record by ID, reconciling with on-disk manifest progress."""
        record = self._repo.get_by_id(export_id)
        if record is None:
            return None
        return self._reconcile_with_manifest(record)

    def get_latest_export(self, portfolio_id: str = "default") -> Optional[PvdExportRecord]:
        """Fetch latest export record for a portfolio, reconciling with on-disk manifest progress."""
        pid = (portfolio_id or "default").strip() or "default"
        record = self._repo.get_latest(pid)
        if record is None:
            return None
        return self._reconcile_with_manifest(record)

    def retry_export(self, export_id: str) -> PvdExportRecord:
        """Retry a failed or partial export from its existing frozen bundle."""
        record = self._repo.get_by_id(export_id)
        if record is None:
            raise LookupError(f"PVD export '{export_id}' not found")

        if record.state in ("queued", "uploading", "verifying"):
            return record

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
                flow="pvd_notebooklm",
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
        """Executed by background worker for flow='pvd_notebooklm'."""
        export_id = instruction.strip()
        record = self._repo.get_by_id(export_id)
        if record is None:
            raise LookupError(f"PVD export record '{export_id}' not found for job '{job_id}'")

        if not self._pipeline:
            raise RuntimeError("PvdExportPipelinePort is not configured on this worker")

        claimed = self._repo.claim_for_execution(export_id=export_id, job_id=job_id)
        if claimed is None:
            log.warning(
                "PVD_EXPORT_FENCE | export_id=%s job_id=%s | skipped_already_claimed_or_terminal",
                export_id,
                job_id,
            )
            return

        bundle_dir = self._bundle_builder.resolve_bundle_dir(record.manifest_path)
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
            nb_title = f"PVD Allocation ({record.portfolio_id}) — {record.snapshot_at[:16]}"
            result = await self._pipeline.execute_export(
                export_id=export_id,
                bundle_dir=bundle_dir,
                title=nb_title,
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

    def _reconcile_with_manifest(self, record: PvdExportRecord) -> PvdExportRecord:
        """Syncs the record with on-disk manifest via bundle port without leaking filesystem I/O upward."""
        if not record.manifest_path:
            return record
        try:
            data = self._bundle_builder.read_manifest(record.manifest_path)
            if not isinstance(data, dict):
                return record

            inv_copy = dict(record.inventory or {})
            if isinstance(data.get("sources"), dict):
                inv_copy["manifest_sources"] = data["sources"]

            if record.state == "queued" and record.stage in ("dispatched", "retrying", "revalidating"):
                return replace(record, inventory=inv_copy)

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
                    return replace(updated, inventory=inv_copy)
            return replace(record, inventory=inv_copy)
        except Exception:
            return record
