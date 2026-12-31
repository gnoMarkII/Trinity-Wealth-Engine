"""How the macro and the equity export follow a job that another worker carries on."""
from __future__ import annotations

from typing import Any, Generic, Optional, TypeVar

RecordT = TypeVar("RecordT")


class ExportTracking(Generic[RecordT]):
    """Shared by services that keep their records in ``_repo`` and their files with ``_bundle_builder``."""

    _repo: Any
    _bundle_builder: Any

    def _update_dispatched_job_id(
        self, export_id: str, *, stage: str, job_id: str
    ) -> Optional[RecordT]:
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

    def _reconcile_with_manifest(self, record: RecordT) -> RecordT:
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
