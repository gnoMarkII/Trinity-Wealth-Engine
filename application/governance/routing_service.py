"""Application service for Six-Condition Task Routing Governance (Chapter 1 & Lab 1).

Architecture Rule (Layer 2 - Application):
Coordinates domain models (WorkShape, ExecutionSurface, evaluate_task_route).
Delegates reconstructable routing record persistence to JsonDirectoryStorePort.
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional

from application.storage.ports import JsonDirectoryStorePort
from core.governance.task_router import (
    ExecutionSurface,
    TaskRouteRecord,
    TaskRoutingContext,
    WorkShape,
    evaluate_task_route,
)

log = logging.getLogger(__name__)

_SAFE_TASK_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_task_filename(task_id: str) -> str:
    cleaned = _SAFE_TASK_ID_RE.sub("_", str(task_id or "").strip()).strip("._-")
    if not cleaned:
        cleaned = "unknown_task"
    return f"task_route_{cleaned[:100]}.json"


class TaskRoutingGovernanceService:
    """Pre-flight governance service evaluating tasks before dispatch to AI, tools, or PM."""

    def __init__(self, audit_store: Optional[JsonDirectoryStorePort] = None) -> None:
        self._audit_store = audit_store
        self._in_memory_records: List[TaskRouteRecord] = []
        self._load_persisted_artifacts()

    def _load_persisted_artifacts(self) -> None:
        """Reloads persisted routing records via JsonDirectoryStorePort on service startup."""
        if self._audit_store is None:
            return
        for data in self._audit_store.list_records(pattern="task_route_*.json"):
            try:
                rec = TaskRouteRecord(
                    task_id=data["task_id"],
                    task_description=data["task_description"],
                    work_shape=WorkShape(data["work_shape"]),
                    selected_surface=ExecutionSurface(data["selected_surface"]),
                    authoritative_system=data["authoritative_system"],
                    reconstructable_artifact=data["reconstructable_artifact"],
                    rejection_gate=data["rejection_gate"],
                    reversal_condition=data["reversal_condition"],
                    rationale=data["rationale"],
                    status=data.get("status", "STOP"),
                    evaluated_at_utc=data.get("evaluated_at_utc", ""),
                )
                self._in_memory_records.append(rec)
            except Exception as e:
                log.warning("Could not parse persisted routing record: %s", e)

    def route_task(
        self,
        task_id: str,
        task_description: str,
        work_shape: WorkShape,
        context: Optional[TaskRoutingContext] = None,
        as_of_utc: Optional[str] = None,
        write_artifact: bool = True,
    ) -> TaskRouteRecord:
        """Evaluates the Six-Condition Test and records an immutable audit trail."""
        effective_ctx = context or TaskRoutingContext()
        record = evaluate_task_route(
            task_id=task_id,
            task_description=task_description,
            work_shape=work_shape,
            context=effective_ctx,
            as_of_utc=as_of_utc,
        )
        self._in_memory_records.append(record)

        if write_artifact:
            self._persist_routing_artifact(record)

        return record

    def list_routing_history(self) -> List[TaskRouteRecord]:
        """Returns the audit log of routed tasks."""
        return list(self._in_memory_records)

    def _persist_routing_artifact(self, record: TaskRouteRecord) -> None:
        """Atomically persists the routing decision record via JsonDirectoryStorePort."""
        if self._audit_store is None:
            return
        self._audit_store.save_record(_safe_task_filename(record.task_id), record.to_dict())
