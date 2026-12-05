"""Session-scoped checklist store preserved across Hermes Advisor context compressions."""
from __future__ import annotations

from collections import OrderedDict
import contextvars
from datetime import datetime, timezone
import threading
from typing import Any

from core.sandbox.models import AdvisorTodoItem

ACTIVE_ADVISOR_SESSION_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "active_advisor_session_id", default="default"
)

_VALID_STATUSES = frozenset({"pending", "in_progress", "completed", "cancelled"})


class AdvisorTodoStore:
    """Thread-safe session-scoped todo checklist manager."""

    MAX_SESSIONS = 32

    def __init__(self) -> None:
        self._sessions: OrderedDict[str, list[AdvisorTodoItem]] = OrderedDict()
        self._lock = threading.Lock()

    def write(self, session_id: str, items: list[dict[str, Any]]) -> list[AdvisorTodoItem]:
        sid = session_id or "default"
        now_iso = datetime.now(timezone.utc).isoformat()
        normalized: list[AdvisorTodoItem] = []
        for idx, raw in enumerate(items[:25], start=1):
            if not isinstance(raw, dict):
                continue
            content = str(raw.get("content") or "").strip()
            if not content:
                continue
            status = str(raw.get("status") or "pending").strip().lower()
            if status not in _VALID_STATUSES:
                status = "pending"
            item_id = str(raw.get("id") or f"t{idx}").strip()
            normalized.append(
                AdvisorTodoItem(
                    id=item_id,
                    content=content[:300],
                    status=status,
                    updated_at=now_iso,
                )
            )
        with self._lock:
            self._sessions[sid] = normalized
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.MAX_SESSIONS:
                self._sessions.popitem(last=False)
        return normalized

    def read(self, session_id: str, include_completed: bool = True) -> list[AdvisorTodoItem]:
        sid = session_id or "default"
        with self._lock:
            items = list(self._sessions.get(sid, []))
        if include_completed:
            return items
        return [it for it in items if it.status in ("pending", "in_progress")]

    def format_for_injection(self, session_id: str) -> str:
        items = self.read(session_id, include_completed=True)
        active = [it for it in items if it.status in ("pending", "in_progress")]
        if not active:
            return ""
        completed_count = sum(1 for it in items if it.status == "completed")
        lines = ["[Active Task Checklist]"]
        for it in active:
            lines.append(f"- ({it.id}) [{it.status}] {it.content}")
        if completed_count:
            lines.append(f"({completed_count} completed item(s))")
        return "\n".join(lines)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id or "default", None)


ADVISOR_TODO_STORE = AdvisorTodoStore()
