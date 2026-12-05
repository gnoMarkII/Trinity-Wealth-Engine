"""Application service for Manager Chat orchestration and session lifecycles."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import AsyncIterator, Optional, Sequence
from core.sandbox.models import (
    AdvisorChatMessage,
    AdvisorSessionSummary,
    SandboxStateSnapshot,
)
from application.manager.ports import (
    AdvisorSessionRepoPort,
    AdvisorStreamEnginePort,
    SandboxAdapterPort,
)

log = logging.getLogger(__name__)


class ManagerChatService:
    """Orchestrates conversations with Trinity AI Advisor."""

    def __init__(
        self,
        session_repo: AdvisorSessionRepoPort,
        sandbox_adapter: SandboxAdapterPort,
        stream_engine: AdvisorStreamEnginePort,
    ) -> None:
        self._session_repo = session_repo
        self._sandbox_adapter = sandbox_adapter
        self._stream_engine = stream_engine
        self._session_locks: dict[str, asyncio.Lock] = {}

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        if len(self._session_locks) > 256:
            for sid in [k for k, lk in list(self._session_locks.items()) if not lk.locked()][:128]:
                self._session_locks.pop(sid, None)
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    def list_sessions(self, limit: int = 30) -> list[AdvisorSessionSummary]:
        return self._session_repo.list_sessions(limit=limit)

    def create_session(
        self, title: str = "บทสนทนาใหม่", session_id: Optional[str] = None
    ) -> AdvisorSessionSummary:
        return self._session_repo.create_session(title=title, session_id=session_id)

    def get_session(self, session_id: str) -> Optional[AdvisorSessionSummary]:
        return self._session_repo.get_session(session_id)

    def get_messages(self, session_id: str) -> list[AdvisorChatMessage]:
        return self._session_repo.get_messages(session_id)

    async def stream_turn(
        self,
        session_id: str,
        user_message: str,
        context_refs: Sequence[str] = (),
    ) -> AsyncIterator[str]:
        """Record user message, stream model response, and record assistant message on completion."""
        async with self._get_session_lock(session_id):
            stripped = user_message.strip()
            if stripped.lower() == "/undo":
                removed = 0
                if hasattr(self._session_repo, "delete_last_turn"):
                    removed = self._session_repo.delete_last_turn(session_id)
                if removed > 0:
                    yield f"↩️ ย้อนกลับเทิร์นล่าสุดเรียบร้อยแล้ว (ลบ {removed} ข้อความ)"
                else:
                    yield "ไม่มีเทิร์นก่อนหน้าสำหรับย้อนกลับในเซสชันนี้ครับ"
                return

            session = self._session_repo.get_session(session_id)
            first_line = stripped.splitlines()[0][:40] if stripped else "คำถามใหม่"
            if session is None:
                # Auto-create session if it doesn't exist, using requested session_id
                self._session_repo.create_session(title=first_line, session_id=session_id)
            elif session.title == "บทสนทนาใหม่" and first_line:
                # Auto-rename session on first message
                self._session_repo.update_session_title(session_id=session_id, title=first_line)

            # 1. Fetch prior history before recording the new turn
            history = self._session_repo.get_messages(session_id)

            # 2. Record user message
            self._session_repo.append_message(
                session_id=session_id,
                role="user",
                content=user_message,
                citations=context_refs,
            )

            # 3. Stream tokens from inference engine with history and context
            full_response_chunks: list[str] = []
            stream_failed = False
            try:
                async for chunk in self._stream_engine.stream_reply(
                    session_id=session_id,
                    user_message=user_message,
                    context_refs=context_refs,
                    history=history,
                ):
                    full_response_chunks.append(chunk)
                    yield chunk
            except Exception:
                stream_failed = True
                raise
            finally:
                full_response = "".join(full_response_chunks).strip()
                if full_response and not stream_failed:
                    self._session_repo.append_message(
                        session_id=session_id,
                        role="assistant",
                        content=full_response,
                        citations=context_refs,
                    )

    def get_last_message(self, session_id: str) -> Optional[AdvisorChatMessage]:
        messages = self._session_repo.get_messages(session_id)
        return messages[-1] if messages else None

    def pop_dispatched_jobs(self, session_id: str) -> list[dict[str, str]]:
        if hasattr(self._stream_engine, "pop_dispatched_jobs"):
            return self._stream_engine.pop_dispatched_jobs(session_id)
        return []

    def pop_evolution_events(self, session_id: str) -> list[dict[str, str]]:
        if hasattr(self._stream_engine, "pop_evolution_events"):
            return self._stream_engine.pop_evolution_events(session_id)
        return []

    def pop_tool_activities(self, session_id: str) -> list[dict[str, str]]:
        if hasattr(self._stream_engine, "pop_tool_activities"):
            return self._stream_engine.pop_tool_activities(session_id)
        return []

    def get_sandbox_state(self) -> SandboxStateSnapshot:
        return self._sandbox_adapter.get_snapshot()

    @staticmethod
    def _validate_skill_name(skill_name: str) -> str:
        clean = str(skill_name or "").strip()
        if not clean or ".." in clean or "/" in clean or "\\" in clean or not re.match(r"^[A-Za-z0-9_\-]{1,80}$", clean):
            raise ValueError(f"Invalid skill_name: {skill_name!r}")
        return clean

    def promote_skill(self, skill_name: str) -> bool:
        """Promote a quarantined skill to active status."""
        return self._sandbox_adapter.promote_quarantined_skill(self._validate_skill_name(skill_name))

    def pin_skill(self, skill_name: str, pinned: bool = True) -> bool:
        """Pin or unpin an active skill to exempt it from curation archival."""
        safe_name = self._validate_skill_name(skill_name)
        if hasattr(self._sandbox_adapter, "pin_skill"):
            return self._sandbox_adapter.pin_skill(safe_name, pinned=pinned)
        return False

    def restore_skill(self, skill_name: str) -> bool:
        """Restore an archived skill back to active status."""
        safe_name = self._validate_skill_name(skill_name)
        if hasattr(self._sandbox_adapter, "restore_archived_skill"):
            return self._sandbox_adapter.restore_archived_skill(safe_name)
        return False

