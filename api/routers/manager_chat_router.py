"""REST & Clean SSE Streaming Router for Trinity AI Advisor (Manager Chat)."""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, List
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from api.auth import require_session
from api.dependencies import get_hermes_sync_service, get_manager_chat_service
from api.schemas.manager_chat import (
    AdvisorChatMessageDTO,
    AdvisorChatPromptRequest,
    AdvisorSessionDTO,
    AuditLogEntryDTO,
    CreateSessionRequest,
    HermesSyncStatusDTO,
    MemoryFilePreviewDTO,
    PinSkillRequest,
    SandboxStateSnapshotDTO,
    SkillManifestDTO,
)
from application.manager.hermes_sync_service import HermesSyncService
from application.manager.manager_chat_service import ManagerChatService

router = APIRouter(dependencies=[Depends(require_session)])


def _to_skill_dto(s: Any) -> SkillManifestDTO:
    return SkillManifestDTO(
        name=s.name,
        description=s.description,
        is_quarantined=s.is_quarantined,
        path=s.path,
        created_at=s.created_at,
        use_count=getattr(s, "use_count", 0),
        view_count=getattr(s, "view_count", 0),
        patch_count=getattr(s, "patch_count", 0),
        last_activity_at=getattr(s, "last_activity_at", ""),
        state=getattr(s, "state", "quarantined" if s.is_quarantined else "active"),
        pinned=getattr(s, "pinned", False),
        scripts=list(getattr(s, "scripts", ())),
        content_preview=getattr(s, "content_preview", ""),
    )


@router.get("/sessions", response_model=List[AdvisorSessionDTO])
def list_sessions(
    limit: int = 30,
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> List[AdvisorSessionDTO]:
    """Retrieve chat sessions ordered by latest activity."""
    sessions = chat_service.list_sessions(limit=limit)
    return [
        AdvisorSessionDTO(
            id=s.id,
            title=s.title,
            created_at=s.created_at,
            updated_at=s.updated_at,
            message_count=s.message_count,
        )
        for s in sessions
    ]


@router.post("/sessions", response_model=AdvisorSessionDTO, status_code=status.HTTP_201_CREATED)
def create_session(
    payload: CreateSessionRequest = CreateSessionRequest(),
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> AdvisorSessionDTO:
    """Create a new chat session."""
    session = chat_service.create_session(title=payload.title or "บทสนทนาใหม่")
    return AdvisorSessionDTO(
        id=session.id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=session.message_count,
    )


@router.get("/sessions/{session_id}/messages", response_model=List[AdvisorChatMessageDTO])
def get_messages(
    session_id: str,
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> List[AdvisorChatMessageDTO]:
    """Retrieve chat history for a session."""
    session = chat_service.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    messages = chat_service.get_messages(session_id)
    return [
        AdvisorChatMessageDTO(
            id=m.id,
            session_id=m.session_id,
            role=m.role,
            content=m.content,
            citations=list(m.citations),
            created_at=m.created_at,
        )
        for m in messages
    ]


@router.post("/sessions/{session_id}/stream")
async def stream_chat(
    session_id: str,
    payload: AdvisorChatPromptRequest,
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> StreamingResponse:
    """Stream advisor response turns via clean SSE events without technical telemetry noise."""

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for token_chunk in chat_service.stream_turn(
                session_id=session_id,
                user_message=payload.message,
                context_refs=payload.context_refs,
            ):
                data = json.dumps({"delta": token_chunk}, ensure_ascii=False)
                yield f"event: text_delta\ndata: {data}\n\n"

            # Emit tool activity & self-evolution telemetry events from current turn if any
            if hasattr(chat_service, "pop_tool_activities"):
                for act in chat_service.pop_tool_activities(session_id):
                    act_data = json.dumps(act, ensure_ascii=False)
                    yield f"event: tool_activity\ndata: {act_data}\n\n"

            if hasattr(chat_service, "pop_evolution_events"):
                for evo in chat_service.pop_evolution_events(session_id):
                    evo_data = json.dumps(evo, ensure_ascii=False)
                    yield f"event: evolution_notice\ndata: {evo_data}\n\n"

            # If any research jobs were dispatched during the turn, emit job_dispatched events
            for job in chat_service.pop_dispatched_jobs(session_id):
                job_data = json.dumps(job, ensure_ascii=False)
                yield f"event: job_dispatched\ndata: {job_data}\n\n"

            last_msg = chat_service.get_last_message(session_id)
            done_payload = json.dumps({
                "session_id": session_id,
                "message_id": last_msg.id if last_msg else "",
                "citations": list(last_msg.citations) if last_msg else payload.context_refs,
                "status": "completed",
            }, ensure_ascii=False)
            yield f"event: done\ndata: {done_payload}\n\n"
        except Exception as exc:
            err_data = json.dumps({"error": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {err_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sandbox/state", response_model=SandboxStateSnapshotDTO)
def get_sandbox_state(
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> SandboxStateSnapshotDTO:
    """Retrieve current state of files, skills, and memory in manager_sandbox/."""
    snapshot = chat_service.get_sandbox_state()
    return SandboxStateSnapshotDTO(
        memory_files=list(snapshot.memory_files),
        active_skills=[_to_skill_dto(s) for s in snapshot.active_skills],
        quarantined_skills=[_to_skill_dto(s) for s in snapshot.quarantined_skills],
        scratch_files_count=snapshot.scratch_files_count,
        last_audit_entry=snapshot.last_audit_entry,
        memory_previews=[
            MemoryFilePreviewDTO(
                filename=mp.filename,
                char_count=mp.char_count,
                char_limit=mp.char_limit,
                updated_at=mp.updated_at,
                preview=mp.preview,
            )
            for mp in getattr(snapshot, "memory_previews", ())
        ],
        archived_skills=[_to_skill_dto(s) for s in getattr(snapshot, "archived_skills", ())],
        recent_audit_entries=[
            AuditLogEntryDTO(
                ts=ae.ts,
                event=ae.event,
                summary=ae.summary,
                target=ae.target,
            )
            for ae in getattr(snapshot, "recent_audit_entries", ())
        ],
    )


@router.get("/hermes/sync-status", response_model=HermesSyncStatusDTO)
def get_hermes_sync_status(
    sync_service: HermesSyncService = Depends(get_hermes_sync_service),
) -> HermesSyncStatusDTO:
    """Check git status of upstream NousResearch/hermes-agent."""
    status_obj = sync_service.get_sync_status()
    return HermesSyncStatusDTO(
        is_installed=status_obj.is_installed,
        current_commit=status_obj.current_commit,
        upstream_commit=status_obj.upstream_commit,
        has_updates=status_obj.has_updates,
        last_synced_at=status_obj.last_synced_at,
    )


@router.post("/hermes/sync")
def trigger_hermes_sync(
    sync_service: HermesSyncService = Depends(get_hermes_sync_service),
) -> dict[str, Any]:
    """Pull upstream updates for NousResearch/hermes-agent."""
    success, output = sync_service.trigger_sync()
    return {"success": success, "output": output}


@router.post("/sandbox/skills/{skill_name}/promote")
def promote_skill(
    skill_name: str,
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> dict[str, Any]:
    """Promote a verified quarantined skill to active status."""
    success = chat_service.promote_skill(skill_name)
    if not success:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot promote skill '{skill_name}': not found in quarantine or failed safety check",
        )
    return {"success": True, "message": f"Skill '{skill_name}' successfully promoted to active"}


@router.post("/sandbox/skills/{skill_name}/pin")
def pin_skill(
    skill_name: str,
    payload: PinSkillRequest = PinSkillRequest(),
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> dict[str, Any]:
    """Pin or unpin an active sandbox skill so it is exempt from staleness archival."""
    success = chat_service.pin_skill(skill_name, pinned=payload.pinned)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Cannot update pin state for skill '{skill_name}': skill not found",
        )
    action = "pinned" if payload.pinned else "unpinned"
    return {"success": True, "pinned": payload.pinned, "message": f"Skill '{skill_name}' {action}"}


@router.post("/sandbox/skills/{skill_name}/restore")
def restore_skill(
    skill_name: str,
    chat_service: ManagerChatService = Depends(get_manager_chat_service),
) -> dict[str, Any]:
    """Restore an archived sandbox skill back to active status."""
    success = chat_service.restore_skill(skill_name)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Cannot restore skill '{skill_name}': not found in archive",
        )
    return {"success": True, "message": f"Skill '{skill_name}' restored to active"}

