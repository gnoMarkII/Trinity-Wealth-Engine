"""HTTP adapter for durable Agent jobs.

All persistence is accessed through application services.  The queue object on
``app.state`` is an execution port; it is not used as a database service
locator.
"""
import asyncio
import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status as http_status
from fastapi.responses import StreamingResponse

from api.auth import require_session
from api.dependencies import get_hitl_approval_service, get_job_service, get_kanban_service
from api.schemas import ActiveAgentStatusDTO, JobOutputsDTO, JobStatusDTO, SpecialistOutputDTO, UnverifiedDraftSelection
from api.schemas.agents import DispatchRequest, ResumeRequest
from application.agents.hitl_service import (
    HitlApprovalConflictError,
    HitlApprovalService,
    HitlApprovalValidationError,
)
from application.jobs.service import JobApplicationService
from application.kanban.service import KanbanApplicationService

router = APIRouter(dependencies=[Depends(require_session)])

_POLL_INTERVAL_SECONDS = 1.0
_KEEPALIVE_POLL_TICKS = 15
_TERMINAL_STATUSES = ("done", "done_with_warnings", "done_with_errors", "error", "awaiting_approval")


def _status_to_dto(status: dict[str, Any]) -> JobStatusDTO:
    return JobStatusDTO(
        job_id=status["job_id"],
        status=status["status"],
        card_id=status.get("card_id"),
        error_message=status.get("error_message"),
        current_node=status.get("current_node"),
        interrupt_payload=status.get("interrupt_payload"),
        log_count=status.get("log_count", 0),
        created_at=status["created_at"],
        updated_at=status["updated_at"],
    )


def _outputs_to_dto(outputs) -> JobOutputsDTO:
    return JobOutputsDTO(
        job_id=outputs.job_id,
        status=outputs.status,
        executive_summary=outputs.executive_summary,
        executive_summary_created_at=outputs.executive_summary_created_at,
        specialists=[
            SpecialistOutputDTO(
                node_name=item.node_name,
                label=item.label,
                content=item.content,
                seq=item.seq,
                created_at=item.created_at,
            )
            for item in outputs.specialists
        ],
        last_seq=outputs.last_seq,
        error_message=outputs.error_message,
    )


@router.post("/api/agents/dispatch", response_model=JobStatusDTO, status_code=http_status.HTTP_202_ACCEPTED)
def dispatch_job(
    payload: DispatchRequest,
    request: Request,
    job_service: JobApplicationService = Depends(get_job_service),
    kanban_service: KanbanApplicationService = Depends(get_kanban_service),
) -> JobStatusDTO:
    if not payload.instruction.strip():
        raise HTTPException(status_code=http_status.HTTP_422_UNPROCESSABLE_CONTENT, detail="instruction ว่างเปล่า")
    job_id = request.app.state.job_queue.dispatch(
        payload.instruction,
        payload.card_id,
        flow=payload.flow,
        scope=payload.scope,
        require_approval=payload.require_approval,
    )
    status = job_service.get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="ไม่พบ job นี้")
    if payload.card_id is not None and kanban_service.get_card(payload.card_id) is not None:
        if status.get("status") == "awaiting_approval":
            kanban_service.move_card(payload.card_id, "approval", job_id=job_id)
        elif status.get("status") in ("queued", "running"):
            kanban_service.move_card(payload.card_id, "executing", job_id=job_id)
    return _status_to_dto(status)


@router.get("/api/agents/jobs/{job_id}", response_model=JobStatusDTO)
def get_job_status(
    job_id: str,
    job_service: JobApplicationService = Depends(get_job_service),
) -> JobStatusDTO:
    status = job_service.get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="ไม่พบ job นี้")
    return _status_to_dto(status)


@router.get("/api/agents/jobs/{job_id}/outputs", response_model=JobOutputsDTO)
def get_job_outputs(
    job_id: str,
    job_service: JobApplicationService = Depends(get_job_service),
) -> JobOutputsDTO:
    outputs = job_service.get_job_outputs(job_id)
    if outputs is None:
        raise HTTPException(status_code=404, detail="ไม่พบ job นี้")
    return _outputs_to_dto(outputs)


@router.get("/api/agents/active", response_model=ActiveAgentStatusDTO)
def get_active_agent_status(
    job_service: JobApplicationService = Depends(get_job_service),
) -> ActiveAgentStatusDTO:
    running_jobs = job_service.list_statuses(["running"])
    if not running_jobs:
        return ActiveAgentStatusDTO(running=False)
    job = running_jobs[0]
    active_status = job_service.get_status(job["job_id"])
    return ActiveAgentStatusDTO(
        running=True,
        flow=job.get("flow"),
        node=active_status.get("current_node") if active_status else None,
        job_id=job["job_id"],
    )


@router.post("/api/agents/jobs/{job_id}/resume", response_model=JobStatusDTO, status_code=http_status.HTTP_202_ACCEPTED)
def resume_job(
    job_id: str,
    payload: ResumeRequest,
    request: Request,
    job_service: JobApplicationService = Depends(get_job_service),
    kanban_service: KanbanApplicationService = Depends(get_kanban_service),
    hitl_service: HitlApprovalService = Depends(get_hitl_approval_service),
) -> JobStatusDTO:
    job = job_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job["status"] != "awaiting_approval":
        raise HTTPException(status_code=409, detail="job is no longer awaiting approval")

    if payload.action == "reject":
        try:
            job_service.cancel_approval(job_id, reason="ยกเลิกโดยผู้ใช้ก่อนเริ่มรัน")
        except ValueError as exc:
            detail = str(exc)
            status_code = 409 if detail == "approval_already_claimed" else http_status.HTTP_422_UNPROCESSABLE_CONTENT
            raise HTTPException(status_code=status_code, detail=detail) from exc
        if job.get("card_id") is not None and kanban_service.get_card(job["card_id"]) is not None:
            kanban_service.move_card(job["card_id"], "backlog", job_id=job_id)
        status = job_service.get_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _status_to_dto(status)

    try:
        resume_value, token_uses = hitl_service.prepare_resume(
            job_id=job_id,
            job=job,
            action=payload.action,
            approved_news_links=payload.approved_news_links,
            approved_youtube_links=payload.approved_youtube_links,
            approved_event_ids=payload.approved_event_ids,
            approved_pitch_ids=payload.approved_pitch_ids,
            unverified_draft_selections=payload.unverified_draft_selections,
            pitch_presentation_styles=payload.pitch_presentation_styles,
        )
    except HitlApprovalConflictError as exc:
        raise HTTPException(status_code=http_status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except HitlApprovalValidationError as exc:
        raise HTTPException(status_code=http_status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    try:
        job_service.claim_resume(
            job_id,
            json.dumps(resume_value, ensure_ascii=False),
            token_uses=token_uses,
        )
    except ValueError as exc:
        detail = str(exc)
        status_code = (
            http_status.HTTP_409_CONFLICT
            if detail in {"approval_already_claimed", "eligibility_token_already_used"}
            else http_status.HTTP_422_UNPROCESSABLE_CONTENT
        )
        raise HTTPException(status_code=status_code, detail=detail) from exc

    if job.get("card_id") is not None and kanban_service.get_card(job["card_id"]) is not None:
        kanban_service.move_card(job["card_id"], "executing", job_id=job_id)

    status = job_service.get_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="job not found")
    request.app.state.job_queue.enqueue(job_id)
    return _status_to_dto(status)


@router.get("/api/agents/stream/{job_id}")
async def stream_job(
    job_id: str,
    request: Request,
    job_service: JobApplicationService = Depends(get_job_service),
) -> StreamingResponse:
    def read_next(after_seq: int):
        job = job_service.get_job(job_id)
        if job is None:
            return None, []
        return job, job_service.get_job_logs_after(job_id, after_seq)

    async def event_generator():
        after_seq = 0
        idle_ticks = 0
        while True:
            if await request.is_disconnected():
                return
            job, logs = await asyncio.to_thread(read_next, after_seq)
            if job is None:
                yield "event: error\ndata: {\"detail\": \"job not found\"}\n\n"
                return
            if logs:
                idle_ticks = 0
                for row in logs:
                    after_seq = row["seq"]
                    yield f"data: {json.dumps({'node': row.get('node_name'), 'content': row.get('content'), 'role': row.get('role'), 'label': row.get('label')}, ensure_ascii=False)}\n\n"
            else:
                idle_ticks += 1
                if idle_ticks >= _KEEPALIVE_POLL_TICKS:
                    idle_ticks = 0
                    yield ": keepalive\n\n"
            if job["status"] in _TERMINAL_STATUSES:
                status = await asyncio.to_thread(job_service.get_status, job_id)
                if status is not None:
                    yield f"event: {job['status']}\ndata: {_status_to_dto(status).model_dump_json()}\n\n"
                return
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


__all__ = ["router", "DispatchRequest", "ResumeRequest"]
