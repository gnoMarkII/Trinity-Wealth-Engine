"""Application Service for HITL Job Approval Validation & Resume Payload Preparation.

Architecture Layer: Layer 2 (Application)
Strictly zero imports from API, FastAPI, SQLite, or concrete tools adapters.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional, Protocol, Sequence


class TokenVerifierPort(Protocol):
    """Port for verifying signed Unverified Draft eligibility tokens."""

    def verify(
        self,
        token: str,
        *,
        expected_job_id: str,
        expected_thread_id: str,
        expected_pitch_id: str,
        expected_revision: int,
        expected_issue_codes: list[str],
    ) -> Any:
        ...


class HitlApprovalValidationError(ValueError):
    """Raised when an approval request fails domain validation (maps to HTTP 422)."""


class HitlApprovalConflictError(ValueError):
    """Raised when an approval request conflicts with checkpoint state or revision (maps to HTTP 409)."""


class HitlApprovalService:
    """Validates HITL approval/resume payloads and builds canonical resume commands."""

    def __init__(self, token_verifier: TokenVerifierPort) -> None:
        self._token_verifier = token_verifier

    def prepare_resume(
        self,
        *,
        job_id: str,
        job: Mapping[str, Any],
        action: str,
        approved_news_links: Optional[Sequence[str]] = None,
        approved_youtube_links: Optional[Sequence[str]] = None,
        approved_event_ids: Optional[Sequence[str]] = None,
        approved_pitch_ids: Optional[Sequence[str]] = None,
        unverified_draft_selections: Optional[Sequence[Any]] = None,
        pitch_presentation_styles: Optional[Mapping[str, Any]] = None,
    ) -> tuple[dict[str, Any], list[dict[str, str | int]]]:
        """Validate pitch/draft selections and build `(resume_value, token_uses)`."""
        raw_payload = job.get("interrupt_payload")
        interrupt_payload = json.loads(raw_payload) if raw_payload else {}
        pitches = interrupt_payload.get("pitches") if isinstance(interrupt_payload, dict) else None
        approval_revision = interrupt_payload.get("approval_revision") if isinstance(interrupt_payload, dict) else None
        pitch_by_id = {
            str(pitch.get("pitch_id")): pitch
            for pitch in (pitches or [])
            if isinstance(pitch, dict) and pitch.get("pitch_id")
        }

        approved_ids = list(approved_pitch_ids or [])
        if len(approved_ids) != len(set(approved_ids)):
            raise HitlApprovalValidationError("duplicate publishable pitch IDs")
        for pitch_id in approved_ids:
            pitch = pitch_by_id.get(pitch_id)
            if not pitch:
                raise HitlApprovalValidationError(f"approved pitch {pitch_id} not found")
            if pitch.get("source_readiness") != "ready":
                raise HitlApprovalValidationError(f"pitch {pitch_id} is not source-ready")

        draft_selections = list(unverified_draft_selections or [])
        draft_ids = [selection.pitch_id for selection in draft_selections]
        if len(draft_ids) != len(set(draft_ids)):
            raise HitlApprovalValidationError("duplicate Unverified Draft pitch IDs")
        if set(approved_ids).intersection(draft_ids):
            raise HitlApprovalValidationError("a pitch cannot be both publishable and an Unverified Draft")
        if action == "refresh_sources":
            if draft_selections or approved_ids:
                raise HitlApprovalValidationError("refresh_sources cannot include pitch selections")
            if int(interrupt_payload.get("source_refresh_attempts", 0) or 0) >= 1:
                raise HitlApprovalConflictError("refresh_sources already attempted")

        token_uses: list[dict[str, str | int]] = []
        if draft_selections:
            if not isinstance(approval_revision, int) or approval_revision <= 0:
                raise HitlApprovalConflictError("approval checkpoint has no current Draft revision metadata")
            for selection in draft_selections:
                pitch = pitch_by_id.get(selection.pitch_id)
                if not pitch or not pitch.get("unverified_draft_eligible"):
                    raise HitlApprovalValidationError(f"pitch {selection.pitch_id} is not Draft-eligible")
                expected_token = str(pitch.get("unverified_draft_eligibility_token") or "")
                if not expected_token or selection.ack.eligibility_token != expected_token:
                    raise HitlApprovalConflictError(f"stale or mismatched token for pitch {selection.pitch_id}")
                claims = self._token_verifier.verify(
                    selection.ack.eligibility_token,
                    expected_job_id=job_id,
                    expected_thread_id=str(job["thread_id"]),
                    expected_pitch_id=selection.pitch_id,
                    expected_revision=approval_revision,
                    expected_issue_codes=list(pitch.get("unverified_draft_issue_codes") or []),
                )
                if claims is None:
                    raise HitlApprovalValidationError(
                        f"invalid, expired, or mismatched token for pitch {selection.pitch_id}"
                    )
                token_uses.append({
                    "token_hash": hashlib.sha256(selection.ack.eligibility_token.encode("utf-8")).hexdigest(),
                    "jti": claims.jti,
                    "thread_id": claims.thread_id,
                    "pitch_id": claims.pitch_id,
                    "approval_revision": claims.approval_revision,
                })

        is_pre_run_approval = (
            isinstance(interrupt_payload, dict)
            and interrupt_payload.get("type") == "pre_run_approval"
        )
        resume_value: dict[str, Any] = {
            "approved_news_links": list(approved_news_links or []),
            "approved_youtube_links": list(approved_youtube_links or []),
            "approved_event_ids": list(approved_event_ids or []),
            "approved_pitch_ids": approved_ids,
            "unverified_draft_selections": [
                selection.model_dump() if hasattr(selection, "model_dump") else dict(selection)
                for selection in draft_selections
            ] or [],
            "pitch_presentation_styles": dict(pitch_presentation_styles or {}),
            "action": action,
            **({"pre_run_approved": True} if is_pre_run_approval and action == "approve" else {}),
        }
        return resume_value, token_uses
