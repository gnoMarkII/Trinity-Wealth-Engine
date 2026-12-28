"""Application Service for HITL Job Resume Payload Preparation.

Architecture Layer: Layer 2 (Application)
Strictly zero imports from API, FastAPI, SQLite, or concrete tools adapters.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence


class HitlApprovalService:
    """Builds the resume command of an approved job."""

    def prepare_resume(
        self,
        *,
        job: Mapping[str, Any],
        action: str,
        approved_news_links: Optional[Sequence[str]] = None,
        approved_youtube_links: Optional[Sequence[str]] = None,
        approved_event_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        raw_payload = job.get("interrupt_payload")
        interrupt_payload = json.loads(raw_payload) if raw_payload else {}
        is_pre_run_approval = (
            isinstance(interrupt_payload, dict)
            and interrupt_payload.get("type") == "pre_run_approval"
        )
        return {
            "approved_news_links": list(approved_news_links or []),
            "approved_youtube_links": list(approved_youtube_links or []),
            "approved_event_ids": list(approved_event_ids or []),
            "action": action,
            **({"pre_run_approved": True} if is_pre_run_approval and action == "approve" else {}),
        }
