"""Agent Job Dispatch and Resume API Schemas."""
from typing import Literal, Optional
from pydantic import BaseModel


class DispatchRequest(BaseModel):
    instruction: str
    card_id: Optional[str] = None
    flow: str = "manager"
    scope: str = "both"
    require_approval: bool = False


class ResumeRequest(BaseModel):
    approved_news_links: list[str] = []
    approved_youtube_links: list[str] = []
    approved_event_ids: Optional[list[str]] = None
    action: Literal["approve", "reject"] = "approve"
