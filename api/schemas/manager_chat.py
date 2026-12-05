"""Manager Chat & Hermes Sandbox API Schemas."""
from typing import List, Optional
from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    title: Optional[str] = Field(default="บทสนทนาใหม่", description="Session title")


class AdvisorSessionDTO(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class AdvisorChatMessageDTO(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    citations: List[str]
    created_at: str


class AdvisorChatPromptRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User prompt message")
    context_refs: List[str] = Field(
        default_factory=list,
        description="Referenced context items (@Portfolio, $Ticker, etc.)",
    )


class SkillManifestDTO(BaseModel):
    name: str
    description: str
    is_quarantined: bool
    path: str
    created_at: str = ""
    use_count: int = 0
    view_count: int = 0
    patch_count: int = 0
    last_activity_at: str = ""
    state: str = "active"
    pinned: bool = False
    scripts: List[str] = Field(default_factory=list)
    content_preview: str = ""


class MemoryFilePreviewDTO(BaseModel):
    filename: str
    char_count: int
    char_limit: int
    updated_at: str = ""
    preview: str = ""


class AuditLogEntryDTO(BaseModel):
    ts: str
    event: str
    summary: str
    target: str = ""


class SandboxStateSnapshotDTO(BaseModel):
    memory_files: List[str]
    active_skills: List[SkillManifestDTO]
    quarantined_skills: List[SkillManifestDTO]
    scratch_files_count: int
    last_audit_entry: Optional[str] = None
    memory_previews: List[MemoryFilePreviewDTO] = Field(default_factory=list)
    archived_skills: List[SkillManifestDTO] = Field(default_factory=list)
    recent_audit_entries: List[AuditLogEntryDTO] = Field(default_factory=list)


class HermesSyncStatusDTO(BaseModel):
    is_installed: bool
    current_commit: str
    upstream_commit: str
    has_updates: bool
    last_synced_at: Optional[str] = None


class PinSkillRequest(BaseModel):
    pinned: bool = Field(default=True, description="Whether to pin (True) or unpin (False) the skill")
