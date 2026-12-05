"""Pure domain models for Manager Chat and Hermes Sandbox."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from core.model_registry import REGISTRY


@dataclass(frozen=True)
class AdvisorChatMessage:
    id: str
    session_id: str
    role: str  # "user" | "assistant" | "system"
    content: str
    citations: tuple[str, ...] = field(default_factory=tuple)
    created_at: str = ""


@dataclass(frozen=True)
class AdvisorSessionSummary:
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(frozen=True)
class SandboxConfig:
    """Typed runtime configuration loaded from manager_sandbox/config.yaml."""
    agent_name: str = "Trinity AI Advisor"
    fund_name: str = "Trinity Wealth Engine"
    hermes_home: str = "./manager_sandbox"
    default_model: str = REGISTRY["sandbox_default"].default
    reasoning_model: str = REGISTRY["sandbox_reasoning"].default
    temperature: float = 0.2
    max_output_tokens: int = 4096
    scratch_timeout_seconds: int = 10
    scratch_max_output_bytes: int = 65536
    auto_clean_scratch: bool = True
    enable_skill_quarantine: bool = True
    max_consecutive_tool_calls: int = 15
    memory_user_char_limit: int = 1375
    memory_notes_char_limit: int = 2200
    memory_dreams_char_limit: int = 4000
    skill_stale_days: int = 14
    skill_archive_days: int = 30


@dataclass(frozen=True)
class AdvisorTodoItem:
    """Session-scoped task checklist item tracked across context compactions."""
    id: str
    content: str
    status: str = "pending"
    updated_at: str = ""


@dataclass(frozen=True)
class SkillManifest:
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
    scripts: tuple[str, ...] = field(default_factory=tuple)
    content_preview: str = ""


@dataclass(frozen=True)
class MemoryFilePreview:
    """Observability summary of a sandbox memory markdown file."""
    filename: str
    char_count: int
    char_limit: int
    updated_at: str = ""
    preview: str = ""


@dataclass(frozen=True)
class AuditLogEntry:
    """Parsed observability entry from execution_audit.jsonl."""
    ts: str
    event: str
    summary: str
    target: str = ""


@dataclass(frozen=True)
class SandboxExecutionResult:
    filename: str
    is_success: bool
    output: str
    exit_code: int
    duration_seconds: float
    violations: tuple[str, ...] = field(default_factory=tuple)
    execution_count: int = 1
    stdout_truncated: bool = False
    stdout_spill_path: Optional[str] = None


@dataclass(frozen=True)
class SandboxStateSnapshot:
    memory_files: tuple[str, ...]
    active_skills: tuple[SkillManifest, ...]
    quarantined_skills: tuple[SkillManifest, ...]
    scratch_files_count: int
    last_audit_entry: Optional[str] = None
    memory_previews: tuple[MemoryFilePreview, ...] = field(default_factory=tuple)
    archived_skills: tuple[SkillManifest, ...] = field(default_factory=tuple)
    recent_audit_entries: tuple[AuditLogEntry, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HermesSyncStatus:
    is_installed: bool
    current_commit: str
    upstream_commit: str
    has_updates: bool
    last_synced_at: Optional[str] = None

