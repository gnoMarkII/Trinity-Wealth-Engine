"""Sandbox Adapter for managing manager_sandbox/ files safely via AST and Hygiene guards."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Optional

from filelock import FileLock

try:
    import yaml  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    yaml = None

from core.sandbox.ast_guard import validate_scratch_python
from core.sandbox.memory_hygiene import sanitize_memory_markdown
from core.sandbox.models import (
    AuditLogEntry,
    MemoryFilePreview,
    SandboxConfig,
    SandboxExecutionResult,
    SandboxStateSnapshot,
    SkillManifest,
)
from tools._atomic_io import _atomic_write_to
from tools.hermes_bridge.sandbox_kernel import SessionKernelManager

log = logging.getLogger(__name__)

DEFAULT_SANDBOX_ROOT = Path("manager_sandbox")

_MEMORY_FILE_MAP: dict[str, str] = {
    "user": "USER.md",
    "user.md": "USER.md",
    "memory": "MEMORY.md",
    "memory.md": "MEMORY.md",
    "dreams": "DREAMS.md",
    "dreams.md": "DREAMS.md",
}

_SQL_MUTATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(DROP\s+TABLE|DELETE\s+FROM|TRUNCATE\s+TABLE|ALTER\s+TABLE|INSERT\s+INTO)\b", re.IGNORECASE),
    re.compile(r"\bUPDATE\s+[A-Za-z_][A-Za-z0-9_]*\s+SET\b", re.IGNORECASE),
    re.compile(r"\bBEGIN\s+TRANSACTION\b", re.IGNORECASE),
    re.compile(r"\.commit\s*\("),
    re.compile(r"\.rollback\s*\("),
    re.compile(r"\bos\.system\s*\("),
    re.compile(r"\bsubprocess\."),
)


def parse_skill_frontmatter(markdown_text: str) -> tuple[dict[str, str], str]:
    """Extract YAML frontmatter metadata and body from a SKILL.md document."""
    text = (markdown_text or "").lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text

    lines = text.splitlines()
    end_idx: Optional[int] = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    fm_block = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\r\n")
    meta: dict[str, str] = {}

    if yaml is not None:
        try:
            loaded = yaml.safe_load(fm_block)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    meta[str(k).strip()] = str(v).strip()
        except Exception:
            meta = {}

    if not meta:
        for line in fm_block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, val = stripped.split(":", 1)
            meta[key.strip()] = val.strip().strip("\"'")

    return meta, body


def _parse_simple_yaml_sections(raw_text: str) -> dict[str, dict[str, Any]]:
    """Stdlib fallback parser for two-level YAML config files."""
    sections: dict[str, dict[str, Any]] = {}
    current_section: Optional[str] = None
    for line in raw_text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if "#" in stripped and not (stripped.startswith('"') or stripped.startswith("'")):
            stripped = stripped.split("#", 1)[0].strip()
        if indent == 0 and stripped.endswith(":"):
            current_section = stripped[:-1].strip()
            sections.setdefault(current_section, {})
        elif indent > 0 and current_section and ":" in stripped:
            k, v = stripped.split(":", 1)
            val_str = v.strip().strip("\"'")
            parsed: Any = val_str
            if val_str.lower() == "true":
                parsed = True
            elif val_str.lower() == "false":
                parsed = False
            else:
                try:
                    parsed = int(val_str) if "." not in val_str else float(val_str)
                except ValueError:
                    parsed = val_str
            sections[current_section][k.strip()] = parsed
    return sections


def load_sandbox_config(config_path: Path) -> SandboxConfig:
    """Load typed SandboxConfig from config.yaml, falling back safely to defaults."""
    defaults = SandboxConfig()
    if not config_path.is_file():
        return defaults
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data: dict[str, Any] = {}
        if yaml is not None:
            loaded = yaml.safe_load(raw_text)
            if isinstance(loaded, dict):
                data = loaded
        if not data:
            data = _parse_simple_yaml_sections(raw_text)

        sys_cfg = data.get("system") or {}
        model_cfg = data.get("model") or {}
        sbx_cfg = data.get("sandbox") or {}
        tools_cfg = data.get("tools") or {}
        mem_cfg = data.get("memory") or {}
        cur_cfg = data.get("curator") or {}

        return SandboxConfig(
            agent_name=str(sys_cfg.get("agent_name", defaults.agent_name)),
            fund_name=str(sys_cfg.get("fund_name", defaults.fund_name)),
            hermes_home=str(sys_cfg.get("hermes_home", defaults.hermes_home)),
            default_model=str(model_cfg.get("default_model", defaults.default_model)),
            reasoning_model=str(model_cfg.get("reasoning_model", defaults.reasoning_model)),
            temperature=float(model_cfg.get("temperature", defaults.temperature)),
            max_output_tokens=int(model_cfg.get("max_output_tokens", defaults.max_output_tokens)),
            scratch_timeout_seconds=int(sbx_cfg.get("scratch_timeout_seconds", defaults.scratch_timeout_seconds)),
            scratch_max_output_bytes=int(sbx_cfg.get("scratch_max_output_bytes", defaults.scratch_max_output_bytes)),
            auto_clean_scratch=bool(sbx_cfg.get("auto_clean_scratch", defaults.auto_clean_scratch)),
            enable_skill_quarantine=bool(sbx_cfg.get("enable_skill_quarantine", defaults.enable_skill_quarantine)),
            max_consecutive_tool_calls=int(tools_cfg.get("max_consecutive_tool_calls", defaults.max_consecutive_tool_calls)),
            memory_user_char_limit=int(mem_cfg.get("user_char_limit", defaults.memory_user_char_limit)),
            memory_notes_char_limit=int(mem_cfg.get("memory_char_limit", defaults.memory_notes_char_limit)),
            memory_dreams_char_limit=int(mem_cfg.get("dreams_char_limit", defaults.memory_dreams_char_limit)),
            skill_stale_days=int(cur_cfg.get("stale_days", defaults.skill_stale_days)),
            skill_archive_days=int(cur_cfg.get("archive_days", defaults.skill_archive_days)),
        )
    except Exception as exc:
        log.warning("Failed to parse sandbox config %s; using defaults: %s", config_path, exc)
        return defaults


def _safe_identifier(name: str) -> str:
    cleaned = "".join(ch for ch in (name or "").strip() if ch.isalnum() or ch in ("_", "-"))
    return cleaned


def _parse_iso_dt(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


class SandboxAdapter:
    """Manages filesystem boundaries, skill lifecycle, memory hygiene, and persistent kernel execution."""

    def __init__(
        self,
        sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
        rpc_handlers_factory: Optional[Callable[[], dict[str, Callable[..., Any]]]] = None,
    ) -> None:
        self.root = Path(sandbox_root).resolve()
        self.memory_dir = self.root / "memory"
        self.memory_backups_dir = self.memory_dir / ".backups"
        self.skills_dir = self.root / "skills"
        self.quarantine_dir = self.skills_dir / "_quarantine"
        self.archive_dir = self.skills_dir / ".archive"
        self.usage_path = self.skills_dir / ".usage.json"
        self.curator_state_path = self.skills_dir / ".curator_state"
        self.scratch_dir = self.root / "scratch"
        self.spill_dir = self.scratch_dir / "spill"
        self.audit_dir = self.root / "audit"
        self.audit_log_path = self.audit_dir / "execution_audit.jsonl"
        self.config_path = self.root / "config.yaml"

        self._ensure_directories()
        self._rpc_handlers_factory = rpc_handlers_factory
        self._kernel_manager = SessionKernelManager(
            sandbox_root=self.root,
            rpc_handlers_factory=lambda: self._rpc_handlers_factory() if self._rpc_handlers_factory else {},
            ensure_dir=self._ensure_sandbox_dir,
            write_file=self._write_sandbox_file,
            unlink_file=self._unlink_sandbox_file,
        )

    def _ensure_sandbox_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    def _write_sandbox_file(self, path: Path, content: str) -> None:
        _atomic_write_to(path, content)

    def _unlink_sandbox_file(self, path: Path) -> None:
        path.unlink(missing_ok=True)

    def _ensure_directories(self) -> None:
        for path in (
            self.memory_dir,
            self.memory_backups_dir,
            self.skills_dir,
            self.quarantine_dir,
            self.archive_dir,
            self.scratch_dir,
            self.spill_dir,
            self.audit_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def set_rpc_handlers_factory(
        self, factory: Callable[[], dict[str, Callable[..., Any]]]
    ) -> None:
        """Register host RPC callbacks exposed read-only to scratch scripts via trinity_tools."""
        self._rpc_handlers_factory = factory

    def get_config(self) -> SandboxConfig:
        """Return typed runtime configuration from config.yaml."""
        return load_sandbox_config(self.config_path)

    def reset_kernel(self, session_id: str = "default") -> None:
        """Clear persistent Python kernel state for a session."""
        self._kernel_manager.reset_kernel(session_id)
        self._append_audit("kernel_reset", f"Reset Python kernel for session {session_id}", target=session_id)

    def _append_audit(self, event: str, summary: str, target: str = "", **extra: Any) -> None:
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "target": target,
            "summary": summary,
        }
        if extra:
            entry.update(extra)
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        lock = FileLock(str(self.audit_log_path) + ".lock", timeout=5)
        with lock:
            with self.audit_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def _load_usage(self) -> dict[str, dict[str, Any]]:
        if not self.usage_path.is_file():
            return {}
        try:
            raw = json.loads(self.usage_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_usage(self, usage: dict[str, dict[str, Any]]) -> None:
        _atomic_write_to(self.usage_path, json.dumps(usage, ensure_ascii=False, indent=2))

    def _record_skill_telemetry(self, skill_name: str, field_name: str) -> dict[str, Any]:
        lock = FileLock(str(self.usage_path) + ".lock", timeout=5)
        now_iso = datetime.now(timezone.utc).isoformat()
        with lock:
            usage = self._load_usage()
            record = dict(usage.get(skill_name) or {})
            record[field_name] = int(record.get(field_name, 0)) + 1
            record["last_activity_at"] = now_iso
            if field_name == "use_count":
                record["last_used_at"] = now_iso
            elif field_name == "view_count":
                record["last_viewed_at"] = now_iso
            elif field_name == "patch_count":
                record["last_patched_at"] = now_iso
            usage[skill_name] = record
            self._save_usage(usage)
            return record

    def _collect_skill_scripts(self, skill_dir: Path) -> tuple[str, ...]:
        scripts_dir = skill_dir / "scripts"
        if not scripts_dir.is_dir():
            return ()
        return tuple(sorted(p.name for p in scripts_dir.iterdir() if p.is_file() and p.suffix == ".py"))

    def _build_skill_manifest(
        self,
        skill_dir: Path,
        is_quarantined: bool,
        usage_map: dict[str, dict[str, Any]],
        cfg: SandboxConfig,
        is_archived: bool = False,
        now: Optional[datetime] = None,
    ) -> Optional[SkillManifest]:
        skill_file = skill_dir / "SKILL.md"
        if not skill_file.is_file():
            return None
        try:
            raw_text = skill_file.read_text(encoding="utf-8")
        except Exception:
            return None
        meta, body = parse_skill_frontmatter(raw_text)
        name = _safe_identifier(meta.get("name") or skill_dir.name) or skill_dir.name
        desc = (meta.get("description") or "").strip()
        if not desc or desc == "---":
            for line in body.splitlines():
                clean_line = line.lstrip("#").strip()
                if clean_line and clean_line != "---":
                    desc = clean_line[:120]
                    break
            if not desc:
                desc = f"Skill {name}"

        stat = skill_file.stat()
        mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        telemetry = usage_map.get(skill_dir.name) or usage_map.get(name) or {}
        last_act = str(telemetry.get("last_activity_at") or mtime_iso)
        pinned = bool(telemetry.get("pinned", False))
        scripts = self._collect_skill_scripts(skill_dir)

        state = "active"
        if is_archived:
            state = "archived"
        elif is_quarantined:
            state = "quarantined"
        elif not pinned:
            ref_now = now or datetime.now(timezone.utc)
            act_dt = _parse_iso_dt(last_act) or datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            age_days = (ref_now - act_dt).total_seconds() / 86400.0
            if age_days >= cfg.skill_stale_days:
                state = "stale"

        preview_source = body.strip() or raw_text.strip()
        content_preview = preview_source[:600]

        return SkillManifest(
            name=name,
            description=desc,
            is_quarantined=is_quarantined,
            path=skill_file.as_posix(),
            created_at=mtime_iso,
            use_count=int(telemetry.get("use_count", 0)),
            view_count=int(telemetry.get("view_count", 0)),
            patch_count=int(telemetry.get("patch_count", 0)),
            last_activity_at=last_act,
            state=state,
            pinned=pinned,
            scripts=scripts,
            content_preview=content_preview,
        )

    def _maybe_run_periodic_curator(self) -> None:
        now = time.time()
        try:
            if self.curator_state_path.is_file():
                last_run = float(self.curator_state_path.read_text(encoding="utf-8").strip() or "0")
                if (now - last_run) < 6 * 3600:
                    return
        except Exception:
            pass
        self.run_skill_curator()

    def run_skill_curator(self, now: Optional[datetime] = None) -> dict[str, list[str]]:
        """Transition dormant active skills to .archive/ after skill_archive_days (unless pinned)."""
        cfg = self.get_config()
        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)

        usage = self._load_usage()
        archived: list[str] = []
        stale: list[str] = []

        for skill_dir in sorted(self.skills_dir.iterdir()):
            if not skill_dir.is_dir() or skill_dir.name.startswith(".") or skill_dir.name.startswith("_"):
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.is_file():
                continue
            telemetry = usage.get(skill_dir.name) or {}
            if telemetry.get("pinned"):
                continue
            last_act = _parse_iso_dt(str(telemetry.get("last_activity_at") or ""))
            if last_act is None:
                last_act = datetime.fromtimestamp(skill_file.stat().st_mtime, tz=timezone.utc)
            age_days = (ref_now - last_act).total_seconds() / 86400.0
            if age_days >= cfg.skill_archive_days:
                dest = self.archive_dir / skill_dir.name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(skill_dir), str(dest))
                archived.append(skill_dir.name)
                self._append_audit(
                    "skill_archived",
                    f"Auto-archived inactive skill '{skill_dir.name}' ({int(age_days)}d idle)",
                    target=skill_dir.name,
                )
            elif age_days >= cfg.skill_stale_days:
                stale.append(skill_dir.name)

        _atomic_write_to(self.curator_state_path, str(time.time()))
        return {"archived": archived, "stale": stale}

    def pin_skill(self, skill_name: str, pinned: bool = True) -> bool:
        """Pin or unpin a skill to exempt it from automatic curation archival."""
        safe_name = _safe_identifier(skill_name)
        if not safe_name:
            return False
        skill_dir = self.skills_dir / safe_name
        if not skill_dir.is_dir():
            return False

        lock = FileLock(str(self.usage_path) + ".lock", timeout=5)
        now_iso = datetime.now(timezone.utc).isoformat()
        with lock:
            usage = self._load_usage()
            rec = dict(usage.get(safe_name) or {})
            rec["pinned"] = bool(pinned)
            rec["pinned_at"] = now_iso if pinned else ""
            rec["last_activity_at"] = now_iso
            usage[safe_name] = rec
            self._save_usage(usage)

        self._append_audit(
            "skill_pinned" if pinned else "skill_unpinned",
            f"{'Pinned' if pinned else 'Unpinned'} skill '{safe_name}'",
            target=safe_name,
        )
        return True

    def restore_archived_skill(self, skill_name: str) -> bool:
        """Restore an archived skill from skills/.archive/ back to skills/."""
        safe_name = _safe_identifier(skill_name)
        if not safe_name:
            return False
        archived_dir = self.archive_dir / safe_name
        if not archived_dir.is_dir():
            return False
        dest_dir = self.skills_dir / safe_name
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(archived_dir), str(dest_dir))
        self._record_skill_telemetry(safe_name, "view_count")
        self._append_audit("skill_restored", f"Restored archived skill '{safe_name}'", target=safe_name)
        return True

    def _locate_skill_dir(self, skill_name: str) -> tuple[Optional[Path], str]:
        safe_name = _safe_identifier(skill_name)
        if not safe_name:
            return None, "missing"
        for location, folder in (
            ("active", self.skills_dir / safe_name),
            ("quarantined", self.quarantine_dir / safe_name),
            ("archived", self.archive_dir / safe_name),
        ):
            if folder.is_dir():
                return folder, location
        return None, "missing"

    def read_skill(self, skill_name: str, support_file: Optional[str] = None) -> str:
        """Read SKILL.md (and list bundled scripts/references) or read a supporting script safely."""
        skill_dir, status = self._locate_skill_dir(skill_name)
        if skill_dir is None:
            raise FileNotFoundError(f"Skill '{skill_name}' not found.")

        if support_file:
            rel = Path(support_file)
            if rel.is_absolute() or ".." in rel.parts:
                raise PermissionError("Path traversal inside skill directory is forbidden.")
            target_file = (skill_dir / rel).resolve()
            if not str(target_file).startswith(str(skill_dir.resolve())):
                raise PermissionError("Resolved support file escapes skill directory.")
            if not target_file.is_file():
                raise FileNotFoundError(f"Support file '{support_file}' not found inside '{skill_name}'.")
            return target_file.read_text(encoding="utf-8")

        skill_file = skill_dir / "SKILL.md"
        if not skill_file.is_file():
            raise FileNotFoundError(f"SKILL.md missing for '{skill_name}'.")

        content = skill_file.read_text(encoding="utf-8")
        if status == "active":
            self._record_skill_telemetry(skill_dir.name, "view_count")
            self._append_audit("skill_viewed", f"Loaded full instructions for '{skill_dir.name}'", target=skill_dir.name)

        extras: list[str] = []
        for sub in ("scripts", "references", "templates"):
            sub_dir = skill_dir / sub
            if sub_dir.is_dir():
                files = sorted(f"{sub}/{p.name}" for p in sub_dir.iterdir() if p.is_file())
                extras.extend(files)
        if extras:
            return f"{content}\n\n---\nAvailable supporting files ({status}):\n" + "\n".join(f"- {e}" for e in extras)
        return content

    def patch_skill(
        self,
        skill_name: str,
        old_text: str = "",
        new_text: str = "",
        updated_markdown: str = "",
        script_filename: Optional[str] = None,
        script_code: Optional[str] = None,
    ) -> bool:
        """Incrementally patch an existing skill's SKILL.md or add/update a helper script in scripts/."""
        skill_dir, status = self._locate_skill_dir(skill_name)
        if skill_dir is None or status == "archived":
            return False

        patched_parts: list[str] = []
        if script_filename and script_code is not None:
            safe_script = Path(script_filename).name
            if not safe_script.endswith(".py"):
                safe_script = f"{safe_script}.py"
            ast_res = validate_scratch_python(script_code)
            if not ast_res.is_safe:
                self._append_audit(
                    "skill_patch_rejected",
                    f"Rejected helper script '{safe_script}' for '{skill_dir.name}': {ast_res.violations}",
                    target=skill_dir.name,
                )
                return False
            scripts_dir = skill_dir / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_to(scripts_dir / safe_script, script_code)
            patched_parts.append(f"script:{safe_script}")

        skill_file = skill_dir / "SKILL.md"
        if old_text and new_text:
            current_md = skill_file.read_text(encoding="utf-8") if skill_file.is_file() else ""
            if old_text not in current_md:
                return False
            candidate_md = current_md.replace(old_text, new_text, 1)
            hyg = sanitize_memory_markdown(candidate_md)
            if not hyg.is_safe:
                return False
            _atomic_write_to(skill_file, hyg.sanitized_content)
            patched_parts.append("markdown:patch")
        elif updated_markdown:
            hyg = sanitize_memory_markdown(updated_markdown)
            if not hyg.is_safe:
                return False
            _atomic_write_to(skill_file, hyg.sanitized_content)
            patched_parts.append("markdown:replace")

        if not patched_parts:
            return False

        self._record_skill_telemetry(skill_dir.name, "patch_count")
        self._append_audit(
            "skill_patched",
            f"Patched skill '{skill_dir.name}' ({', '.join(patched_parts)})",
            target=skill_dir.name,
        )
        return True

    def save_skill(self, skill_name: str, skill_content: str) -> bool:
        """Save a newly synthesized skill into quarantine (.quarantine/) after hygiene sanitization."""
        safe_name = _safe_identifier(skill_name)
        if not safe_name:
            return False
        hyg = sanitize_memory_markdown(skill_content)
        if not hyg.is_safe:
            self._append_audit(
                "skill_rejected",
                f"Rejected unsafe skill '{safe_name}': {'; '.join(hyg.violations)}",
                target=safe_name,
            )
            return False

        cfg = self.get_config()
        target_parent = self.quarantine_dir if cfg.enable_skill_quarantine else self.skills_dir
        dest_dir = target_parent / safe_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_to(dest_dir / "SKILL.md", hyg.sanitized_content)

        event = "skill_quarantined" if cfg.enable_skill_quarantine else "skill_created"
        self._append_audit(
            event,
            f"Saved new skill '{safe_name}' to {'quarantine' if cfg.enable_skill_quarantine else 'active'}",
            target=safe_name,
        )
        return True

    def promote_quarantined_skill(self, skill_name: str) -> bool:
        """Inspect and promote a quarantined skill to active skills/ directory."""
        safe_name = _safe_identifier(skill_name)
        if not safe_name:
            return False
        q_dir = self.quarantine_dir / safe_name
        skill_file = q_dir / "SKILL.md"
        if not skill_file.is_file():
            return False

        content = skill_file.read_text(encoding="utf-8")
        for pat in _SQL_MUTATION_PATTERNS:
            if pat.search(content):
                self._append_audit(
                    "skill_promotion_blocked",
                    f"Blocked promotion of '{safe_name}': unsafe command pattern matched",
                    target=safe_name,
                )
                return False

        hyg = sanitize_memory_markdown(content)
        if not hyg.is_safe:
            self._append_audit(
                "skill_promotion_blocked",
                f"Blocked promotion of '{safe_name}': failed hygiene check",
                target=safe_name,
            )
            return False

        scripts_dir = q_dir / "scripts"
        if scripts_dir.is_dir():
            for script_file in scripts_dir.glob("*.py"):
                ast_res = validate_scratch_python(script_file.read_text(encoding="utf-8"))
                if not ast_res.is_safe:
                    self._append_audit(
                        "skill_promotion_blocked",
                        f"Blocked promotion of '{safe_name}': AST violation in {script_file.name}",
                        target=safe_name,
                    )
                    return False

        dest_dir = self.skills_dir / safe_name
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(q_dir), str(dest_dir))
        self._record_skill_telemetry(safe_name, "view_count")
        self._append_audit("skill_promoted", f"Promoted skill '{safe_name}' to active skills", target=safe_name)
        return True

    def _resolve_memory_filename(self, target: str) -> str:
        key = (target or "").strip().lower()
        filename = _MEMORY_FILE_MAP.get(key)
        if not filename:
            raise ValueError(f"Unsupported memory target '{target}'. Must be one of: user, memory, dreams.")
        return filename

    def _char_limit_for(self, filename: str, cfg: SandboxConfig) -> int:
        if filename == "USER.md":
            return cfg.memory_user_char_limit
        if filename == "MEMORY.md":
            return cfg.memory_notes_char_limit
        return cfg.memory_dreams_char_limit

    def read_memory(self, target: str) -> str:
        """Read current markdown content of a memory file."""
        filename = self._resolve_memory_filename(target)
        path = self.memory_dir / filename
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    def update_memory(
        self,
        target: str,
        markdown_content: str,
        action: str = "replace",
        old_text: str = "",
    ) -> None:
        """Safely update USER.md, MEMORY.md, or DREAMS.md with backup, char limits, and hygiene checks."""
        filename = self._resolve_memory_filename(target)
        cfg = self.get_config()
        limit = self._char_limit_for(filename, cfg)
        mem_path = self.memory_dir / filename
        existing = mem_path.read_text(encoding="utf-8") if mem_path.is_file() else ""

        action_norm = (action or "replace").strip().lower()
        if action_norm == "remove":
            needle = (old_text or markdown_content or "").strip()
            if not needle or needle not in existing:
                raise ValueError(f"Target substring not found in {filename} for remove action.")
            new_content = re.sub(r"\n{3,}", "\n\n", existing.replace(needle, "", 1)).strip()
        else:
            hyg = sanitize_memory_markdown(markdown_content)
            if not hyg.is_safe:
                self._append_audit(
                    "memory_rejected",
                    f"Rejected unsafe update to {filename}: {'; '.join(hyg.violations)}",
                    target=filename,
                )
                raise ValueError(f"Memory update blocked due to security hygiene violations: {hyg.violations}")
            clean_fragment = hyg.sanitized_content

            if action_norm == "replace":
                new_content = clean_fragment
            elif action_norm == "add":
                if clean_fragment and clean_fragment in existing:
                    new_content = existing.strip()
                else:
                    sep = "\n" if existing.strip() else ""
                    new_content = f"{existing.rstrip()}{sep}{clean_fragment}".strip()
            elif action_norm == "patch":
                if not old_text or old_text not in existing:
                    raise ValueError(f"old_text substring not found in {filename} for patch action.")
                new_content = existing.replace(old_text, clean_fragment, 1).strip()
            else:
                raise ValueError(f"Unsupported memory action '{action}'. Use add, patch, replace, or remove.")

        if len(new_content) > limit:
            raise ValueError(
                f"{filename} limit exceeded ({len(new_content)}/{limit} chars). "
                "Please patch or consolidate older entries before adding new facts."
            )

        if mem_path.is_file():
            _atomic_write_to(self.memory_backups_dir / f"{filename}.bak", existing)

        _atomic_write_to(mem_path, new_content + ("\n" if new_content else ""))
        self._append_audit(
            "memory_updated",
            f"Updated {filename} ({action_norm}, {len(new_content)}/{limit} chars)",
            target=filename,
        )

    def execute_scratch_script(
        self,
        filename: str,
        code: str,
        session_id: str = "default",
        reset_kernel: bool = False,
    ) -> SandboxExecutionResult:
        """Validate AST and execute Python script using the session-persistent sandbox kernel."""
        cfg = self.get_config()
        res = self._kernel_manager.execute(
            filename=filename,
            code=code,
            session_id=session_id,
            reset_kernel=reset_kernel,
            timeout_seconds=cfg.scratch_timeout_seconds,
            max_output_bytes=cfg.scratch_max_output_bytes,
        )
        event = "scratch_executed" if res.is_success else ("scratch_blocked" if res.violations else "scratch_error")
        summary = (
            f"Ran {res.filename} [session={session_id}, cell={res.execution_count}, exit={res.exit_code}]"
            if not res.violations
            else f"Blocked {res.filename}: {'; '.join(res.violations)}"
        )
        self._append_audit(event, summary, target=res.filename)

        if cfg.auto_clean_scratch:
            py_files = sorted(
                (p for p in self.scratch_dir.iterdir() if p.is_file() and p.suffix == ".py"),
                key=lambda p: p.stat().st_mtime,
            )
            if len(py_files) > 25:
                for old_p in py_files[: len(py_files) - 25]:
                    old_p.unlink(missing_ok=True)
        return res

    def _read_recent_audit_entries(self, limit: int = 25) -> tuple[tuple[AuditLogEntry, ...], Optional[str]]:
        if not self.audit_log_path.is_file():
            return (), None
        try:
            file_size = self.audit_log_path.stat().st_size
            read_bytes = min(file_size, 65536)
            with self.audit_log_path.open("rb") as handle:
                if file_size > read_bytes:
                    handle.seek(file_size - read_bytes)
                raw = handle.read().decode("utf-8", errors="replace")
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if file_size > read_bytes and lines:
                # Drop potentially partial first line when seeking mid-file
                lines = lines[1:]
            last_raw = lines[-1] if lines else None
            parsed: list[AuditLogEntry] = []
            for ln in reversed(lines[-limit:]):
                try:
                    obj = json.loads(ln)
                    event = str(obj.get("event") or obj.get("action") or "event")
                    target = str(obj.get("target") or obj.get("filename") or obj.get("skill") or "")
                    summary = str(obj.get("summary") or obj.get("detail") or target or event)
                    parsed.append(
                        AuditLogEntry(
                            ts=str(obj.get("ts") or ""),
                            event=event,
                            summary=summary[:240],
                            target=target,
                        )
                    )
                except Exception:
                    continue
            return tuple(parsed), last_raw
        except Exception:
            return (), None

    def get_snapshot(self) -> SandboxStateSnapshot:
        """Assemble full observability snapshot of memory, active/quarantined/archived skills, and audit timeline."""
        self._maybe_run_periodic_curator()
        cfg = self.get_config()
        usage = self._load_usage()

        memory_files = tuple(
            sorted(p.name for p in self.memory_dir.iterdir() if p.is_file() and p.suffix == ".md")
        )
        memory_previews: list[MemoryFilePreview] = []
        for fname in memory_files:
            fpath = self.memory_dir / fname
            content = fpath.read_text(encoding="utf-8")
            updated_at = datetime.fromtimestamp(fpath.stat().st_mtime, tz=timezone.utc).isoformat()
            memory_previews.append(
                MemoryFilePreview(
                    filename=fname,
                    char_count=len(content),
                    char_limit=self._char_limit_for(fname, cfg),
                    updated_at=updated_at,
                    preview=content[:600],
                )
            )

        active_skills: list[SkillManifest] = []
        for sdir in sorted(self.skills_dir.iterdir()):
            if not sdir.is_dir() or sdir.name.startswith(".") or sdir.name.startswith("_"):
                continue
            m = self._build_skill_manifest(sdir, is_quarantined=False, usage_map=usage, cfg=cfg)
            if m is not None:
                active_skills.append(m)

        quarantined_skills: list[SkillManifest] = []
        for sdir in sorted(self.quarantine_dir.iterdir()):
            if not sdir.is_dir():
                continue
            m = self._build_skill_manifest(sdir, is_quarantined=True, usage_map=usage, cfg=cfg)
            if m is not None:
                quarantined_skills.append(m)

        archived_skills: list[SkillManifest] = []
        for sdir in sorted(self.archive_dir.iterdir()):
            if not sdir.is_dir():
                continue
            m = self._build_skill_manifest(
                sdir, is_quarantined=False, usage_map=usage, cfg=cfg, is_archived=True
            )
            if m is not None:
                archived_skills.append(m)

        scratch_files_count = sum(
            1 for p in self.scratch_dir.iterdir() if p.is_file() and p.suffix == ".py"
        )
        recent_entries, last_raw = self._read_recent_audit_entries(limit=25)

        return SandboxStateSnapshot(
            memory_files=memory_files,
            active_skills=tuple(active_skills),
            quarantined_skills=tuple(quarantined_skills),
            scratch_files_count=scratch_files_count,
            last_audit_entry=last_raw,
            memory_previews=tuple(memory_previews),
            archived_skills=tuple(archived_skills),
            recent_audit_entries=recent_entries,
        )
