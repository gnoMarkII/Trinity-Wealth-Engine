"""Agent activity logger — structured Markdown logs stored in external runtime directory.

Format: Foldable Callouts representing lifecycle of a turn.
All logged content is atomically persisted outside Obsidian Vault (per storage_contract.json
operational_logs=external_runtime) and scrubbed through core.security.redact_for_egress.
"""
import os
import json
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Literal

from core.security import redact_for_egress

_PREVIEW_LIMIT = 3000
_lock = Lock()


def _today_path() -> Path:
    day = datetime.now().strftime("%Y-%m-%d")
    log_dir = Path(os.getenv("AGENT_LOG_DIR", "./logs/agent_logs"))
    return log_dir / f"Agent_Log_{day}.md"


def _atomic_replace_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _ensure_header(path: Path) -> str:
    """Return initial Markdown header for a daily agent log file."""
    day = path.stem.replace("Agent_Log_", "")
    return (
        "---\n"
        f"title: Agent Log {day}\n"
        "entity_type: agent_log\n"
        f"date: {day}\n"
        "tags: [log, agents, system]\n"
        "---\n\n"
        f"# Agent Activity Log — {day}\n\n"
    )


def _write_entry(entry: str) -> None:
    safe_entry, _ = redact_for_egress(entry)
    path = _today_path()
    with _lock:
        existing = path.read_text(encoding="utf-8") if path.exists() else _ensure_header(path)
        _atomic_replace_text(path, existing + safe_entry + "\n\n")


def _format_time(elapsed_sec: float | None = None) -> str:
    time_str = datetime.now().strftime("%H:%M:%S")
    if elapsed_sec is not None:
        return f"[{time_str} | {elapsed_sec:.1f}s]"
    return f"[{time_str}]"


def _smart_format_and_truncate(text: str, limit: int = _PREVIEW_LIMIT) -> str:
    """Format as JSON if possible, otherwise text. Truncate if too long."""
    if not text:
        return ""
        
    text = text.strip()
    original_len = len(text)
    
    # Try parse JSON
    try:
        parsed = json.loads(text)
        formatted = json.dumps(parsed, ensure_ascii=False, indent=2)
        is_json = True
    except Exception:
        formatted = text
        is_json = False

    if len(formatted) > limit:
        formatted = formatted[:limit] + f"\n\n... (truncated, original length: {original_len} chars)"

    # Is it already markdown?
    if is_json:
        # Check inner backticks
        fence = "```"
        while fence in formatted:
            fence += "`"
        return f"{fence}json\n{formatted}\n{fence}"
    
    if "---" in formatted[:100] or formatted.startswith("#") or "```" in formatted or "|" in formatted:
        # Likely markdown already, no fencing to keep it rendering in Obsidian
        if formatted.endswith("chars)"):
            if formatted.count("```") % 2 != 0:
                formatted += "\n```"
        return formatted
        
    # Plain text, wrap in text fence
    fence = "```"
    while fence in formatted:
        fence += "`"
    return f"{fence}text\n{formatted}\n{fence}"


def _prefix_multiline(text: str, prefix: str = "> ") -> str:
    """Prefix every line with `> ` so it stays inside a callout."""
    if not text:
        return prefix.strip()
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def log_turn_start(turn_id: str, user_message: str) -> None:
    """ขึ้นหัวข้อใหม่สำหรับ Turn ของ User"""
    clean_msg, _ = redact_for_egress(user_message)
    clean_msg = clean_msg.strip()
    entry = f"## 🗣️ User Request {_format_time()}\n**Turn ID:** `{turn_id}`\n\n{clean_msg}"
    _write_entry(entry)


def log_manager_plan(turn_id: str, tasks: list[dict]) -> None:
    """สรุปแผนของ Supervisor"""
    turn_info = f" (Turn: `{turn_id}`)" if turn_id else ""
    lines = [f"> [!abstract] 📋 Supervisor Plan {_format_time()}{turn_info}"]
    if not tasks:
        lines.append("> (No tasks planned)")
    else:
        for i, t in enumerate(tasks, 1):
            target = t.get("target", "Unknown").capitalize()
            instr = t.get("instruction", "").replace('\n', ' ')
            if len(instr) > 100:
                instr = instr[:97] + "..."
            lines.append(f"> - **Task {i}:** {target} - {instr}")
    
    _write_entry("\n".join(lines))


def log_worker_result(turn_id: str, worker_name: str, result: str, status: str = "success", elapsed_sec: float | None = None) -> None:
    """บันทึกผลลัพธ์ของ Worker เป็น Foldable Callout"""
    valid_statuses = {"abstract", "info", "todo", "tip", "success", "question", "warning", "failure", "danger", "bug", "example", "quote"}
    if status not in valid_statuses:
        status = "info"
        
    time_info = _format_time(elapsed_sec)
    turn_info = f" (Turn: `{turn_id}`)" if turn_id else ""
    worker = worker_name.capitalize()
    
    header = f"> [!{status}]- ⚙️ Worker: {worker} {time_info}{turn_info}"
    formatted_result = _smart_format_and_truncate(result)
    body = _prefix_multiline(formatted_result)
    
    _write_entry(f"{header}\n{body}")


def log_system_action(turn_id: str | None, action: str, details: str, status: Literal["info", "warning", "failure"] = "warning") -> None:
    """บันทึกเหตุการณ์แทรกแซงของระบบ เช่น Re-plan"""
    time_info = _format_time()
    turn_info = f" (Turn: `{turn_id}`)" if turn_id else ""
    header = f"> [!{status}] 🔄 System: {action} {time_info}{turn_info}"
    
    formatted_details = _smart_format_and_truncate(details)
    body = _prefix_multiline(formatted_details)
    
    _write_entry(f"{header}\n{body}")


def log_routing(source: str, target: str, reason: str | None = None, content: str | None = None, turn_id: str | None = None) -> None:
    """Legacy wrapper เพื่อไม่ให้โค้ดเก่าพัง"""
    t_id = turn_id or "legacy"
    details = f"Source: {source}\nTarget: {target}"
    if reason:
        details += f"\nReason: {reason}"
    if content:
        details += f"\nContent: {content}"
        
    log_system_action(t_id, "Legacy routing", details, status="info")
