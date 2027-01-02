"""Gemini Streaming Inference Engine implementing AdvisorStreamEnginePort."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
from typing import Any, AsyncIterator, Sequence

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from core.llm_factory import detect_provider, get_llm
from core.model_registry import get_model_name
from core.prompt_harness import get_harness
from core.sandbox.memory_hygiene import redact_for_egress
from core.sandbox.models import AdvisorChatMessage, SandboxConfig
from core.tool_harness import truncate_tool_output
from tools.hermes_bridge.answers import ANSWER_CHARS
from tools.hermes_bridge.sandbox_adapter import (
    SandboxAdapter,
    parse_skill_frontmatter,
)
from tools.hermes_bridge.todo_store import ACTIVE_ADVISOR_SESSION_ID, ADVISOR_TODO_STORE
from tools.hermes_bridge.trinity_mcp_server import (
    get_sandbox_adapter,
    get_wrapped_trinity_tools,
)
from tools.market.ticker_resolver import find_company_alias_matches, resolve_equity_ticker

log = logging.getLogger(__name__)

_READ_INTENT_CUES: tuple[str, ...] = (
    "อธิบาย",
    "เล่า",
    "แปล",
    "ตีความ",
    "หมายความว่า",
    "อ่าน",
    "ขออ่าน",
    "ตรวจ",
    "ขอดู",
    "ดู",
    "สรุป",
    "สถานะ",
    "thesis",
    "สัญญา",
    "เดิม",
    "ล่าสุด",
    "เป็นยังไง",
    "เปลี่ยนไปรึยัง",
    "เปลี่ยนไหม",
    "มีไหม",
    "มีบทวิเคราะห์",
    "ข้อมูลของ",
)

_EXPLICIT_RUN_CUES: tuple[str, ...] = (
    "สั่งรัน",
    "รันงานวิจัย",
    "รันรายงาน",
    "รัน macro",
    "รัน equity",
    "ดึงข้อมูลใหม่",
    "สดใหม่",
    "ข้อมูลสด",
    "ตั้งแต่ต้น",
    "macro_intel",
    "equity_intel",
    "news_youtube",
    "news_funnel",
    "สร้างการ์ด",
    "ตั้งการ์ด",
    "อัพเดท macro",
    "อัปเดต macro",
    "อัพเดตหุ้น",
    "อัปเดตหุ้น",
)


def classify_hermes_intent(user_message: str, context_refs: Sequence[str] = ()) -> dict[str, bool]:
    """Deterministically classify whether user input asks to read/explain vs run a new research job."""
    lowered = (user_message or "").strip().lower()
    refs_lower = " ".join(context_refs).lower()
    is_read_intent = any(cue in lowered for cue in _READ_INTENT_CUES)
    is_explicit_run = (
        any(cue in lowered for cue in _EXPLICIT_RUN_CUES)
        or ("รัน" in lowered and ("ใหม่" in lowered or "วิจัย" in lowered or "วิเคราะห์" in lowered))
        or ("วิเคราะห์" in lowered and ("ใหม่" in lowered or "สด" in lowered))
        or ("@macro" in refs_lower and any(k in lowered for k in ("รัน", "อัปเดต", "อัพเดท", "ประมวลผล")))
    )
    is_run_order = bool(is_explicit_run and not is_read_intent)
    return {
        "is_read_intent": is_read_intent,
        "is_explicit_run": is_explicit_run,
        "is_run_order": is_run_order,
    }


# Loaded via PromptHarness from prompts/skills/hermes_advisor/SKILL.md
SYSTEM_PROMPT_TEMPLATE = get_harness("hermes_advisor").get_system_prompt(strict=False)


def _extract_text_from_content(content: Any) -> str:
    """Extract clean string text from LangChain content which may be string or list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content) if content is not None else ""


def _split_into_stream_chunks(text: str) -> list[str]:
    """Split text into smooth streaming tokens supporting both Thai (unspaced) and English."""
    raw_tokens = re.findall(r"\S+\s*|\s+", text)
    chunks: list[str] = []
    for token in raw_tokens:
        if len(token) <= 14:
            chunks.append(token)
        else:
            for idx in range(0, len(token), 10):
                chunks.append(token[idx : idx + 10])
    return chunks


def sanitize_message_alternation(lc_messages: list[Any]) -> list[Any]:
    """Ensure strict SystemMessage -> HumanMessage / AIMessage alternation before Gemini calls."""
    if not lc_messages:
        return []
    result: list[Any] = []
    for msg in lc_messages:
        if isinstance(msg, SystemMessage):
            result.append(msg)
            continue
        if isinstance(msg, HumanMessage):
            if result and isinstance(result[-1], HumanMessage):
                merged = f"{_extract_text_from_content(result[-1].content)}\n\n{_extract_text_from_content(msg.content)}".strip()
                result[-1] = HumanMessage(content=merged)
            else:
                result.append(msg)
        elif isinstance(msg, AIMessage):
            # Only merge consecutive plain AIMessages (without tool_calls)
            if (
                result
                and isinstance(result[-1], AIMessage)
                and not getattr(result[-1], "tool_calls", None)
                and not getattr(msg, "tool_calls", None)
            ):
                merged = f"{_extract_text_from_content(result[-1].content)}\n\n{_extract_text_from_content(msg.content)}".strip()
                result[-1] = AIMessage(content=merged)
            else:
                result.append(msg)
        else:
            result.append(msg)
    return result


def run_readonly_subagents_sync(
    tasks: list[dict[str, str]],
    read_only_tools: list[Any],
    model_name: str,
) -> str:
    """Execute up to 3 independent read-only subagent workers in parallel using auxiliary LLM."""
    tool_map = {t.name: t for t in read_only_tools}
    provider = detect_provider(model_name)

    def _run_one(task: dict[str, str]) -> dict[str, str]:
        goal = task.get("goal", "")
        context = task.get("context", "")
        task_id = task.get("id", "sub")
        try:
            llm = get_llm(provider=provider, model_name=model_name, temperature=0.1, task="sandbox_default")
            bound = llm.bind_tools(read_only_tools)
            msgs: list[Any] = [
                SystemMessage(
                    content=(
                        "คุณคือ Leaf Research Subagent (Read-Only) หน้าที่ของคุณคือดึงข้อมูลและวิเคราะห์เฉพาะหัวข้อที่ได้รับมอบหมายอย่างกระชับและอิงตัวเลขจริง "
                        "ห้ามเปลี่ยนแปลง Memory หรือสร้าง Skill"
                    )
                ),
                HumanMessage(content=f"เป้าหมาย: {goal}\nบริบทเพิ่มเติม: {context}".strip()),
            ]
            answer = ""
            for _ in range(4):
                from core.security import sanitize_messages_for_llm
                resp = bound.invoke(sanitize_messages_for_llm(msgs))
                msgs.append(resp)
                tcalls = getattr(resp, "tool_calls", None) or []
                if not tcalls:
                    answer = _extract_text_from_content(resp.content).strip()
                    break
                for tc in tcalls:
                    tname = tc.get("name", "")
                    targs = tc.get("args", {})
                    tid = tc.get("id", "sub_call")
                    tfn = tool_map.get(tname)
                    if tfn is not None:
                        try:
                            out = truncate_tool_output(tfn.invoke(targs), max_chars=ANSWER_CHARS)
                        except Exception as exc:
                            out = f"Tool Error: {exc}"
                    else:
                        out = f"Error: Tool '{tname}' unavailable in read-only subagent."
                    msgs.append(ToolMessage(content=out, tool_call_id=tid))
            if not answer:
                from core.security import sanitize_messages_for_llm
                final_r = llm.invoke(sanitize_messages_for_llm(msgs))
                answer = _extract_text_from_content(final_r.content).strip()
            return {"id": task_id, "goal": goal, "status": "completed", "result": answer[:2500]}
        except Exception as exc:
            return {"id": task_id, "goal": goal, "status": "error", "result": str(exc)}

    capped = tasks[:3]
    with ThreadPoolExecutor(max_workers=max(1, min(3, len(capped)))) as pool:
        results = list(pool.map(_run_one, capped))
    return json.dumps(results, ensure_ascii=False, indent=2)


@dataclass
class _ReplyTurn:
    """What one reply has done so far."""

    dispatched_jobs: list[tuple[str, str]] = field(default_factory=list)
    final_text: str = ""
    total_tool_calls: int = 0
    evolved_this_turn: bool = False
    streamed_live: bool = False
    response: Any = None


def _name_jobs(final_text: str, dispatched_jobs: Sequence[tuple[str, str]]) -> str:
    """Guarantee Job ID presence in text for UI card rendering."""
    for j_id, t_sym in dispatched_jobs:
        stale_match = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", final_text)
        if stale_match and stale_match.group(1) != j_id:
            final_text = final_text.replace(stale_match.group(1), j_id)
            final_text = re.sub(r"\(อ้างอิงตามคำสั่งล่าสุด\)", "(งานวิเคราะห์ฉบับใหม่)", final_text)

        if j_id and j_id not in final_text and "Job ID" not in final_text:
            suffix = (
                f"\n\n(Job ID: {j_id} สำหรับวิเคราะห์หุ้น {t_sym})"
                if t_sym
                else f"\n\n(Job ID: {j_id} สำหรับอัปเดตสภาวะเศรษฐกิจมหภาค Macro Strategy)"
            )
            final_text += suffix
    return final_text


class GeminiStreamEngine:
    """Streams responses from Google Gemini with Hermes self-evolution, memory checkpointing, and compression."""

    _MAX_CACHED_SESSION_PROMPTS = 32

    def __init__(
        self,
        sandbox_root: Path = Path("manager_sandbox"),
        sandbox_adapter: SandboxAdapter | None = None,
    ) -> None:
        self._sandbox_root = Path(sandbox_root)
        self._memory_dir = self._sandbox_root / "memory"
        self._skills_dir = self._sandbox_root / "skills"

        if sandbox_adapter is not None:
            self._sandbox = sandbox_adapter
        else:
            shared = get_sandbox_adapter()
            if shared.root.resolve() == self._sandbox_root.resolve():
                self._sandbox = shared
            else:
                self._sandbox = SandboxAdapter(sandbox_root=self._sandbox_root)

        self._config_file = self._sandbox_root / "config.yaml"
        self._model_name = get_model_name("manager")
        self._tools = get_wrapped_trinity_tools()
        self._tool_map = {t.name: t for t in self._tools}
        self._dispatched_jobs: dict[str, list[dict[str, str]]] = {}
        self._evolution_events: dict[str, list[dict[str, str]]] = {}
        self._tool_activities: dict[str, list[dict[str, str]]] = {}
        self._session_prompts: OrderedDict[str, str] = OrderedDict()

    def _effective_config(self) -> SandboxConfig:
        if self._config_file.is_file():
            return self._sandbox.get_config()
        base = SandboxConfig()
        return SandboxConfig(
            default_model=self._model_name,
            reasoning_model=self._model_name,
            temperature=base.temperature,
            max_consecutive_tool_calls=base.max_consecutive_tool_calls,
        )

    def _resolve_models(self) -> tuple[str, str, float, int]:
        """Return (primary_model, auxiliary_model, temperature, max_consecutive_tool_calls)."""
        cfg = self._effective_config()
        if self._config_file.is_file():
            primary = cfg.reasoning_model or self._model_name
            aux = cfg.default_model or self._model_name
        else:
            primary = self._model_name
            aux = self._model_name
        return primary, aux, cfg.temperature, max(5, cfg.max_consecutive_tool_calls)

    def pop_dispatched_jobs(self, session_id: str) -> list[dict[str, str]]:
        """Return and clear any background jobs dispatched during the current turn."""
        return self._dispatched_jobs.pop(session_id, [])

    def pop_evolution_events(self, session_id: str) -> list[dict[str, str]]:
        """Return and clear self-evolution notifications (skills/memory/compaction) from current turn."""
        return self._evolution_events.pop(session_id, [])

    def pop_tool_activities(self, session_id: str) -> list[dict[str, str]]:
        """Return and clear live tool-activity trace entries recorded in current turn."""
        return self._tool_activities.pop(session_id, [])

    def _record_evolution(self, session_id: str, event: str, target: str, summary: str) -> None:
        self._evolution_events.setdefault(session_id, []).append(
            {"event": event, "target": target, "summary": summary}
        )

    def _record_tool_activity(self, session_id: str, tool_name: str, status: str, detail: str = "") -> None:
        self._tool_activities.setdefault(session_id, []).append(
            {"tool": tool_name, "status": status, "detail": detail[:120]}
        )

    def _enrich_from_context_refs(self, context_refs: Sequence[str]) -> str:
        """Fetch empirical real-time data for explicitly tagged context pills."""
        enrichments: list[str] = []
        for ref in context_refs:
            clean_ref = ref.strip()
            if clean_ref.lower() == "@portfolio":
                tool_fn = self._tool_map.get("get_portfolio_overview")
                if tool_fn:
                    try:
                        enrichments.append(f"[ข้อมูลพอร์ตจริง (@Portfolio)]:\n{tool_fn.invoke({})}")
                    except Exception as e:
                        log.debug("Enrich @Portfolio error: %s", e)
            elif clean_ref.lower() == "@macro":
                tool_fn = self._tool_map.get("get_latest_macro_summary")
                if tool_fn:
                    try:
                        enrichments.append(f"[ข้อมูลภาวะเศรษฐกิจ (@Macro)]:\n{tool_fn.invoke({})}")
                    except Exception as e:
                        log.debug("Enrich @Macro error: %s", e)
            elif clean_ref.lower() == "@digest":
                tool_fn = self._tool_map.get("get_latest_daily_digest")
                if tool_fn:
                    try:
                        enrichments.append(f"[สรุปข่าวรายวัน (@Digest)]:\n{tool_fn.invoke({})}")
                    except Exception as e:
                        log.debug("Enrich @Digest error: %s", e)
            elif clean_ref.lower() == "@essence":
                tool_fn = self._tool_map.get("get_investor_essence_and_buckets")
                if tool_fn:
                    try:
                        enrichments.append(f"[กฎ 5 เสาหลัก & 3 ถังเงิน (@Essence)]:\n{tool_fn.invoke({})}")
                    except Exception as e:
                        log.debug("Enrich @Essence error: %s", e)
            elif clean_ref.startswith("$"):
                ticker = resolve_equity_ticker(clean_ref[1:])
                if ticker:
                    tool_fn = self._tool_map.get("get_equity_report_summary")
                    if tool_fn:
                        try:
                            enrichments.append(f"[บทวิเคราะห์หุ้น {ticker} (${ticker})]:\n{tool_fn.invoke({'ticker': ticker})}")
                        except Exception as e:
                            log.debug("Enrich $%s error: %s", ticker, e)

        return "\n\n".join(enrichments)

    def _load_memory_context(self) -> str:
        sections: list[str] = []

        # 1. USER.md
        user_md = self._memory_dir / "USER.md"
        if user_md.is_file():
            try:
                sections.append(f"### ข้อมูลผู้ใช้ (USER.md):\n{user_md.read_text(encoding='utf-8')}")
            except Exception:
                pass

        # 2. MEMORY.md
        memory_md = self._memory_dir / "MEMORY.md"
        if memory_md.is_file():
            try:
                sections.append(f"### ข้อสรุปพอร์ตและบทเรียนในอดีต (MEMORY.md):\n{memory_md.read_text(encoding='utf-8')}")
            except Exception:
                pass

        # 3. DREAMS.md
        dreams_md = self._memory_dir / "DREAMS.md"
        if dreams_md.is_file():
            try:
                sections.append(f"### ความรู้ที่ตกผลึก (DREAMS.md):\n{dreams_md.read_text(encoding='utf-8')}")
            except Exception:
                pass

        # 4. Compact Skill Index (description capped at 60 chars; full SKILL.md loaded progressively via read_sandbox_skill)
        if self._skills_dir.is_dir():
            active_skills: list[str] = []
            for sp in sorted(self._skills_dir.iterdir()):
                if sp.is_dir() and not sp.name.startswith(".") and sp.name != "_quarantine":
                    sf = sp / "SKILL.md"
                    if sf.is_file():
                        try:
                            fm, _ = parse_skill_frontmatter(sf.read_text(encoding="utf-8"))
                            desc = (fm.get("description") or "User or agent skill").strip()
                            compact_desc = desc[:57] + "..." if len(desc) > 60 else desc
                            active_skills.append(f"- `/{sp.name}` (`{sp.name}`): {compact_desc}")
                        except Exception:
                            active_skills.append(f"- `/{sp.name}` (`{sp.name}`)")
            if active_skills:
                sections.append(
                    "### ดัชนีสกิลวิเคราะห์เฉพาะทางที่มีใน Sandbox (ใช้ read_sandbox_skill เพื่อดูรายละเอียดฉบับเต็ม):\n"
                    + "\n".join(active_skills)
                )

        if sections:
            return "\n\n[บริบทความจำระยะยาวและดัชนีสกิลใน Sandbox]:\n" + "\n\n".join(sections)
        return ""

    def _get_pinned_system_prompt(self, session_id: str) -> str:
        """Return session-pinned byte-stable system prompt to maximize prefix cache hits."""
        cached = self._session_prompts.get(session_id)
        if cached is not None:
            self._session_prompts.move_to_end(session_id)
            return cached
        memory_context = self._load_memory_context()
        system_text = get_harness("hermes_advisor").get_system_prompt(memory_context=memory_context)
        self._session_prompts[session_id] = system_text
        while len(self._session_prompts) > self._MAX_CACHED_SESSION_PROMPTS:
            self._session_prompts.popitem(last=False)
        return system_text

    def _compress_history_messages(
        self,
        session_id: str,
        history: Sequence[AdvisorChatMessage],
        force: bool = False,
    ) -> tuple[list[Any], bool, str]:
        """Apply 2-pass lossless tool pruning + structured compaction when context grows large."""
        msgs = list(history)
        total_chars = sum(len(m.content or "") for m in msgs)
        if not force and len(msgs) <= 16 and total_chars <= 48_000:
            converted: list[Any] = []
            for m in msgs:
                if m.role == "user":
                    converted.append(HumanMessage(content=m.content))
                elif m.role == "assistant":
                    converted.append(AIMessage(content=m.content))
            return converted, False, ""

        # Keep latest 6 messages untouched
        split_idx = max(0, len(msgs) - 6)
        older = msgs[:split_idx]
        recent = msgs[split_idx:]

        # Pass 1: Losslessly shrink huge embedded tool payloads / fenced blocks inside older messages
        pruned_older: list[str] = []
        for m in older:
            text = (m.content or "").strip()
            text = re.sub(r"```[\s\S]{400,}?```", "```[code/data block compacted]```", text)
            if len(text) > 500:
                text = text[:320] + " ...[trimmed]... " + text[-140:]
            role_lbl = "User" if m.role == "user" else "Advisor"
            pruned_older.append(f"- {role_lbl}: {text}")

        # on_pre_compress checkpoint: extract notable durable facts safely to MEMORY.md if small & novel
        checkpoint_note = ""
        if older:
            tickers_seen = sorted(set(re.findall(r"\b[A-Z]{2,5}(?:\.BK)?\b", " ".join(m.content for m in older))))[:8]
            if tickers_seen:
                checkpoint_note = f"- [Session Checkpoint] เคยวิเคราะห์/ตัดสินใจหัวข้อ: {', '.join(tickers_seen)}"
                try:
                    existing_mem = self._sandbox.read_memory("memory")
                    if checkpoint_note not in existing_mem:
                        self._sandbox.update_memory("memory", checkpoint_note, action="add")
                        self._record_evolution(
                            session_id,
                            "memory_checkpoint",
                            "MEMORY.md",
                            f"Pre-compress memory checkpoint ({', '.join(tickers_seen)})",
                        )
                except Exception as exc:
                    log.debug("Pre-compress memory checkpoint skipped: %s", exc)

        # Pass 2: Build compact summary + re-inject preserved pending/in-progress todos
        todo_block = ADVISOR_TODO_STORE.format_for_injection(session_id)
        summary_lines = [
            f"[Compacted History Summary — compressed {len(older)} earlier turns]:",
            *pruned_older[-12:],
        ]
        if todo_block:
            summary_lines.append("")
            summary_lines.append(todo_block)
        summary_text = "\n".join(summary_lines)

        out: list[Any] = [AIMessage(content=summary_text)]
        for m in recent:
            if m.role == "user":
                out.append(HumanMessage(content=m.content))
            elif m.role == "assistant":
                out.append(AIMessage(content=m.content))

        self._record_evolution(
            session_id,
            "context_compressed",
            session_id,
            f"Compacted {len(older)} older turns into structured state summary",
        )
        return out, True, summary_text

    async def _try_slash_command(
        self,
        session_id: str,
        user_message: str,
        history: Sequence[AdvisorChatMessage],
    ) -> tuple[bool, str, str]:
        """Inspect leading /command.

        Returns (handled_directly, direct_reply_text, rewritten_prompt_for_llm).
        """
        stripped = (user_message or "").strip()
        if not stripped.startswith("/"):
            return False, "", user_message

        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/skills":
            snap = self._sandbox.get_snapshot()
            lines = ["### รายการทักษะใน Sandbox (Skills)"]
            if snap.active_skills:
                lines.append("\n**Active Skills:**")
                for s in snap.active_skills:
                    pin_tag = " [PINNED]" if s.pinned else (f" [{s.state.upper()}]" if s.state != "active" else "")
                    lines.append(f"- `/{s.name}`{pin_tag} (use:{s.use_count}, view:{s.view_count}, patch:{s.patch_count}): {s.description}")
            if snap.quarantined_skills:
                lines.append("\n**Quarantined Skills (รอ Approve):**")
                for s in snap.quarantined_skills:
                    lines.append(f"- `{s.name}`: {s.description}")
            if snap.archived_skills:
                lines.append("\n**Archived Skills (ใช้ `/restore <name>` เพื่อกู้คืน):**")
                for s in snap.archived_skills:
                    lines.append(f"- `{s.name}`: {s.description}")
            return True, "\n".join(lines), ""

        if cmd == "/memory":
            snap = self._sandbox.get_snapshot()
            lines = ["### ความจำระยะยาวของที่ปรึกษา (Memory Files)"]
            for mp in snap.memory_previews:
                lines.append(f"\n#### {mp.filename} ({mp.char_count}/{mp.char_limit} chars)")
                content = self._sandbox.read_memory(mp.filename)
                lines.append(content.strip() or "(ว่าง)")
            return True, "\n".join(lines), ""

        if cmd == "/todo":
            items = ADVISOR_TODO_STORE.read(session_id)
            if not items:
                return True, "ยังไม่มีรายการ Todo ในเซสชันนี้ครับ", ""
            lines = ["### รายการ Todo ในเซสชันปัจจุบัน"]
            for it in items:
                lines.append(f"- `{it.id}` [{it.status}] {it.content}")
            return True, "\n".join(lines), ""

        if cmd == "/kernel-reset":
            self._sandbox.reset_kernel(session_id)
            self._record_evolution(session_id, "kernel_reset", session_id, "Reset Python kernel state")
            return True, f"🔄 รีเซ็ต Python Sandbox Kernel สำหรับเซสชัน `{session_id}` เรียบร้อยแล้ว", ""

        if cmd in ("/pin", "/unpin"):
            if not arg:
                return True, f"กรุณาระบุชื่อสกิล เช่น `{cmd} custom_dcf_sensitivity`", ""
            is_pin = cmd == "/pin"
            ok = self._sandbox.pin_skill(arg, pinned=is_pin)
            if ok:
                self._record_evolution(session_id, "skill_pinned" if is_pin else "skill_unpinned", arg, f"{'Pinned' if is_pin else 'Unpinned'} skill '{arg}'")
                return True, f"{'📌 ปักหมุด' if is_pin else 'เลิกปักหมุด'}สกิล `{arg}` เรียบร้อยแล้ว", ""
            return True, f"ไม่พบ Active Skill ชื่อ `{arg}`", ""

        if cmd == "/restore":
            if not arg:
                return True, "กรุณาระบุชื่อสกิลที่ถูก Archive เช่น `/restore old_skill`", ""
            ok = self._sandbox.restore_archived_skill(arg)
            if ok:
                self._record_evolution(session_id, "skill_restored", arg, f"Restored archived skill '{arg}'")
                return True, f"♻️ กู้คืนสกิล `{arg}` กลับมาเป็น Active เรียบร้อยแล้ว", ""
            return True, f"ไม่พบ Archived Skill ชื่อ `{arg}`", ""

        if cmd == "/evolution":
            snap = self._sandbox.get_snapshot()
            if not snap.recent_audit_entries:
                return True, "ยังไม่มีบันทึกวิวัฒนาการใน audit log ครับ", ""
            lines = ["### ประวัติวิวัฒนาการและการทำงานล่าสุดของระบบ (Self-Evolution Log)"]
            for e in snap.recent_audit_entries[:15]:
                lines.append(f"- `{e.ts}` **{e.event}** ({e.target or '-'}): {e.summary}")
            return True, "\n".join(lines), ""

        if cmd == "/compress":
            _, compressed, summary_text = self._compress_history_messages(session_id, history, force=True)
            if compressed:
                return True, f"🗜️ บีบอัดบริบทการสนทนาและทำ Memory Checkpoint เรียบร้อยแล้ว\n\n{summary_text}", ""
            return True, "ประวัติการสนทนายังสั้นอยู่ ไม่จำเป็นต้องบีบอัดครับ", ""

        # Check if cmd matches /<active_skill_name>
        skill_candidate = cmd[1:]
        skill_dir = self._skills_dir / skill_candidate
        if skill_dir.is_dir() and (skill_dir / "SKILL.md").is_file():
            try:
                full_skill = self._sandbox.read_skill(skill_candidate)
                self._sandbox._record_skill_telemetry(skill_candidate, "use_count")
                self._record_evolution(
                    session_id,
                    "skill_invoked",
                    skill_candidate,
                    f"Activated skill '/{skill_candidate}'",
                )
                rewritten = (
                    f"[Activated Sandbox Skill '/{skill_candidate}']\n"
                    f"ทำตามขั้นตอนของสกิลด้านล่างนี้อย่างเคร่งครัด และใช้ run_sandbox_calculation สำหรับเลขทั้งหมด:\n\n"
                    f"{full_skill}\n\n"
                    f"[คำสั่งเพิ่มเติมจากผู้ใช้]: {arg or 'ดำเนินการวิเคราะห์ตามสกิลนี้กับบริบทปัจจุบัน'}"
                )
                return False, "", rewritten
            except Exception as exc:
                return True, f"ไม่สามารถโหลดสกิล `{skill_candidate}` ได้: {exc}", ""

        return False, "", user_message

    async def _user_turn_text(
        self, session_id: str, effective_query: str, context_refs: Sequence[str], is_run_order: bool, history_msgs: list[Any],
    ) -> str:
        """The question with the saved facts it points to and the open checklist."""
        if context_refs:
            cues = ", ".join(context_refs)
            enriched_facts = await asyncio.to_thread(self._enrich_from_context_refs, context_refs)
            if enriched_facts:
                if is_run_order:
                    effective_content = (
                        f"[บริบทที่ผู้ใช้ระบุ: {cues}]\n\n{enriched_facts}\n\n"
                        f"[คำสั่งของผู้ใช้ (สำคัญ: เป็นคำสั่งสั่งรันงานวิจัยใหม่)]: {effective_query}\n"
                        f"[คำแนะนำ: เรียก trigger_deep_research_job ทันที และยืนยันการสร้างการ์ดรอผู้ใช้กดยอมรับก่อนเริ่มรัน ห้ามนำข้อมูลรายงานเก่าในอดีตมาสรุปตอบล่วงหน้า]"
                    )
                else:
                    effective_content = f"[บริบทที่ผู้ใช้ระบุ: {cues}]\n\n{enriched_facts}\n\n[คำถามของผู้ใช้]: {effective_query}"
            else:
                effective_content = f"[บริบทที่ผู้ใช้ระบุ: {cues}]\n{effective_query}"
        else:
            effective_content = effective_query

        # Inject preserved todos in current prompt turn if any exist and weren't just compressed into history
        todo_reminder = ADVISOR_TODO_STORE.format_for_injection(session_id)
        if todo_reminder and not any("[Active Task Checklist]" in _extract_text_from_content(m.content) for m in history_msgs):
            effective_content = f"{todo_reminder}\n\n{effective_content}"
        return effective_content

    def _open_llm(self) -> tuple[Any, int]:
        primary_model, aux_model, temp, max_tool_turns = self._resolve_models()
        provider = detect_provider(primary_model)
        try:
            llm = get_llm(provider=provider, model_name=primary_model, temperature=temp, task="sandbox_default")
        except Exception as exc:
            log.warning("Primary model %s init failed (%s), falling back to %s", primary_model, exc, aux_model)
            llm = get_llm(provider=detect_provider(aux_model), model_name=aux_model, temperature=temp, task="sandbox_default")
        return llm, max_tool_turns

    async def _ask_once(self, llm_with_tools: Any, messages: list[Any], turn: _ReplyTurn) -> AsyncIterator[str]:
        """One answer of the model; its text goes out as it comes unless it is asking for tools."""
        from core.security import sanitize_messages_for_llm

        safe_outbound_messages = sanitize_messages_for_llm(messages)
        response: Any = None
        can_stream = isinstance(llm_with_tools, Runnable)
        if can_stream:
            aggregated: Any = None
            buffered_deltas: list[str] = []
            streamed_this_step = False
            async for chunk in llm_with_tools.astream(safe_outbound_messages):
                aggregated = chunk if aggregated is None else (aggregated + chunk)
                has_tc_chunks = bool(getattr(aggregated, "tool_call_chunks", None) or getattr(aggregated, "tool_calls", None))
                delta = _extract_text_from_content(getattr(chunk, "content", ""))
                if delta:
                    if has_tc_chunks:
                        continue
                    if not streamed_this_step and len(buffered_deltas) < 2:
                        buffered_deltas.append(delta)
                    else:
                        if buffered_deltas:
                            for bd in buffered_deltas:
                                clean_bd, _ = redact_for_egress(bd)
                                yield clean_bd
                            buffered_deltas.clear()
                        streamed_this_step = True
                        clean_delta, _ = redact_for_egress(delta)
                        yield clean_delta
            response = aggregated if aggregated is not None else AIMessage(content="")
            if not (getattr(response, "tool_calls", None)) and buffered_deltas:
                for bd in buffered_deltas:
                    clean_bd, _ = redact_for_egress(bd)
                    yield clean_bd
                streamed_this_step = True
            if streamed_this_step and not getattr(response, "tool_calls", None):
                turn.streamed_live = True
        else:
            response = await llm_with_tools.ainvoke(safe_outbound_messages)
        turn.response = response

    async def _run_tool(
        self, session_id: str, tool_call: Any, turn: _ReplyTurn, is_read_intent: bool, is_explicit_run: bool,
    ) -> ToolMessage:
        turn.total_tool_calls += 1
        name = str(tool_call.get("name") or "")
        args = tool_call.get("args", {}) or {}
        tool_id = str(tool_call.get("id") or f"call_{turn.total_tool_calls}")
        self._record_tool_activity(session_id, name, "running")

        tool_fn = self._tool_map.get(name)
        if name == "trigger_deep_research_job" and is_read_intent and not is_explicit_run:
            result_str = (
                "ไม่อนุญาตให้เรียก trigger_deep_research_job ในคำถามโหมดอ่าน/อธิบายบทวิเคราะห์ "
                "กรุณาเรียก get_equity_report_summary(ticker=...) หรือ get_latest_macro_summary() "
                "เพื่ออ่านบทวิเคราะห์ที่มีอยู่แล้วมาอธิบายให้ผู้ใช้แทน"
            )
        elif tool_fn is not None:
            try:
                result = await asyncio.to_thread(tool_fn.invoke, args)
                result_str = str(result)
                if name in ("save_sandbox_skill", "patch_sandbox_skill", "update_advisor_memory"):
                    turn.evolved_this_turn = True
                    target = str(args.get("skill_name") or args.get("target") or "sandbox")
                    self._record_evolution(session_id, name, target, result_str[:160])

                if name == "trigger_deep_research_job":
                    m = re.search(r"Job ID:\s*([a-zA-Z0-9_\-]+)", result_str, re.IGNORECASE)
                    j_id = m.group(1) if m else result_str.strip()
                    raw_ticker_arg = str(args.get("ticker", "")).strip()
                    ticker_arg = resolve_equity_ticker(raw_ticker_arg) if raw_ticker_arg else ""
                    r_type = str(args.get("research_type", "equity_intel" if ticker_arg else "macro_intel")).strip()
                    turn.dispatched_jobs.append((j_id, ticker_arg))
                    self._dispatched_jobs.setdefault(session_id, []).append({
                        "job_id": j_id,
                        "ticker": ticker_arg,
                        "job_type": r_type,
                    })
            except Exception as exc:
                result_str = f"Tool Error: {exc}"
                self._record_tool_activity(session_id, name, "error", str(exc))
        else:
            result_str = f"Error: Tool '{name}' not found."

        self._record_tool_activity(session_id, name, "completed")
        return ToolMessage(content=result_str, tool_call_id=tool_id)

    async def _dispatch_ordered_run(
        self, session_id: str, user_message: str, context_refs: Sequence[str], turn: _ReplyTurn,
    ) -> None:
        """Fallback safety net ONLY when user explicitly ordered a new research run and LLM failed to invoke tool."""
        user_msg_lower = user_message.lower()
        macro_cues = ["macro_intel", "อัพเดท macro", "อัปเดต macro", "รันรายงานเศรษฐกิจ", "สั่งรันงานวิจัย", "วิเคราะห์ภาพรวมเศรษฐกิจ"]
        has_macro_run_intent = any(c in user_msg_lower for c in macro_cues) or ("@macro" in " ".join(context_refs).lower() and any(k in user_message for k in ["รัน", "อัปเดต", "อัพเดท", "ประมวลผล"]))
        equity_match = re.search(r"(?:วิเคราะห์หุ้น|อัปเดตหุ้น|อัพเดตหุ้น|หุ้น)\s*([A-Za-z0-9.\-]{1,12})\b", user_message)
        alias_matches = find_company_alias_matches(user_message)
        has_equity_run_intent = bool(equity_match or alias_matches or "equity_intel" in user_msg_lower)

        trigger_tool = self._tool_map.get("trigger_deep_research_job")
        if trigger_tool:
            if has_macro_run_intent and not has_equity_run_intent:
                try:
                    res = await asyncio.to_thread(trigger_tool.invoke, {"research_type": "macro_intel", "ticker": ""})
                    m = re.search(r"Job ID:\s*([a-zA-Z0-9_\-]+)", str(res), re.IGNORECASE)
                    j_id = m.group(1) if m else str(res).strip()
                    turn.dispatched_jobs.append((j_id, ""))
                    self._dispatched_jobs.setdefault(session_id, []).append({
                        "job_id": j_id,
                        "ticker": "",
                        "job_type": "macro_intel",
                    })
                except Exception as e:
                    log.warning("Fallback macro research dispatch failed: %s", e)
            elif has_equity_run_intent:
                raw_sym = equity_match.group(1) if equity_match else (alias_matches[0] if alias_matches else "")
                target_sym = resolve_equity_ticker(raw_sym) if raw_sym else ""
                if not target_sym:
                    for ref in context_refs:
                        if ref.startswith("$"):
                            target_sym = resolve_equity_ticker(ref[1:])
                            break
                try:
                    res = await asyncio.to_thread(trigger_tool.invoke, {"research_type": "equity_intel", "ticker": target_sym})
                    m = re.search(r"Job ID:\s*([a-zA-Z0-9_\-]+)", str(res), re.IGNORECASE)
                    j_id = m.group(1) if m else str(res).strip()
                    turn.dispatched_jobs.append((j_id, target_sym))
                    self._dispatched_jobs.setdefault(session_id, []).append({
                        "job_id": j_id,
                        "ticker": target_sym,
                        "job_type": "equity_intel",
                    })
                except Exception as e:
                    log.warning("Fallback equity research dispatch failed: %s", e)

    async def stream_reply(
        self,
        session_id: str,
        user_message: str,
        context_refs: Sequence[str] = (),
        history: Sequence[AdvisorChatMessage] = (),
    ) -> AsyncIterator[str]:
        """Stream reply using Gemini LLM with tool resolution, compression, and self-evolution tracking."""
        session_tok = ACTIVE_ADVISOR_SESSION_ID.set(session_id)
        try:
            handled_slash, direct_reply, prompt_override = await self._try_slash_command(
                session_id, user_message, history
            )
            if handled_slash:
                for chunk in _split_into_stream_chunks(direct_reply):
                    yield chunk
                    await asyncio.sleep(0.01)
                return

            system_text = self._get_pinned_system_prompt(session_id)
            history_msgs, _, _ = self._compress_history_messages(session_id, history, force=False)
            messages: list[Any] = [SystemMessage(content=system_text), *history_msgs]

            effective_query = prompt_override or user_message
            intent = classify_hermes_intent(user_message, context_refs)
            is_read_intent = intent["is_read_intent"]
            is_explicit_run = intent["is_explicit_run"]
            is_run_order = intent["is_run_order"]

            effective_content = await self._user_turn_text(session_id, effective_query, context_refs, is_run_order, history_msgs)
            messages.append(HumanMessage(content=effective_content))
            messages = sanitize_message_alternation(messages)

            llm, max_tool_turns = self._open_llm()
            llm_with_tools = llm.bind_tools(self._tools)

            turn = _ReplyTurn()

            from core.security import sanitize_messages_for_llm

            for _ in range(max_tool_turns):
                async with aclosing(self._ask_once(llm_with_tools, messages, turn)) as deltas:
                    async for delta in deltas:
                        yield delta
                response = turn.response
                messages.append(response)

                if getattr(response, "tool_calls", None) and len(response.tool_calls) > 0:
                    for tool_call in response.tool_calls:
                        messages.append(await self._run_tool(session_id, tool_call, turn, is_read_intent, is_explicit_run))
                else:
                    turn.final_text = _extract_text_from_content(response.content).strip()
                    break

            if not turn.final_text and not turn.streamed_live:
                final_res = await llm.ainvoke(sanitize_messages_for_llm(messages))
                messages.append(final_res)
                turn.final_text = _extract_text_from_content(final_res.content).strip()

            if not turn.dispatched_jobs and is_run_order:
                await self._dispatch_ordered_run(session_id, user_message, context_refs, turn)

            # Guarantee Job ID presence in text for UI card rendering
            if turn.dispatched_jobs and not turn.streamed_live:
                turn.final_text = _name_jobs(turn.final_text, turn.dispatched_jobs)

            # Periodic self-learning nudge telemetry on heavy multi-tool turns (>= 3 tool calls without self-evolution)
            if turn.total_tool_calls >= 3 and not turn.evolved_this_turn:
                self._record_evolution(
                    session_id,
                    "learning_nudge",
                    "sandbox",
                    f"Completed {turn.total_tool_calls}-step workflow — candidate for reusable skill or memory distillation",
                )

            if not turn.final_text or turn.streamed_live:
                return

            redacted_text, _ = redact_for_egress(turn.final_text)
            for chunk in _split_into_stream_chunks(redacted_text):
                yield chunk
                await asyncio.sleep(0.015)
        finally:
            ACTIVE_ADVISOR_SESSION_ID.reset(session_tok)
