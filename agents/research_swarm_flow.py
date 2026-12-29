import os
import re
import time
import uuid
import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field
from application.knowledge.note_write_ports import KnowledgeNoteWritePort
from tools.archivist.composition import build_knowledge_note_writer

from agents.archivist_agent import create_archivist
from agents.macro_quant_agent import create_macro_quant
from agents.macro_economist_agent import create_macro_economist
from agents.strategic_allocator import invoke_strategic_allocator
from agents.equity_quant_agent import create_equity_quant
from agents.equity_narrative_agent import create_equity_narrative
from agents.equity_synthesizer import invoke_equity_synthesizer
from schemas.macro_schemas import MacroStrategyDirection, MarketObservable, QuantScore
from schemas.micro_quant_schemas import (
    QuantSignals,
    EquitySentimentContext,
    MicroQuantOutput,
    ThesisDeltaSummary,
    PortfolioHoldingContext,
)
from tools.macro.report_formatter import format_macro_strategy_report, write_strategy_json_sidecar
from tools.macro.ingest import fetch_and_save_macro_snapshots
from tools.market.equity_report_formatter import format_equity_analysis_report
from tools.market.quant_history import save_equity_quant_snapshot
from tools.market.equity_sidecar import write_equity_sidecar
from tools.market.ticker_resolver import find_company_alias_matches, resolve_equity_ticker
from core.agent_log import log_turn_start, log_manager_plan, log_worker_result, log_system_action, log_routing
from core.llm_factory import detect_provider, get_llm
from core.logger import get_logger
from core.model_registry import get_model_name
from core.portfolio.stock_cap import DEFAULT_STOCK_CAP, StockCap
from core.prompt_harness import get_harness
from core.security import sanitize_messages_for_llm
from core.tool_harness import runaway_guard_scope
from core.utils import normalize_content
from core.verification_loop import invoke_react_with_verification, strip_json_envelope
from agents.pipelines.archivist_helpers import (
    build_archivist_task_instruction,
    resolve_archivist_verification_spec,
)
from agents.pipelines.macro_helpers import (
    build_economist_fallback_dict,
    canonicalize_macro_report_direction,
    enrich_macro_direction_post_allocation,
    prepare_allocator_quant_payload,
    resolve_sector_context_for_economist,
    resolve_sector_context_for_quant,
)
from agents.pipelines.equity_helpers import (
    build_equity_narrative_fallback_dict,
    build_fallback_equity_output,
    build_provisional_equity_output,
    build_synthesized_equity_output,
    compute_thesis_delta_from_vault,
    load_portfolio_holding_context,
    sanitize_quant_payload_for_llm,
)

log = get_logger(__name__)


def _msg_role(m) -> str:
    return "human" if isinstance(m, HumanMessage) else "assistant"


# Single-tier config: ทุก agent อ่านรุ่นโมเดลแบบ dynamic จาก core.model_registry
# Fallback chain (core/llm_factory.FALLBACK_MODEL) = openai/gpt-oss-120b:free (OpenRouter)
_SUMMARY_SOURCE_CHAR_LIMIT = 24000


def generate_manager_summary(instruction: str, deliverables: list[tuple[str, str]]) -> str | None:
    """Create a user-facing Manager summary from completed specialist deliverables."""
    source_sections: list[str] = []
    remaining = _SUMMARY_SOURCE_CHAR_LIMIT
    for node_name, content in deliverables:
        normalized = normalize_content(content).strip()
        if not normalized or remaining <= 0:
            continue
        excerpt = normalized[:remaining]
        source_sections.append(f"## {node_name}\n{excerpt}")
        remaining -= len(excerpt)

    if not source_sections:
        return None

    prompt = "\n\n".join(source_sections)
    try:
        manager_model = get_model_name("manager")
        model = get_llm(
            provider=detect_provider(manager_model),
            model_name=manager_model,
            temperature=0.2,
            use_fallback=True,
            task="manager",
        )
        harness = get_harness("research_swarm_supervisor")
        safe_messages = sanitize_messages_for_llm(
            [
                {"role": "system", "content": harness.get_system_prompt()},
                {
                    "role": "user",
                    "content": harness.get_skill_text(
                        "HUMAN.md",
                        instruction=instruction,
                        deliverables=prompt,
                    ),
                },
            ]
        )
        response = model.invoke(safe_messages)
        summary = normalize_content(getattr(response, "content", "")).strip()
        return summary or None
    except Exception as exc:
        log.warning("MANAGER_SUMMARY | status=failed | error=%s", exc)
        return None


class RouteMeta(TypedDict, total=False):
    """Routing metadata เพิ่มใน state ของ graph — แทน string prefix แบบเดิม"""
    source: str   # "manager" | "macro_quant" | "equity_intel"
    target: str   # "archivist" | "macro_intel" | "equity_intel" | "user"
    save_to_vault: bool
    worker_started_at: float | None





def _merge_route_meta(prev: Optional[RouteMeta], next_: Optional[RouteMeta]) -> RouteMeta:
    """Reducer for route_meta when concurrent graph nodes update in the same step."""
    if not prev:
        return next_ or {}
    if not next_:
        return prev
    return {**prev, **next_}


class AgentState(MessagesState):
    """MessagesState + routing metadata + pending multi-task queue + replan safety"""
    route_meta: Annotated[RouteMeta, _merge_route_meta]
    task_queue: list[dict]
    replan_count: int
    turn_id: str
    research_error: Optional[str]

    # Macro Pipeline State
    quant_raw: Optional[str]
    quant_score: Optional[dict]
    sector_rotation_snapshot_id: Optional[str]
    sector_rotation_context: Optional[dict]
    sector_context_status: Optional[dict]
    macro_run_id: Optional[str]
    macro_run_started_at: Optional[str]
    macro_task_run_id: Optional[str]
    macro_task_started_at: Optional[str]
    macro_task_sequence: int
    narrative_raw: Optional[str]
    narrative_context: Optional[dict]

    # Equity Intel Pipeline State
    equity_quant_raw: Optional[str]
    equity_quant_score: Optional[dict]
    equity_narrative_raw: Optional[str]
    equity_narrative_context: Optional[dict]
    equity_save_to_vault: Optional[bool]
    equity_output: Optional[dict[str, Any]]
    equity_news_raw: Optional[str]
    equity_thesis_delta: Optional[dict]
    equity_portfolio_context: Optional[dict]


class WorkerTask(BaseModel):
    """งานย่อย 1 ชิ้น ที่ route ไปยัง worker หนึ่งตัว"""
    target: Literal["archivist", "macro_intel", "equity_intel"]
    instruction: str = Field(
        description="คำสั่งสำหรับ worker ตัวนี้ — กระชับ ชัดเจน ตัดคำนำหน้า/คำพ่วงที่ไม่เกี่ยวออก"
    )
    save_to_vault: bool = Field(
        default=True,
        description="ใช้กับ target == 'equity_intel' เท่านั้น — True = ส่งผลให้ Archivist บันทึก, "
                    "False = แค่วิเคราะห์แล้วแสดง ไม่เซฟ "
                    "(เลือก False เมื่อผู้ใช้บอกชัดเจน เช่น 'ดูเฉยๆ', 'ไม่ต้องเซฟ', 'แค่อยากรู้')",
    )

    from pydantic import model_validator
    @model_validator(mode='before')
    @classmethod
    def alias_target(cls, values):
        if isinstance(values, dict) and values.get("target") == "macro_analyst":
            values["target"] = "macro_intel"
        return values


class RouterDecision(BaseModel):
    """แผนการทำงานของ turn นี้ — แตกคำขอ user เป็นรายการ task ตามลำดับ"""
    tasks: list[WorkerTask] = Field(
        default_factory=list,
        description="รายการงานเรียงตามลำดับที่ต้องทำ (1 task = 1 worker call) — "
                    "ว่าง [] เมื่อ Manager ตอบ user ได้เองโดยไม่ต้องเรียก worker",
    )
    response_text: str = Field(
        default="",
        description="คำตอบที่ส่งกลับให้ผู้ใช้โดยตรง (ภาษาไทย กระชับ) — ใช้เมื่อ tasks ว่างเท่านั้น",
    )


_EXCHANGE_SUFFIXES = r"(?:BK|US|HK|T|SI|SG|L|AX|TO|PA|DE|SW|KS|KQ|TW|TWO|SS|SZ|NS|BO|KL|JK|VN)"
_TICKER_TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9])("
    rf"[A-Z0-9]{{2,10}}\.{_EXCHANGE_SUFFIXES}"
    rf"|[0-9]{{4,5}}\.[A-Z]{{1,3}}"
    rf"|(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*[0-9])[A-Z0-9]{{3,6}}(?:[.-][A-Z0-9]{{1,3}})?"
    rf"|[A-Z]{{2,6}}(?:REIT|HOTEL)"
    rf"|[A-Z]{{2,6}}(?:[.-][A-Z0-9]{{1,3}})?"
    rf")(?![A-Za-z0-9])"
)
_NON_TICKER_ALNUM_RE = re.compile(
    r"^(?:Q[1-4]|H[12]|FY\d{2,4}|\d{1,2}[YMDW]|B2[BC]|P2P|WEB\d|[2-6]G|K\d{1,2}|S\d{1,2})$"
)
_EXPLICIT_EQUITY_PHRASE_RE = re.compile(
    r"(?:วิเคราะห์หุ้น|เจาะลึกหุ้น|หุ้น|วิเคราะห์ตัว|stock|ticker)\s+([^,\n\r]+)",
    re.IGNORECASE,
)
_EXPLICIT_SINGLE_TICKER_RE = re.compile(
    r"(?:วิเคราะห์หุ้น|หุ้น|stock|ticker)\s+([A-Z])(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_NON_TICKER_UPPER_TOKENS = frozenset({
    # Currencies & Nations
    "USD", "THB", "EUR", "JPY", "CNY", "GBP", "USA", "US", "TH", "EU", "UK", "EM", "DM", "APAC", "LATAM",
    # Macro Indicators & Policies
    "GDP", "CPI", "PPI", "PCE", "FED", "BOT", "ECB", "BOJ", "FOMC", "OPEC",
    "PMI", "ISM", "NFP", "JOLTS", "M2", "VIX", "DXY", "WTI", "GOLD", "XAU",
    "HYG", "LQD", "TLT", "SOFR", "MOVE", "FRED", "FMP",
    # Financial Metrics
    "ETF", "SET", "MAI", "DCF", "PE", "PBV", "ROE", "ROA", "EPS", "YOY",
    "QOQ", "MOM", "YTD", "QTD", "MTD", "CAGR", "ERP", "WACC", "CAPEX", "OPEX", "FCF", "EBITDA", "EBIT",
    "VALUATION", "FUNDAMENTALS", "EARNINGS", "REVENUE", "SENTIMENT",
    # System, Tech & Formats
    "AI", "IT", "EV", "ESG", "VAULT", "MACRO", "EQUITY", "SWARM", "NEWS",
    "API", "LLM", "JSON", "SQL", "PDF", "URL", "HTTP", "HTTPS", "WWW", "COM", "RSS", "CSV", "YOUTUBE",
    # Command & Grammar Stopwords
    "DEEP", "DIVE", "STOCK", "STOCKS", "TICKER", "ANALYZE", "ANALYSIS", "VS", "AND", "OR",
    "THE", "FOR", "TO", "IN", "ON", "AT", "BY", "WITH", "FROM", "OF",
    "NEW", "LATEST", "REPORT", "SUMMARY", "DIGEST", "VIEW", "CHECK", "PLEASE", "DETAIL",
    "EXPLAIN", "READ",
})
_NO_SAVE_KEYWORDS = ("ไม่ต้องเซฟ", "ดูเฉยๆ", "แค่อยากรู้", "เช็คเฉยๆ", "no save", "ไม่ต้องบันทึก")
_ARCHIVIST_KEYWORDS = (
    "entity_type:", "book_note", "book note", "ค้นหาใน vault", "ใน vault",
    "สุขภาพ vault", "orphan", "weekly digest", "digest", "สรุป youtube",
    "สรุปคลิป", "สรุปบทความ", "สรุป pdf", "บันทึกลง vault",
)
_MACRO_MARKET_KEYWORDS = (
    "ตลาดหุ้น", "ภาพรวมตลาด", "ตลาดโลก", "sector rotation", "หมุนเวียนกลุ่ม",
    "ดัชนีหุ้น", "กลุ่มอุตสาหกรรม", "เงินเฟ้อ", "เศรษฐกิจ", "yield curve",
    "ดอกเบี้ย", "นโยบายการเงิน", "fed", "bot", "fomc", "gdp", "cpi", "pce",
    "vix", "dxy", "macro", "สภาวะตลาด", "ภาวะตลาด", "สินทรัพย์เสี่ยง", "พันธบัตร", "treasury",
)
_EQUITY_KEYWORDS = ("หุ้น", "equity", "stock", "ticker")


def _is_valid_ticker_candidate(token: str) -> bool:
    return bool(
        token
        and token not in _NON_TICKER_UPPER_TOKENS
        and not token.isdigit()
        and not _NON_TICKER_ALNUM_RE.fullmatch(token)
    )


def _extract_ticker_candidates(text: str) -> list[str]:
    """Extract candidate stock tickers from raw query with support for multi-ticker, foreign & hyphenated."""
    # 0. Strip URLs to prevent url path tokens (like youtube video IDs) from being misidentified as tickers
    clean_text = re.sub(r"https?://\S+", "", text)
    found: list[str] = []

    # 1. Regex find in entire string (e.g. AAPL, BRK-B, PTT.BK, COM7.BK, 7203.T)
    for m in _TICKER_TOKEN_RE.finditer(clean_text):
        cand = m.group(1).strip()
        if _is_valid_ticker_candidate(cand):
            found.append(resolve_equity_ticker(cand))

    # 2. Check explicit single-letter tickers (e.g. "หุ้น V" or "ticker T")
    for m in _EXPLICIT_SINGLE_TICKER_RE.finditer(clean_text):
        cand = m.group(1).strip().upper()
        if _is_valid_ticker_candidate(cand):
            found.append(resolve_equity_ticker(cand))

    # 3. Check explicit equity phrase if none or case-insensitive (e.g. "วิเคราะห์หุ้น aapl และ nvda")
    phrase_match = _EXPLICIT_EQUITY_PHRASE_RE.search(clean_text)
    if phrase_match:
        phrase = phrase_match.group(1)
        raw_words = re.split(r"[\s,;และ&/]+", phrase)
        for w in raw_words:
            w_clean = re.sub(r"^[^\w]+|[^\w]+$", "", w).upper()
            if not _is_valid_ticker_candidate(w_clean):
                continue
            # Use the same ticker shape as free-text extraction. Longer company
            # names are resolved through curated aliases below, not guessed as symbols.
            if _TICKER_TOKEN_RE.fullmatch(w_clean):
                found.append(resolve_equity_ticker(w_clean))

    # 4. Also detect curated company names / aliases anywhere in text (e.g. INTEL -> INTC)
    for alias_ticker in find_company_alias_matches(clean_text):
        found.append(alias_ticker)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def classify_research_tasks(instruction: str) -> RouterDecision:
    """Deterministic 0ms task classifier replacing the legacy LLM router."""
    text = (instruction or "").strip()
    if not text:
        return RouterDecision(tasks=[], response_text="ขอโทษครับ ผมยังไม่เข้าใจคำสั่ง ลองพิมพ์ใหม่อีกครั้งได้ไหมครับ")

    lowered = text.lower()
    save_to_vault = not any(kw in lowered for kw in _NO_SAVE_KEYWORDS)

    # Check for archivist / ingestion queries (Vault search, YouTube, URL, PDF, Weekly Digest)
    has_url_or_doc = any(kw in lowered for kw in ("youtube.com", "youtu.be", ".pdf", "http://", "https://"))
    is_archivist_query = (
        any(kw in lowered for kw in _ARCHIVIST_KEYWORDS)
        or has_url_or_doc
        or ("vault" in lowered and not any(eq in lowered for eq in _EQUITY_KEYWORDS))
    )
    if is_archivist_query:
        return RouterDecision(
            tasks=[WorkerTask(target="archivist", instruction=text, save_to_vault=save_to_vault)]
        )

    ticker_candidates = _extract_ticker_candidates(text)
    if ticker_candidates:
        if len(ticker_candidates) == 1:
            tasks = [WorkerTask(target="equity_intel", instruction=text, save_to_vault=save_to_vault)]
        else:
            tasks = [
                WorkerTask(
                    target="equity_intel",
                    instruction=f"วิเคราะห์หุ้น {tk}",
                    save_to_vault=save_to_vault,
                )
                for tk in ticker_candidates
            ]
        return RouterDecision(tasks=tasks)

    # If general stock market / macro keywords are present without specific stock tickers, route to macro_intel
    if any(kw in lowered for kw in _MACRO_MARKET_KEYWORDS):
        return RouterDecision(
            tasks=[WorkerTask(target="macro_intel", instruction=text, save_to_vault=save_to_vault)]
        )

    if any(kw in lowered for kw in _EQUITY_KEYWORDS):
        return RouterDecision(
            tasks=[WorkerTask(target="equity_intel", instruction=text, save_to_vault=save_to_vault)]
        )

    return RouterDecision(
        tasks=[WorkerTask(target="macro_intel", instruction=text, save_to_vault=save_to_vault)]
    )


def _is_worker_error(messages: list) -> str | None:
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, AIMessage):
        return None
    content = normalize_content(last.content).strip()
    if content.startswith("Error:") or content.startswith("Error "):
        return content
    return None



def _has_entity_frontmatter(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return False
    head = "\n".join(stripped.splitlines()[:30])
    return "entity_type:" in head


@lru_cache(maxsize=8)
def _get_cached_llm(provider: str, model_name: str, task: str, use_fallback: bool = True):
    return get_llm(provider=provider, model_name=model_name, use_fallback=use_fallback, task=task)


def _get_archivist_graph(instruction: str | None = None):
    model_name = get_model_name("archivist")
    llm = _get_cached_llm(detect_provider(model_name), model_name, "archivist")
    return create_archivist(llm, instruction=instruction)


def _get_macro_quant_graph(instruction: str | None = None):
    model_name = get_model_name("macro_quant")
    llm = _get_cached_llm(detect_provider(model_name), model_name, "macro_quant")
    return create_macro_quant(llm, instruction=instruction)


@lru_cache(maxsize=1)
def _get_macro_economist_graph():
    model_name = get_model_name("economist")
    return create_macro_economist(get_llm(provider=detect_provider(model_name), model_name=model_name, use_fallback=True, task="economist"))


def _get_equity_quant_graph(instruction: str | None = None):
    model_name = get_model_name("equity_quant")
    llm = _get_cached_llm(detect_provider(model_name), model_name, "equity_quant")
    return create_equity_quant(llm, instruction=instruction)


@lru_cache(maxsize=1)
def _get_equity_narrative_graph():
    model_name = get_model_name("equity_narrative")
    return create_equity_narrative(get_llm(provider=detect_provider(model_name), model_name=model_name, use_fallback=True, task="equity_narrative"))


def extract_worker_reply(messages: list, *, preferred_tool_name: str | None = None) -> str:
    if not messages:
        return ""
    start_idx = 0
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage) and getattr(messages[i], "name", None) == "manager":
            start_idx = i
            break
    recent_msgs = messages[start_idx:]
    if not recent_msgs:
        return ""
    if preferred_tool_name:
        for message in reversed(recent_msgs):
            if isinstance(message, ToolMessage) and message.name == preferred_tool_name:
                return normalize_content(message.content)
    ai_msg = next(
        (m for m in reversed(recent_msgs) if isinstance(m, AIMessage) and normalize_content(getattr(m, "content", "")).strip()),
        None,
    )
    if ai_msg is not None:
        return normalize_content(ai_msg.content)
    tool_msg = next((m for m in reversed(recent_msgs) if isinstance(m, ToolMessage)), None)
    if tool_msg is not None:
        return normalize_content(tool_msg.content)
    return normalize_content(getattr(recent_msgs[-1], "content", ""))


def _get_elapsed(meta: dict) -> float | None:
    started_at = meta.get("worker_started_at")
    if started_at is None or not isinstance(started_at, (int, float)):
        return None
    elapsed = time.monotonic() - started_at
    return elapsed if elapsed >= 0 else None


def build_graph(
    checkpointer=None,
    note_writer: Optional[KnowledgeNoteWritePort] = None,
    stock_cap: StockCap = DEFAULT_STOCK_CAP,
) -> StateGraph:
    note_writer = note_writer or build_knowledge_note_writer()
    macro_economist_graph = _get_macro_economist_graph()
    equity_narrative_graph = _get_equity_narrative_graph()

    def supervisor_node(state: AgentState, config: RunnableConfig) -> Command[Literal["prepare_archivist", "macro_quant", "equity_quant", "__end__"]]:
        messages = state["messages"]
        turn_id = state.get("turn_id")
        macro_run_id = state.get("macro_run_id")
        macro_run_started_at = state.get("macro_run_started_at")
        is_new_turn = False

        if isinstance(messages[-1], HumanMessage) and getattr(messages[-1], "name", None) != "manager":
            is_new_turn = True
            turn_id = uuid.uuid4().hex[:8]
            config_meta = (config or {}).get("metadata", {}) if isinstance(config, dict) else {}
            macro_run_id = str(config_meta.get("job_id") or turn_id)
            macro_run_started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            user_instruction = normalize_content(messages[-1].content)
            log_turn_start(turn_id, user_instruction)

            existing_queue = state.get("task_queue")
            if existing_queue:
                decision = RouterDecision(tasks=[WorkerTask(**t) if isinstance(t, dict) else t for t in existing_queue])
            else:
                decision = classify_research_tasks(user_instruction)
            log.info("ROUTE_PLAN | tasks=%d | turn=%s", len(decision.tasks), turn_id)

            if not decision.tasks:
                reply = decision.response_text.strip() or "ขอโทษครับ ผมยังไม่เข้าใจคำสั่ง ลองพิมพ์ใหม่อีกครั้งได้ไหมครับ"
                log_worker_result(turn_id, "manager", reply, status="info")
                return Command(
                    goto=END,
                    update={
                        "research_error": None,
                        "messages": [AIMessage(content=reply)],
                        "route_meta": {"source": "manager", "target": "user"},
                        "task_queue": [],
                        "replan_count": 0,
                        "turn_id": turn_id,
                        "macro_run_id": macro_run_id,
                        "macro_run_started_at": macro_run_started_at,
                        "macro_task_run_id": None,
                        "macro_task_started_at": None,
                        "macro_task_sequence": 0,
                        "sector_rotation_snapshot_id": None,
                        "sector_rotation_context": None,
                        "sector_context_status": None,
                        "quant_raw": None,
                        "quant_score": None,
                        "narrative_raw": None,
                        "narrative_context": None,
                    },
                )
            log_manager_plan(turn_id, [t.model_dump() for t in decision.tasks])
            queue = [t.model_dump() for t in decision.tasks]
            messages_update = []
            replan_count_update = 0
        else:
            error_msg = _is_worker_error(messages)
            replan_count = state.get("replan_count", 0)

            if error_msg:
                log.warning("worker error detected, short-circuiting: %s", error_msg[:100])
                log_system_action(turn_id, "Worker Error Terminated", error_msg, status="warning")
                return Command(
                    goto=END,
                    update={
                        "messages": [AIMessage(content=f"ขออภัยครับ ระบบพยายามแก้ปัญหาแล้วแต่ยังไม่สำเร็จ: {error_msg}")],
                        "research_error": error_msg,
                        "route_meta": {"source": "manager", "target": "user"},
                        "task_queue": [],
                        "replan_count": replan_count,
                        "turn_id": turn_id,
                    },
                )
            else:
                queue = state.get("task_queue") or []
                messages_update = []
                replan_count_update = replan_count

        if not queue:
            return Command(
                goto=END,
                update={"replan_count": 0, "turn_id": turn_id}
            )

        task, rest = queue[0], queue[1:]
        target = task["target"]
        meta: RouteMeta = {"source": "manager", "target": target}
        if target in ("equity_intel",):
            meta["save_to_vault"] = task.get("save_to_vault", True)

        meta["worker_started_at"] = time.monotonic()

        goto_target = target
        if target == "archivist":
            goto_target = "prepare_archivist"
        elif target == "macro_intel":
            goto_target = "macro_quant"
        elif target == "equity_intel":
            goto_target = "equity_quant"

        instruction = task["instruction"]

        # equity_save_to_vault เป็น top-level state field แยกจาก route_meta โดยตั้งใจ — post_equity_quant/
        # post_equity_narrative/equity_synthesizer_node ทับ route_meta ใหม่ทั้งก้อนทุก hop ถ้าเก็บ
        # save_to_vault ไว้ใน route_meta อย่างเดียวจะหายก่อนถึง post_equity_intel_node ที่ปลายทาง
        state_update = {
            "research_error": None,
            "messages": messages_update + [HumanMessage(content=instruction, name="manager")],
            "route_meta": meta,
            "task_queue": rest,
            "replan_count": replan_count_update,
            "turn_id": turn_id,
            "macro_run_id": macro_run_id or turn_id,
            "macro_run_started_at": macro_run_started_at,
        }
        if is_new_turn:
            state_update.update({
                "macro_task_run_id": None,
                "macro_task_started_at": None,
                "macro_task_sequence": 0,
                "sector_rotation_snapshot_id": None,
                "sector_rotation_context": None,
                "sector_context_status": None,
                "quant_raw": None,
                "quant_score": None,
                "narrative_raw": None,
                "narrative_context": None,
            })
        if target == "equity_intel":
            state_update.update({
                "equity_save_to_vault": task.get("save_to_vault", True),
                "equity_quant_raw": None,
                "equity_quant_score": None,
                "equity_narrative_raw": None,
                "equity_narrative_context": None,
                "equity_output": None,
                "equity_news_raw": None,
                "equity_thesis_delta": None,
                "equity_portfolio_context": None,
            })
        if target == "macro_intel":
            from application.macro.run_identity import next_macro_task_run_id
            task_run_id, next_sequence = next_macro_task_run_id(
                macro_run_id or turn_id,
                str(turn_id),
                0 if is_new_turn else int(state.get("macro_task_sequence", 0)),
                retry_run_id=None,
            )
            state_update.update({
                "macro_task_sequence": next_sequence,
                "macro_task_run_id": task_run_id,
                "macro_task_started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "sector_rotation_snapshot_id": None,
                "sector_rotation_context": None,
                "sector_context_status": None,
                "quant_raw": None,
                "quant_score": None,
                "narrative_raw": None,
                "narrative_context": None,
            })

        return Command(goto=goto_target, update=state_update)

    def prepare_archivist_node(state: AgentState) -> Command[Literal["archivist"]]:
        task = build_archivist_task_instruction(
            state,
            extract_reply_fn=extract_worker_reply,
            has_frontmatter_fn=_has_entity_frontmatter,
        )
        return Command(
            goto="archivist",
            update={
                "messages": [HumanMessage(content=task, name="manager")]
            }
        )

    def post_archivist_node(state: AgentState) -> Command[Literal["supervisor"]]:
        from tools.archivist.indexer import flush_index_if_dirty
        archivist_reply = extract_worker_reply(state["messages"])
        flush_index_if_dirty()

        turn_id = state.get("turn_id", "unknown")
        elapsed = _get_elapsed(state.get("route_meta") or {})
        
        meta = state.get("route_meta") or {}
        if meta.get("source") == "equity_intel" and state.get("equity_save_to_vault", True):
            if not archivist_reply.lstrip().startswith("Error:"):
                equity_output_data = state.get("equity_output")
                if equity_output_data:
                    try:
                        output = MicroQuantOutput.model_validate(equity_output_data)
                        write_equity_sidecar(output)
                        log.info(f"[{turn_id}] Successfully wrote equity sidecar for {output.ticker}")
                    except Exception as e:
                        log.warning(f"[EQUITY SIDECAR WARN] Failed to write sidecar: {e}")
                else:
                    log.warning(f"[EQUITY SIDECAR WARN] equity_output missing from state, skipping sidecar write.")

        log_worker_result(turn_id, "archivist", archivist_reply, status="success", elapsed_sec=elapsed)

        return Command(
            goto="supervisor",
            update={
                "messages": [AIMessage(content=archivist_reply)],
                "route_meta": {"source": "archivist", "target": "user"},
                "turn_id": turn_id,
            }
        )

    # --- Macro Pipeline Sequence ---
    def post_quant_node(state: AgentState) -> Command[Literal["macro_economist", "supervisor"]]:
        reply = extract_worker_reply(state["messages"])
        try:
            parsed = json.loads(strip_json_envelope(reply))
            from schemas.macro_schemas import QuantScore
            validated = QuantScore.model_validate(parsed)
            validated_json = validated.model_dump(mode="json")
            instruction = (
                "วิเคราะห์ปัจจัยเชิงคุณภาพ (Narrative) จากข้อมูลใน Vault\n"
                f"ผลลัพธ์จาก Quant Agent (ใช้อ้างอิง): {json.dumps(validated_json, ensure_ascii=False)}"
            )
            turn_id = state.get("turn_id", "unknown")
            elapsed = _get_elapsed(state.get("route_meta") or {})
            log_worker_result(turn_id, "macro_quant", reply, status="success", elapsed_sec=elapsed)
            return Command(
                goto="macro_economist",
                update={
                    "quant_raw": reply,
                    "quant_score": validated_json,
                    "messages": [HumanMessage(content=instruction, name="manager")],
                    "route_meta": {"source": "macro_quant", "target": "macro_economist", "worker_started_at": time.monotonic()},
                }
            )
        except Exception as e:
            # If it's not JSON, it might be an error from the tool
            log_worker_result(state.get("turn_id", "unknown"), "macro_quant", f"Error: {e}\n{reply}", status="failure")
            return Command(
                goto="supervisor",
                update={"messages": [AIMessage(content=f"Error: (Quant) {str(e)} - {reply}")]}
            )

    def post_economist_node(state: AgentState) -> Command[Literal["strategic_allocator", "supervisor"]]:
        reply = extract_worker_reply(state["messages"])
        try:
            parsed = json.loads(strip_json_envelope(reply))
            from schemas.macro_schemas import NarrativeContext
            validated = NarrativeContext.model_validate(parsed)
            validated_json = validated.model_dump(mode="json")

            # Save deterministic baseline for future pivot comparisons
            from tools.macro.baselines import save_macro_baseline
            save_macro_baseline(validated_json, note_writer=note_writer)

            turn_id = state.get("turn_id", "unknown")
            elapsed = _get_elapsed(state.get("route_meta") or {})
            log_worker_result(turn_id, "macro_economist", reply, status="success", elapsed_sec=elapsed)

            return Command(
                goto="strategic_allocator",
                update={
                    "narrative_raw": reply,
                    "narrative_context": validated_json,
                    "route_meta": {"source": "macro_economist", "target": "strategic_allocator", "worker_started_at": time.monotonic()},
                }
            )
        except Exception as e:
            log_worker_result(state.get("turn_id", "unknown"), "macro_economist", f"Validation fallback: {e}\n{reply}", status="warning")
            fallback_dict = build_economist_fallback_dict(e)
            from schemas.macro_schemas import NarrativeContext
            validated_fallback = NarrativeContext.model_validate(fallback_dict)
            return Command(
                goto="strategic_allocator",
                update={"narrative_raw": reply, "narrative_context": validated_fallback.model_dump(mode="json")}
            )

    def strategic_allocator_node(state: AgentState) -> Command[Literal["post_macro_intel", "supervisor"]]:
        try:
            allocator_model = get_model_name("allocator")
            provider = detect_provider(allocator_model)
            model = get_llm(provider=provider, model_name=allocator_model, use_fallback=True, task="allocator")

            (
                allocator_quant_data,
                observable_registry,
                evaluated_source_files,
                evaluated_date,
            ) = prepare_allocator_quant_payload(state)

            quant_json = json.dumps(allocator_quant_data, ensure_ascii=False)
            narrative_json = json.dumps(state.get("narrative_context", {}), ensure_ascii=False)

            direction = invoke_strategic_allocator(
                model,
                quant_json,
                narrative_json,
                observable_registry=observable_registry,
            )

            direction = enrich_macro_direction_post_allocation(
                direction,
                allocator_quant_data,
                observable_registry,
            )

            sector_analysis_data = (state.get("narrative_context", {}) or {}).get("sector_analysis")
            sector_snapshot_id = (
                state.get("sector_rotation_snapshot_id")
                if isinstance(sector_analysis_data, dict)
                else None
            )

            sidecar_result = write_strategy_json_sidecar(
                direction,
                evaluated_date,
                observable_registry=observable_registry,
                report_references=(state.get("narrative_context", {}) or {}).get("report_references", []),
                regional_assessments=allocator_quant_data.get("regions"),
                evaluated_sources=sorted(list(evaluated_source_files)),
                run_id=state.get("macro_task_run_id") or state.get("macro_run_id") or state.get("turn_id"),
                job_id=state.get("macro_run_id"),
                run_started_at=state.get("macro_task_started_at") or state.get("macro_run_started_at"),
                sector_snapshot_id=sector_snapshot_id,
                sector_analysis=sector_analysis_data,
                return_canonical_payload=True,
            )

            direction, canonical_report, sector_analysis = canonicalize_macro_report_direction(
                direction,
                sidecar_result,
                sector_analysis_data,
            )
            report = format_macro_strategy_report(
                direction,
                sector_analysis=sector_analysis,
                strategy_report_id=canonical_report.get("strategy_report_id"),
            )

            return Command(
                goto="post_macro_intel",
                update={"messages": [AIMessage(content=report)]}
            )
        except Exception as e:
            log_worker_result(state.get("turn_id", "unknown"), "strategic_allocator", f"Error: {e}", status="failure")
            return Command(
                goto="supervisor",
                update={"messages": [AIMessage(content=f"Error: (Strategic Allocator) {str(e)}")]}
            )

    def post_macro_intel_node(state: AgentState) -> Command[Literal["supervisor", "prepare_archivist"]]:
        report = normalize_content(state["messages"][-1].content) if state.get("messages") else ""
        turn_id = state.get("turn_id", "unknown")
        elapsed = _get_elapsed(state.get("route_meta") or {})

        if _has_entity_frontmatter(report):
            log_worker_result(turn_id, "strategic_allocator", report, status="success", elapsed_sec=elapsed)
            return Command(
                goto="prepare_archivist",
                update={
                    "route_meta": {"source": "macro_intel", "target": "archivist", "worker_started_at": time.monotonic()}
                }
            )

        status = "failure" if report.strip().startswith("Error:") else "info"
        log_worker_result(turn_id, "strategic_allocator", report, status=status, elapsed_sec=elapsed)
        return Command(
            goto="supervisor",
            update={
                "route_meta": {"source": "macro_intel", "target": "user"}
            }
        )


    builder = StateGraph(AgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("prepare_archivist", prepare_archivist_node)

    # แต่ละ wrapper invoke sub-graph ด้วยแค่ข้อความล่าสุด (task instruction ของตัวเองที่ผู้ส่ง
    # ต้นทาง — supervisor_node/prepare_archivist_node/post_quant_node — ออกแบบให้ self-contained
    # อยู่แล้ว) แทนที่จะส่ง state ทั้งก้อนที่สะสมมาทั้งเทิร์น เดิมส่ง state เต็มทำให้ instruction
    # ของ worker ตัวก่อนหน้า (เช่น "ต้องเรียก write_raw_markdown ทันที" ที่ตั้งใจส่งให้ Archivist)
    # รั่วเข้าไปในบริบทของ worker ตัวถัดไปในเทิร์นเดียวกัน (เจอจริงจาก live test) —
    # extract_worker_reply ไม่ต้องแก้ เพราะหา HumanMessage(name="manager") ตัวล่าสุดแล้วอ่านจาก
    # ตรงนั้นอยู่แล้ว พอ input มีข้อความเดียวตั้งแต่ต้นก็ยังถูกต้อง
    def archivist_wrapper(state: AgentState, config: RunnableConfig):
        task_message = state["messages"][-1]
        task_content = normalize_content(getattr(task_message, "content", ""))
        req_tools, min_calls = resolve_archivist_verification_spec(
            state.get("route_meta"),
            task_content,
            equity_news_raw=state.get("equity_news_raw"),
        )
        active_archivist = _get_archivist_graph(instruction=task_content)
        with runaway_guard_scope():
            result, reply = invoke_react_with_verification(
                active_archivist,
                sanitize_messages_for_llm([task_message]),
                config=config,
                extract_reply_fn=extract_worker_reply,
                required_tools=req_tools,
                min_tool_calls=min_calls,
            )
        return {"messages": [AIMessage(content=reply, name="archivist")]}

    builder.add_node("archivist", archivist_wrapper)

    # Macro Intel Pipeline
    def macro_quant_wrapper(state: AgentState, config: RunnableConfig):
        fetch_and_save_macro_snapshots()
        task_message = state["messages"][-1]
        raw_instruction = normalize_content(task_message.content)
        (
            snapshot,
            sector_context,
            sector_context_status,
            quant_instruction,
            macro_run_id,
            task_run_id,
        ) = resolve_sector_context_for_quant(state, config, raw_instruction)
        active_macro_quant = _get_macro_quant_graph(instruction=raw_instruction)
        from tools.macro.sector_rotation.run_context import sector_run_scope
        with sector_run_scope(str(task_run_id)):
            with runaway_guard_scope():
                result, reply = invoke_react_with_verification(
                    active_macro_quant,
                    sanitize_messages_for_llm([HumanMessage(content=quant_instruction)]),
                    config=config,
                    extract_reply_fn=extract_worker_reply,
                    schema_cls=QuantScore,
                )
        return {
            "messages": [AIMessage(content=reply, name="macro_quant")],
            "macro_run_id": macro_run_id,
            "macro_task_run_id": state.get("macro_task_run_id") or f"{macro_run_id}:{state.get('turn_id', 'task')}:1",
            "sector_rotation_snapshot_id": snapshot.snapshot_id if snapshot else None,
            "sector_rotation_context": sector_context,
            "sector_context_status": sector_context_status,
        }

    def macro_economist_wrapper(state: AgentState, config: RunnableConfig):
        task_message = state["messages"][-1]
        sector_snapshot, sector_context, sector_context_status = resolve_sector_context_for_economist(state)
        with runaway_guard_scope():
            result = macro_economist_graph.invoke({
                "messages": [task_message],
                "quant_score": state.get("quant_score") or {},
                "sector_rotation_context": sector_context,
                "sector_context_status": sector_context_status,
                "sector_rotation_snapshot": sector_snapshot.model_dump(mode="json") if sector_snapshot else None,
            }, config=config)
        reply = extract_worker_reply(result["messages"])
        return {
            "messages": [AIMessage(content=reply, name="macro_economist")],
            "sector_rotation_snapshot_id": sector_snapshot.snapshot_id if sector_snapshot else None,
            "sector_rotation_context": sector_context,
            "sector_context_status": sector_context_status,
        }

    builder.add_node("macro_quant", macro_quant_wrapper)
    builder.add_node("macro_economist", macro_economist_wrapper)
    builder.add_node("strategic_allocator", strategic_allocator_node)

    # --- Equity Intel Pipeline ---
    def equity_quant_wrapper(state: AgentState, config: RunnableConfig):
        task_message = state["messages"][-1]
        raw_instruction = normalize_content(getattr(task_message, "content", ""))
        active_equity_quant = _get_equity_quant_graph(instruction=raw_instruction)
        with runaway_guard_scope():
            result, reply = invoke_react_with_verification(
                active_equity_quant,
                sanitize_messages_for_llm([task_message]),
                config=config,
                extract_reply_fn=lambda messages: extract_worker_reply(
                    messages, preferred_tool_name="compute_equity_quant_signals"
                ),
                schema_cls=QuantSignals,
            )
        return {"messages": [AIMessage(content=reply, name="equity_quant")]}

    def equity_narrative_wrapper(state: AgentState, config: RunnableConfig):
        # อ่าน ticker/market/company_name จาก state ตรงๆ (ไม่ parse จากข้อความอิสระ) — equity_narrative
        # เป็น RunnableLambda ไม่ใช่ ReAct agent จึงรับ input เป็น dict ธรรมดา ไม่ใช่ {"messages": [...]}
        quant_score = state.get("equity_quant_score", {}) or {}
        with runaway_guard_scope():
            result = equity_narrative_graph.invoke(
                {
                    "ticker": quant_score.get("ticker"),
                    "market": quant_score.get("market", "US"),
                    "company_name": quant_score.get("company_name"),
                },
                config=config,
            )
        reply = extract_worker_reply(result["messages"])
        update_dict = {"messages": [AIMessage(content=reply, name="equity_narrative")]}
        news_raw = result.get("equity_news_raw")
        if news_raw:
            update_dict["equity_news_raw"] = news_raw
        return update_dict

    def post_equity_quant_node(state: AgentState) -> Command[Literal["equity_narrative", "supervisor"]]:
        reply = extract_worker_reply(state["messages"])
        try:
            validated = QuantSignals.model_validate(json.loads(strip_json_envelope(reply)))
            thesis_delta_obj = compute_thesis_delta_from_vault(validated.ticker, validated)
            portfolio_ctx_obj = load_portfolio_holding_context(
                validated.ticker, validated.market, validated, stock_cap=stock_cap
            )

            # Provisional sidecar and quant snapshot persistence: only when equity_save_to_vault is True
            if state.get("equity_save_to_vault", True):
                try:
                    save_equity_quant_snapshot(validated, note_writer=note_writer)
                except Exception as hist_err:
                    log.warning("save_equity_quant_snapshot failed (non-fatal): %s", hist_err)

                try:
                    from tools.market.equity_sidecar import write_equity_sidecar
                    partial_output = build_provisional_equity_output(
                        validated,
                        thesis_delta=thesis_delta_obj,
                        portfolio_context=portfolio_ctx_obj,
                    )
                    write_equity_sidecar(partial_output)
                except Exception as sidecar_err:
                    log.warning("Provisional equity sidecar write failed (non-fatal): %s", sidecar_err)

            validated_json = validated.model_dump(mode="json")
            turn_id = state.get("turn_id", "unknown")
            elapsed = _get_elapsed(state.get("route_meta") or {})
            log_worker_result(turn_id, "equity_quant", reply, status="success", elapsed_sec=elapsed)
            return Command(
                goto="equity_narrative",
                update={
                    "equity_quant_raw": reply,
                    "equity_quant_score": validated_json,
                    "equity_thesis_delta": thesis_delta_obj.model_dump(mode="json") if thesis_delta_obj else None,
                    "equity_portfolio_context": portfolio_ctx_obj.model_dump(mode="json") if portfolio_ctx_obj else None,
                    "route_meta": {"source": "equity_quant", "target": "equity_narrative", "worker_started_at": time.monotonic()},
                }
            )
        except Exception as e:
            log_worker_result(state.get("turn_id", "unknown"), "equity_quant", f"Error: {e}\n{reply}", status="failure")
            return Command(
                goto="supervisor",
                update={"messages": [AIMessage(content=f"Error: (Equity Quant) {str(e)} - {reply}")]}
            )

    def post_equity_narrative_node(state: AgentState) -> Command[Literal["equity_synthesizer"]]:
        reply = extract_worker_reply(state["messages"])
        try:
            validated_json = EquitySentimentContext.model_validate(json.loads(strip_json_envelope(reply))).model_dump(mode="json")
            turn_id = state.get("turn_id", "unknown")
            elapsed = _get_elapsed(state.get("route_meta") or {})
            log_worker_result(turn_id, "equity_narrative", reply, status="success", elapsed_sec=elapsed)
        except Exception as e:
            log_worker_result(state.get("turn_id", "unknown"), "equity_narrative", f"Validation fallback: {e}\n{reply}", status="warning")
            fallback_dict = build_equity_narrative_fallback_dict(e)
            validated_json = EquitySentimentContext.model_validate(fallback_dict).model_dump(mode="json")

        if state.get("equity_save_to_vault", True) and state.get("equity_news_raw"):
            raw_news = state.get("equity_news_raw", "").strip()
            if raw_news.startswith("---"):
                try:
                    from tools.market.news import save_company_news_to_vault
                    ticker_hint = (state.get("equity_quant_score") or {}).get("ticker") or ""
                    save_company_news_to_vault(raw_news, ticker_hint)
                except Exception as exc:
                    log.warning("Manager post-narrative save news failed: %s", exc)

        return Command(
            goto="equity_synthesizer",
            update={
                "equity_narrative_raw": reply,
                "equity_narrative_context": validated_json,
                "route_meta": {"source": "equity_narrative", "target": "equity_synthesizer", "worker_started_at": time.monotonic()},
            }
        )

    def equity_synthesizer_node(state: AgentState) -> Command[Literal["post_equity_intel", "supervisor"]]:
        thesis_delta_data = state.get("equity_thesis_delta")
        portfolio_context_data = state.get("equity_portfolio_context")
        thesis_delta_obj = ThesisDeltaSummary.model_validate(thesis_delta_data) if thesis_delta_data else None
        portfolio_ctx_obj = PortfolioHoldingContext.model_validate(portfolio_context_data) if portfolio_context_data else None

        try:
            eq_synth_model = get_model_name("equity_synthesizer")
            provider = detect_provider(eq_synth_model)
            model = get_llm(provider=provider, model_name=eq_synth_model, use_fallback=True, task="equity_synthesizer")

            quant_data = state.get("equity_quant_score", {}) or {}
            narrative_data = state.get("equity_narrative_context", {}) or {}
            synthesizer_quant_payload = {
                **quant_data,
                "thesis_delta": thesis_delta_data,
                "portfolio_context": portfolio_context_data,
            }
            quant_json = json.dumps(sanitize_quant_payload_for_llm(synthesizer_quant_payload), ensure_ascii=False)
            narrative_json = json.dumps(narrative_data, ensure_ascii=False)

            narrative = invoke_equity_synthesizer(model, quant_json, narrative_json)

            output = build_synthesized_equity_output(
                quant_data,
                narrative_data,
                narrative,
                thesis_delta=thesis_delta_obj,
                portfolio_context=portfolio_ctx_obj,
            )
            report = format_equity_analysis_report(output)

            turn_id = state.get("turn_id", "unknown")
            elapsed = _get_elapsed(state.get("route_meta") or {})
            log_worker_result(turn_id, "equity_synthesizer", report, status="success", elapsed_sec=elapsed)
            return Command(
                goto="post_equity_intel",
                update={
                    "messages": [AIMessage(content=report)],
                    "equity_output": output.model_dump(mode="json"),
                }
            )
        except Exception as e:
            log_worker_result(state.get("turn_id", "unknown"), "equity_synthesizer", f"LLM Warning/Fallback: {e}", status="warning")
            quant_data = state.get("equity_quant_score", {}) or {}
            narrative_data = state.get("equity_narrative_context", {}) or {}
            output = build_fallback_equity_output(
                quant_data,
                narrative_data,
                e,
                thesis_delta=thesis_delta_obj,
                portfolio_context=portfolio_ctx_obj,
            )
            if output is not None:
                report = format_equity_analysis_report(output)
                return Command(
                    goto="post_equity_intel",
                    update={
                        "messages": [AIMessage(content=report)],
                        "equity_output": output.model_dump(mode="json"),
                    }
                )
            return Command(
                goto="supervisor",
                update={"messages": [AIMessage(content=f"Error: (Equity Synthesizer) {str(e)}")]}
            )

    def post_equity_intel_node(state: AgentState) -> Command[Literal["supervisor", "prepare_archivist"]]:
        report = normalize_content(state["messages"][-1].content) if state.get("messages") else ""
        turn_id = state.get("turn_id", "unknown")
        elapsed = _get_elapsed(state.get("route_meta") or {})
        save_to_vault = state.get("equity_save_to_vault")
        if save_to_vault is None:
            save_to_vault = True

        if _has_entity_frontmatter(report) and save_to_vault:
            log_worker_result(turn_id, "equity_synthesizer", report, status="success", elapsed_sec=elapsed)
            return Command(
                goto="prepare_archivist",
                update={
                    "route_meta": {"source": "equity_intel", "target": "archivist", "worker_started_at": time.monotonic()}
                }
            )

        status = "failure" if report.strip().startswith("Error:") else "info"
        log_worker_result(turn_id, "equity_synthesizer", report, status=status, elapsed_sec=elapsed)
        return Command(
            goto="supervisor",
            update={
                "messages": [AIMessage(content=report)],
                "route_meta": {"source": "equity_intel", "target": "user"},
                "turn_id": turn_id,
            }
        )

    builder.add_node("equity_quant", equity_quant_wrapper)
    builder.add_node("equity_narrative", equity_narrative_wrapper)
    builder.add_node("equity_synthesizer", equity_synthesizer_node)
    builder.add_node("post_equity_quant", post_equity_quant_node)
    builder.add_node("post_equity_narrative", post_equity_narrative_node)
    builder.add_node("post_equity_intel", post_equity_intel_node)

    builder.add_node("post_archivist", post_archivist_node)

    builder.add_node("post_quant", post_quant_node)
    builder.add_node("post_economist", post_economist_node)
    builder.add_node("post_macro_intel", post_macro_intel_node)

    builder.add_edge(START, "supervisor")

    builder.add_edge("archivist", "post_archivist")

    builder.add_edge("macro_quant", "post_quant")
    builder.add_edge("macro_economist", "post_economist")

    builder.add_edge("equity_quant", "post_equity_quant")
    builder.add_edge("equity_narrative", "post_equity_narrative")

    return builder.compile(checkpointer=checkpointer)
