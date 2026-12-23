"""Trinity MCP Tools & Tool Registry for Hermes Agent (8 Domains — 29 Tools)."""
from __future__ import annotations

import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import BaseTool, tool

from core.tool_harness import (
    ProgressiveToolRegistry,
    ToolGroupSpec,
    wrap_tools_with_harness,
)
from tools.hermes_bridge.sandbox_adapter import SandboxAdapter
from tools.hermes_bridge.todo_store import ACTIVE_ADVISOR_SESSION_ID, ADVISOR_TODO_STORE
from tools.market.ticker_resolver import resolve_equity_ticker

log = logging.getLogger(__name__)

# Sandbox instance (replaceable by composition root via set_sandbox_adapter)
_sandbox = SandboxAdapter()

DELEGATE_BLOCKED_TOOLS: frozenset[str] = frozenset({
    "delegate_subagent_tasks",
    "update_advisor_memory",
    "save_sandbox_skill",
    "patch_sandbox_skill",
    "save_insight_to_vault",
    "trigger_deep_research_job",
    "synthesize_and_save_stock_thesis",
    "batch_synthesize_portfolio_theses",
    "manage_advisor_todos",
})

# Hooks for real domain providers injected at composition root (api/dependencies.py)
_job_dispatcher: Optional[Callable[[str, str], str]] = None
_macro_provider: Optional[Callable[[], str]] = None
_digest_provider: Optional[Callable[[], str]] = None
_calendar_provider: Optional[Callable[[], str]] = None
_equity_report_provider: Optional[Callable[[str], str]] = None
_equity_promises_provider: Optional[Callable[[str], str]] = None
_portfolio_provider: Optional[Callable[[], str]] = None
_look_through_provider: Optional[Callable[[], str]] = None
_fund_performance_provider: Optional[Callable[[str, str], str]] = None
_fund_compare_provider: Optional[Callable[[list[str], str], str]] = None
_advisory_provider: Optional[Callable[[], str]] = None
_opportunity_provider: Optional[Callable[[], str]] = None
_essence_buckets_provider: Optional[Callable[[], str]] = None
_screener_provider: Optional[Callable[[list[str]], str]] = None
_search_vault_provider: Optional[Callable[[str], str]] = None
_save_vault_provider: Optional[Callable[[str, str], str]] = None
_morning_pm_review_provider: Optional[Callable[[], str]] = None
_stock_theses_provider: Optional[Callable[[str], str]] = None


def set_morning_pm_review_provider(provider: Callable[[], str]) -> None:
    global _morning_pm_review_provider
    _morning_pm_review_provider = provider


def set_stock_theses_provider(provider: Callable[[str], str]) -> None:
    global _stock_theses_provider
    _stock_theses_provider = provider


_thesis_synthesizer_provider: Optional[Callable[[str, bool], str]] = None
_batch_thesis_synthesizer_provider: Optional[Callable[[str, bool], str]] = None
_session_search_provider: Optional[Callable[[str, int, Optional[str]], str]] = None
_kanban_routine_provider: Optional[Callable[[str], str]] = None
_subagent_runner_provider: Optional[Callable[[list[dict[str, str]], list[BaseTool]], str]] = None


def set_thesis_synthesizer_provider(provider: Callable[[str, bool], str]) -> None:
    global _thesis_synthesizer_provider
    _thesis_synthesizer_provider = provider


def set_batch_thesis_synthesizer_provider(provider: Callable[[str, bool], str]) -> None:
    global _batch_thesis_synthesizer_provider
    _batch_thesis_synthesizer_provider = provider


def set_session_search_provider(provider: Callable[[str, int, Optional[str]], str]) -> None:
    global _session_search_provider
    _session_search_provider = provider


def set_kanban_routine_provider(provider: Callable[[str], str]) -> None:
    global _kanban_routine_provider
    _kanban_routine_provider = provider


def set_subagent_runner_provider(
    provider: Callable[[list[dict[str, str]], list[BaseTool]], str]
) -> None:
    global _subagent_runner_provider
    _subagent_runner_provider = provider


def build_readonly_rpc_handlers() -> dict[str, Callable[..., Any]]:
    """Build read-only domain handlers exposed over localhost RPC to sandbox scripts."""
    def _wrap_macro() -> str:
        return _macro_provider() if _macro_provider else "Macro provider not connected."

    def _wrap_portfolio() -> str:
        return _portfolio_provider() if _portfolio_provider else "Portfolio provider not connected."

    def _wrap_advisory() -> str:
        return _advisory_provider() if _advisory_provider else "Advisory provider not connected."

    def _wrap_equity(ticker: str = "") -> str:
        clean = resolve_equity_ticker(ticker) if ticker else ""
        if not clean or not _equity_report_provider:
            return f"Equity report unavailable for {ticker}."
        return _equity_report_provider(clean)

    def _wrap_screener(ticker: str = "") -> str:
        clean = resolve_equity_ticker(ticker) if ticker else ""
        if not clean or not _screener_provider:
            return f"Market snapshot unavailable for {ticker}."
        return _screener_provider([clean])

    def _wrap_kanban() -> str:
        return _kanban_routine_provider("all") if _kanban_routine_provider else "Kanban/routine provider not connected."

    return {
        "get_macro_snapshot": _wrap_macro,
        "get_portfolio_snapshot": _wrap_portfolio,
        "get_portfolio_analytics": _wrap_advisory,
        "get_equity_report": _wrap_equity,
        "get_market_data_snapshot": _wrap_screener,
        "get_kanban_and_routines": _wrap_kanban,
    }


def set_sandbox_adapter(adapter: SandboxAdapter) -> None:
    """Attach shared SandboxAdapter singleton and wire its loopback RPC bridge."""
    global _sandbox
    _sandbox = adapter
    _sandbox.set_rpc_handlers_factory(build_readonly_rpc_handlers)


def get_sandbox_adapter() -> SandboxAdapter:
    return _sandbox


_sandbox.set_rpc_handlers_factory(build_readonly_rpc_handlers)


def set_research_job_dispatcher(dispatcher: Callable[[str, str], str]) -> None:
    """Inject application/api job queue dispatcher without violating dependency isolation."""
    global _job_dispatcher
    _job_dispatcher = dispatcher


def set_macro_provider(provider: Callable[[], str]) -> None:
    global _macro_provider
    _macro_provider = provider


def set_digest_provider(provider: Callable[[], str]) -> None:
    global _digest_provider
    _digest_provider = provider


def set_calendar_provider(provider: Callable[[], str]) -> None:
    global _calendar_provider
    _calendar_provider = provider


def set_equity_report_provider(provider: Callable[[str], str]) -> None:
    global _equity_report_provider
    _equity_report_provider = provider


def set_equity_promises_provider(provider: Callable[[str], str]) -> None:
    global _equity_promises_provider
    _equity_promises_provider = provider


def set_portfolio_provider(provider: Callable[[], str]) -> None:
    global _portfolio_provider
    _portfolio_provider = provider


def set_look_through_provider(provider: Callable[[], str]) -> None:
    global _look_through_provider
    _look_through_provider = provider


def set_fund_performance_provider(provider: Callable[[str, str], str]) -> None:
    global _fund_performance_provider
    _fund_performance_provider = provider


def set_fund_compare_provider(provider: Callable[[list[str], str], str]) -> None:
    global _fund_compare_provider
    _fund_compare_provider = provider


def set_advisory_provider(provider: Callable[[], str]) -> None:
    global _advisory_provider
    _advisory_provider = provider


def set_opportunity_provider(provider: Callable[[], str]) -> None:
    global _opportunity_provider
    _opportunity_provider = provider


def set_essence_buckets_provider(provider: Callable[[], str]) -> None:
    global _essence_buckets_provider
    _essence_buckets_provider = provider


def set_screener_provider(provider: Callable[[list[str]], str]) -> None:
    global _screener_provider
    _screener_provider = provider


def set_search_vault_provider(provider: Callable[[str], str]) -> None:
    global _search_vault_provider
    _search_vault_provider = provider


def set_save_vault_provider(provider: Callable[[str, str], str]) -> None:
    global _save_vault_provider
    _save_vault_provider = provider


# ==========================================
# Domain 1: Macro & Market Pulse
# ==========================================
@tool
def get_latest_macro_summary() -> str:
    """ดึงข้อมูลภาวะเศรษฐกิจมหภาคและการจัดสรรสินทรัพย์ล่าสุด (Regime, Tactical Cycle, Stance, Dalio Stage).

    Returns:
        str: JSON หรือข้อความสรุปภาวะเศรษฐกิจมหภาคล่าสุด หรือข้อความ 'Error: ...'.
    """
    try:
        if _macro_provider is not None:
            try:
                return _macro_provider()
            except Exception as exc:
                log.warning("macro_provider error: %s", exc)

        sidecar_path = Path("data/macro_strategy_sidecar.json")
        if sidecar_path.is_file():
            try:
                return sidecar_path.read_text(encoding="utf-8")
            except Exception as exc:
                log.warning("Error reading macro sidecar: %s", exc)
        return "ไม่พบข้อมูล Macro Snapshot ล่าสุดในระบบ"
    except Exception as exc:
        return f"Error: ไม่สามารถดึงข้อมูล Macro Snapshot ได้ ({exc})"


@tool
def get_latest_daily_digest() -> str:
    """ดึงสรุปข่าวการเงินรายวันล่าสุด (Daily Digest), Market Sentiment และข่าวกระทบพอร์ต.

    Returns:
        str: JSON หรือข้อความสรุป Daily Digest ประจำวัน หรือข้อความ 'Error: ...'.
    """
    try:
        if _digest_provider is not None:
            try:
                return _digest_provider()
            except Exception as exc:
                log.warning("digest_provider error: %s", exc)

        digest_file = Path("data/daily_digest_latest.json")
        if digest_file.is_file():
            return digest_file.read_text(encoding="utf-8")
        return "ยังไม่มีสรุป Daily Digest ประจำวัน"
    except Exception as exc:
        log.warning("get_latest_daily_digest failed: %s", exc)
        return f"Error: ไม่สามารถดึงข้อมูล Daily Digest ได้ ({exc})"


@tool
def get_upcoming_economic_events() -> str:
    """ดึงรายการเหตุการณ์เศรษฐกิจสำคัญที่กำลังจะเกิดขึ้น (เช่น การประชุม FOMC, ตัวเลข CPI, Nonfarm Payrolls).

    Returns:
        str: รายการปฏิทินเศรษฐกิจสำคัญที่กำลังจะมาถึง หรือข้อความ 'Error: ...' หากบริการไม่พร้อมใช้งาน.
    """
    try:
        if _calendar_provider is not None:
            return _calendar_provider()
        return "Error: economic calendar service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("calendar_provider error: %s", exc)
        return f"Error: economic calendar service unavailable ({exc})"


# ==========================================
# Domain 2: Equity & Thesis
# ==========================================
@tool
def get_equity_report_summary(ticker: str) -> str:
    """ดึงบทวิเคราะห์หุ้น 5-Tier (Valuation Spectrum, Moat, Quality, Financials, Smart Money Flow, Thesis Delta) ที่มีอยู่ในระบบสำหรับหุ้นที่ระบุ

    **ใช้เครื่องมือนี้เป็นหลัก** เมื่อผู้ใช้ถามถึงบทวิเคราะห์, ขอให้อธิบายบทวิเคราะห์, ขอรายงาน, ดู Fair Value หรือภาพรวมหุ้นที่มีการวิเคราะห์ไว้แล้ว (รองรับทั้ง Ticker เช่น INTC และชื่อบริษัท เช่น INTEL)
    ห้ามใช้ trigger_deep_research_job หากผู้ใช้เพียงต้องการอ่านหรือให้อธิบายข้อมูลจากรายงานเดิม

    Args:
        ticker (str): รหัสหุ้นหรือชื่อบริษัท (เช่น 'NVDA', 'INTC', 'CPALL.BK').

    Returns:
        str: JSON หรือข้อความสรุปรายงานหุ้น 5-Tier ที่มีอยู่ในระบบ.
    """
    try:
        clean_ticker = resolve_equity_ticker(ticker)
        if _equity_report_provider is not None:
            try:
                return _equity_report_provider(clean_ticker)
            except Exception as exc:
                log.warning("equity_report_provider error for %s: %s", clean_ticker, exc)

        sidecar_path = Path(f"data/equity_{clean_ticker}_sidecar.json")
        if sidecar_path.is_file():
            try:
                return sidecar_path.read_text(encoding="utf-8")
            except Exception as exc:
                log.warning("Error reading equity sidecar for %s: %s", clean_ticker, exc)

        return f"ไม่พบบทวิเคราะห์ของหุ้น {clean_ticker} ในฐานข้อมูล"
    except Exception as exc:
        return f"Error: ไม่สามารถดึงบทวิเคราะห์ของหุ้น '{ticker}' ได้ ({exc})"


@tool
def get_equity_promises_and_reviews(ticker: str) -> str:
    """ดึงข้อมูลการตรวจสุขภาพ Thesis, Thesis Delta, เงื่อนไข Falsification Breaches และการติดตามสัญญาของผู้บริหาร (Promise Tracker) ของหุ้นที่มีอยู่ในระบบ

    **ใช้เครื่องมือนี้เป็นหลัก** เมื่อผู้ใช้ถามว่า "ตรวจ Thesis", "ตรวจสุขภาพหุ้น", "Thesis เปลี่ยนไปรึยัง", "คำสัญญาผู้บริหาร" หรือต้องการดูสถานะปัจจุบันของหุ้นที่มีรายงานอยู่แล้ว
    ห้ามใช้ trigger_deep_research_job เมื่อผู้ใช้ต้องการตรวจ Thesis หรือดูสถานะปัจจุบัน

    Args:
        ticker (str): รหัสหุ้นหรือชื่อบริษัทที่ต้องการตรวจสอบ (เช่น 'NVDA', 'AAPL').

    Returns:
        str: รายงานสถานะ Thesis และความซื่อสัตย์ของผู้บริหาร หรือข้อความ 'Error: ...'.
    """
    try:
        clean_ticker = resolve_equity_ticker(ticker)
        if _equity_promises_provider is not None:
            return _equity_promises_provider(clean_ticker)
        return f"Error: equity promises service unavailable for {clean_ticker} (provider not connected)"
    except Exception as exc:
        log.warning("equity_promises_provider error for %s: %s", ticker, exc)
        return f"Error: ไม่สามารถดึงข้อมูล Promise/Thesis ของ '{ticker}' ได้ ({exc})"


# ==========================================
# Domain 3: All-Asset Portfolio & Advisory
# ==========================================
@tool
def get_portfolio_overview() -> str:
    """ดึงภาพรวมพอร์ตโฟลิโอแบบ All-Asset (มูลค่า NAV รวม, กำไร/ขาดทุน P&L, สัดส่วน Cash, สัดส่วนสินทรัพย์).

    Returns:
        str: JSON ภาพรวมพอร์ตการลงทุนปัจจุบัน หรือข้อความ 'Error: ...'.
    """
    try:
        if _portfolio_provider is not None:
            try:
                return _portfolio_provider()
            except Exception as exc:
                log.warning("portfolio_provider error: %s", exc)

        # Fallback to local snapshot file if available
        snap_path = Path("data/portfolio_snapshot_latest.json")
        if snap_path.is_file():
            return snap_path.read_text(encoding="utf-8")
        return "ยังไม่มีข้อมูล Snapshot พอร์ตการลงทุนในระบบ"
    except Exception as exc:
        log.warning("Error reading portfolio snapshot: %s", exc)
        return f"Error: portfolio overview service unavailable ({exc})"


@tool
def get_portfolio_look_through() -> str:
    """วิเคราะห์การถือครองหุ้นและสินทรัพย์เบื้องลึกผ่านกองทุนรวมและ ETF (Look-Through Holdings).

    Returns:
        str: JSON ข้อมูลการถือครองเบื้องลึกของกองทุนรวมและ ETF หรือข้อความ 'Error: ...'.
    """
    try:
        if _look_through_provider is not None:
            return _look_through_provider()
        return "Error: portfolio look-through service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("look_through_provider error: %s", exc)
        return f"Error: portfolio look-through service unavailable ({exc})"


@tool
def get_fund_performance(symbol: str, timeframe: str = "3Y") -> str:
    """ดึงผลตอบแทนย้อนหลัง ความเสี่ยง (Volatility, Max Drawdown, Sharpe Proxy) และข้อมูลที่มา/คำเตือนปันผลของกองทุนรวมไทยหรือ PVD.

    Args:
        symbol: รหัสกองทุนรวมไทยหรือรหัส PVD เช่น 'B-GLOBAL', 'K-USXNDQ-A(A)', 'PVD_US_EQ'.
        timeframe: ช่วงเวลาสำหรับคำนวณความเสี่ยง ('3M', '6M', 'YTD', '1Y', '3Y', '5Y', 'MAX'). ค่าเริ่มต้น '3Y'.

    Returns:
        str: JSON ข้อมูลผลตอบแทน ความเสี่ยง วันที่ข้อมูล สถานะ cache และคำเตือน หรือข้อความ 'Error: ...'.
    """
    clean_sym = (symbol or "").strip()
    if not clean_sym:
        return "Error: symbol is required"
    try:
        if _fund_performance_provider is not None:
            return _fund_performance_provider(clean_sym, timeframe or "3Y")
        return "Error: fund performance service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("fund_performance_provider error for %s: %s", clean_sym, exc)
        return f"Error: fund performance service unavailable ({exc})"


@tool
def compare_mutual_funds(symbols: list[str], timeframe: str = "3Y") -> str:
    """เปรียบเทียบกองทุนรวมไทยหรือ PVD จำนวน 2–4 กองทุน ทั้งผลตอบแทน ความเสี่ยง สหสัมพันธ์รายสัปดาห์ และไส้ในที่ถือซ้ำซ้อน.

    Args:
        symbols: รายชื่อรหัสกองทุน 2–4 กองทุน เช่น ['B-GLOBAL', 'K-CHANGE-A(A)'].
        timeframe: ช่วงเวลาเปรียบเทียบ ('3M', '6M', 'YTD', '1Y', '3Y', '5Y', 'MAX'). ค่าเริ่มต้น '3Y'.

    Returns:
        str: JSON ผลการเปรียบเทียบ คำเตือนสกุลเงิน/ปันผล สหสัมพันธ์รายสัปดาห์ และ overlapping holdings หรือข้อความ 'Error: ...'.
    """
    if not isinstance(symbols, list) or len(symbols) < 2 or len(symbols) > 4:
        return "Error: compare_mutual_funds requires 2 to 4 fund symbols"
    try:
        if _fund_compare_provider is not None:
            return _fund_compare_provider(symbols, timeframe or "3Y")
        return "Error: fund compare service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("fund_compare_provider error for %s: %s", symbols, exc)
        return f"Error: fund compare service unavailable ({exc})"


@tool
def get_portfolio_advisory_and_alerts() -> str:
    """ดึงคำแนะนำการปรับสมดุลพอร์ต (Rebalance), การเตือนพอร์ตเบี่ยงเบน (Drift Alerts) และ Action Stance ล่าสุด.

    Returns:
        str: JSON คำแนะนำพอร์ตและสถานะการเตือน หรือข้อความ 'Error: ...'.
    """
    try:
        if _advisory_provider is not None:
            return _advisory_provider()
        return "Error: portfolio advisory service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("advisory_provider error: %s", exc)
        return f"Error: portfolio advisory service unavailable ({exc})"


@tool
def get_portfolio_opportunities() -> str:
    """หุ้น 5 ตัวแรกที่ควรศึกษาต่อ จากหุ้นที่กองทุนในพอร์ตถืออยู่และหุ้นที่เคยวิเคราะห์ไว้ เทียบกับหลักลงทุนและเพดานการถือของผู้ใช้.

    ไม่ได้ค้นหุ้นทั้งตลาด และไม่รวมกองทุน.

    Returns:
        str: JSON ที่มี stocks, total_found และ warnings (ข้อมูลส่วนที่ยังไม่ครบ) หรือข้อความ 'Error: ...'.
    """
    try:
        if _opportunity_provider is not None:
            return _opportunity_provider()
        return "Error: portfolio opportunity service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("opportunity_provider error: %s", exc)
        return f"Error: portfolio opportunity service unavailable ({exc})"


# ==========================================
# Domain 4: Investor Essence & Principles
# ==========================================
@tool
def get_investor_essence_and_buckets() -> str:
    """ดึงกฎการลงทุน 5 เสาหลัก และแผนการจัดสรรเงิน 3 ถัง (สภาพคล่อง / พอร์ตหลัก / เติบโต) ของผู้ใช้.

    Returns:
        str: JSON ข้อมูลแก่นแท้การลงทุนและสัดส่วนการจัดสรรแต่ละถัง หรือข้อความ 'Error: ...'.
    """
    try:
        if _essence_buckets_provider is not None:
            return _essence_buckets_provider()
        return "Error: investor essence & buckets service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("essence_buckets_provider error: %s", exc)
        return f"Error: investor essence & buckets service unavailable ({exc})"


# ==========================================
# Domain 5: Terminal V2
# ==========================================
@tool
def query_terminal_v2_screener(tickers_comma_separated: str) -> str:
    """คัดกรองและเปรียบเทียบปัจจัยพื้นฐาน (Valuation, Quality, Momentum) ของหุ้นหลายตัวพร้อมกันผ่าน Terminal V2.

    Args:
        tickers_comma_separated (str): รายชื่อรหัสหุ้นคั่นด้วยเครื่องหมายจุลภาค เช่น 'NVDA,MSFT,AAPL'.

    Returns:
        str: ผลการเปรียบเทียบข้อมูลพื้นฐานของหุ้นที่ระบุ หรือข้อความ 'Error: ...'.
    """
    try:
        tickers = [t.strip().upper() for t in tickers_comma_separated.split(",") if t.strip()]
        if _screener_provider is not None:
            return _screener_provider(tickers)
        return "Error: Terminal V2 screener service unavailable (provider not connected)"
    except Exception as exc:
        log.warning("screener_provider error: %s", exc)
        return f"Error: ไม่สามารถคัดกรองหุ้นได้ ({exc})"


# ==========================================
# Domain 6: Knowledge Vault (Obsidian)
# ==========================================
@tool
def search_knowledge_vault(query: str) -> str:
    """ค้นหาบันทึกความรู้ ข่าว บทวิเคราะห์ สรุปหนังสือ บทเรียนการลงทุน และข้อคิดจาก YouTube ใน Obsidian Vault.

    Args:
        query (str): คำค้นหาภาษาไทยหรืออังกฤษ. ถ้าผู้ใช้ถามเรื่องล่าสุด ต้องใส่คำว่า "ล่าสุด" ใน query ด้วย
            เช่น "เงินเฟ้อ ล่าสุด" ระบบจึงจะจัดโน้ตใหม่ขึ้นก่อน.

    Returns:
        str: เนื้อหาบันทึกที่ตรงกับคำค้นหาใน Knowledge Vault.
    """
    try:
        if _search_vault_provider is not None:
            try:
                return _search_vault_provider(query)
            except Exception as exc:
                log.warning("search_vault_provider error: %s", exc)
        from tools.archivist.search import search_all_memories
        return str(search_all_memories.invoke({"keyword": query}))
    except Exception as exc:
        log.warning("search_knowledge_vault error: %s", exc)
        return f"Error: ไม่สามารถค้นหา '{query}' ใน Knowledge Vault ได้ ({exc})"


@tool
def save_insight_to_vault(title: str, content: str) -> str:
    """บันทึกข้อสรุปการสนทนา ไอเดียลงทุน หรือบทวิเคราะห์ลงใน Obsidian Vault โดยอัตโนมัติ.

    Args:
        title (str): ชื่อหัวข้อบันทึก.
        content (str): เนื้อหา Markdown ที่ต้องการบันทึก.

    Returns:
        str: สถานะการบันทึกลง Obsidian Vault.
    """
    try:
        if _save_vault_provider is not None:
            try:
                return _save_vault_provider(title, content)
            except Exception as exc:
                log.warning("save_vault_provider error: %s", exc)
        from tools.archivist.writer import save_memory
        res = save_memory.invoke({
            "title": title,
            "content": content,
            "folder_path": "30_Knowledge_Base/Advisor_Notes",
            "tags": ["advisor", "insight"],
            "entity_type": "concept",
        })
        return f"บันทึกลงใน Vault เรียบร้อยแล้ว: {res}"
    except Exception as exc:
        return f"Error: ไม่สามารถบันทึกลง Vault ได้ ({exc})"


# ==========================================
# Domain 7: Action & Research Dispatch
# ==========================================
@tool
def trigger_deep_research_job(research_type: str = "macro_intel", ticker: str = "") -> str:
    """สร้างการ์ดคำขอรันงานวิจัยใหม่ในสถานะรอผู้ใช้กดยอมรับ (Request Approve) ก่อนเริ่มประมวลผลจริง

    ⚠️ ข้อสำคัญ:
    - ใช้เครื่องมือนี้ **เฉพาะเมื่อผู้ใช้สั่งให้ทำการวิจัยใหม่หรือสร้างการ์ดวิเคราะห์ใหม่เท่านั้น** (เช่น "สั่งรันงานวิจัย", "วิเคราะห์ใหม่ตั้งแต่ต้น", "อัปเดตบทวิเคราะห์ใหม่")
    - **ห้ามใช้เครื่องมือนี้** หากผู้ใช้ต้องการเพียง "อธิบายบทวิเคราะห์", "ตรวจ Thesis", "ตรวจสุขภาพหุ้น", "ขอดูบทวิเคราะห์", "สรุปหุ้น", หรือถามคำถามจากรายงานที่มีอยู่แล้ว — ให้ใช้ get_equity_promises_and_reviews หรือ get_equity_report_summary หรือ get_latest_macro_summary ก่อนเสมอ!
    - การ์ดที่สร้างจากเครื่องมือนี้จะยังไม่เริ่มรันทันที จนกว่าผู้ใช้จะกดยอมรับ (Approve) ก่อน

    Args:
        research_type: ประเภทงานวิจัย/โฟลว์ ได้แก่:
            - 'macro_intel' (อัปเดตรายงานภาวะเศรษฐกิจมหภาคและการจัดสรรสินทรัพย์)
            - 'equity_intel' (วิเคราะห์หุ้นรายตัวเชิงลึก 4 ขั้นตอน เช่น NVDA, AAPL, INTC)
            - 'news_youtube' (ดึงและวิเคราะห์ข่าวสารและคลิปวิดีโอ YouTube ล่าสุด)
            - 'news_funnel' (คัดกรองข่าวและเหตุการณ์สำคัญเข้าสู่ News Funnel)
            - 'youtube_pitch' (วิเคราะห์และสร้างหัวข้อพิทช์เนื้อหา YouTube)
            - 'notebooklm' (สร้างสรุปเสียง Podcast ผ่าน NotebookLM Audio)
        ticker: สัญลักษณ์หุ้น (เช่น 'NVDA', 'AAPL', 'INTC') หากไม่ใช่การวิเคราะห์หุ้นรายตัว ให้ระบุเป็น ''

    Returns:
        str: ข้อความยืนยันการสร้างการ์ดคำขอวิจัยพร้อม Job ID หรือข้อความ 'Error: ...'.
    """
    try:
        clean_ticker = resolve_equity_ticker(ticker) if ticker else ""
        r_type = research_type.strip().lower() if research_type else ("equity_intel" if clean_ticker else "macro_intel")
        if _job_dispatcher is not None:
            job_id = _job_dispatcher(clean_ticker, r_type)
            target_desc = f"หุ้น {clean_ticker}" if clean_ticker else (
                "ดึงข่าว/YouTube" if r_type == "news_youtube" else (
                    "News Funnel" if r_type == "news_funnel" else (
                        "YouTube Pitch" if r_type == "youtube_pitch" else (
                            "Podcast NotebookLM" if r_type == "notebooklm" else "ภาพรวมเศรษฐกิจมหภาค (Macro Strategy)"
                        )
                    )
                )
            )
            return (
                f"สร้างการ์ดคำขอวิจัย {r_type} สำหรับ {target_desc} ลงในช่อง Request Approve แล้ว "
                f"กำลังรอผู้ใช้กดยอมรับก่อนเริ่มรันจริง (Job ID: {job_id})"
            )
        return "Error: research job dispatcher service unavailable (provider not connected)"
    except Exception as exc:
        return f"Error: เกิดข้อผิดพลาดในการสร้างคำขอวิจัย ({exc})"


# ==========================================
# Domain 8: Hermes Sandbox, Skills, Memory & Orchestration
# ==========================================
@tool
def run_sandbox_calculation(
    filename: str,
    python_code: str,
    session_id: Optional[str] = None,
    reset_kernel: bool = False,
) -> str:
    """เขียนและรันสคริปต์คำนวณตัวเลขทางการเงินด้วย Python ใน manager_sandbox/scratch/ ผ่าน Session-Persistent Kernel และ AST Whitelist

    ตัวแปรและฟังก์ชันที่นิยามไว้จะถูกจำต่อเนื่องข้ามการรันในเซสชันเดียวกัน และสามารถ `import trinity_tools` เพื่อดึงข้อมูลพอร์ต/หุ้นแบบ Read-Only
    กฎเหล็ก: ห้ามคิดเลขในใจเด็ดขาด ใช้ `from decimal import Decimal` เสมอ

    Args:
        filename (str): ชื่อไฟล์สคริปต์ .py ใน sandbox scratch เช่น 'dcf_calc.py'.
        python_code (str): โค้ด Python ที่ใช้ Decimal สำหรับคำนวณ.
        session_id (Optional[str]): รหัสเซสชัน (ไม่ระบุจะใช้เซสชันปัจจุบัน).
        reset_kernel (bool): ตั้งเป็น True เพื่อรีเซ็ตตัวแปรใน kernel ของเซสชัน.

    Returns:
        str: ผลลัพธ์จากการคำนวณหรือข้อความแสดงข้อผิดพลาด.
    """
    try:
        sid = session_id or ACTIVE_ADVISOR_SESSION_ID.get() or "default"
        result = _sandbox.execute_scratch_script(
            filename, python_code, session_id=sid, reset_kernel=reset_kernel
        )
        meta = f"[session={sid}, cell={result.execution_count}, {result.duration_seconds:.3f}s]"
        spill_note = f"\n[หมายเหตุ: output ถูกตัดทอนและบันทึกไฟล์ฉบับเต็มไว้ที่ {result.stdout_spill_path}]" if result.stdout_truncated else ""
        if result.is_success:
            return f"ผลการคำนวณ {meta}:\n{result.output}{spill_note}"
        return f"การคำนวณไม่สำเร็จ {meta} (Exit Code {result.exit_code}):\n{result.output}{spill_note}"
    except Exception as exc:
        return f"Error: การคำนวณใน Sandbox ขัดข้อง ({exc})"


@tool
def save_sandbox_skill(skill_name: str, skill_markdown: str) -> str:
    """สกัดและบันทึกสูตรหรือขั้นตอนการวิเคราะห์ที่ผู้ใช้แชร์ให้เป็น SKILL.md อัตโนมัติใน manager_sandbox/skills/_quarantine/ เพื่อให้ระบบฉลาดขึ้นเรื่อยๆ

    **ใช้เครื่องมือนี้เชิงรุก (Proactive)** ทันทีเมื่อผู้ใช้ระบุสูตรคัดกรองหุ้น เงื่อนไขความเสี่ยง กฎพอร์ต หรือกลยุทธ์ส่วนตัว เพื่อสกัดเก็บเป็นทักษะใหม่ของระบบ

    Args:
        skill_name: ชื่อสกิลภาษาอังกฤษตัวพิมพ์เล็กคั่นด้วยขีดล่าง เช่น 'fcf_yield_screen', 'rule_of_40_check'
        skill_markdown: เนื้อหา Markdown ของ SKILL.md ที่มี YAML Frontmatter (name, description) และโครงสร้าง วัตถุประสงค์ / ขั้นตอนการทำงาน

    Returns:
        str: สถานะการบันทึกสกิลเข้าสู่ _quarantine.
    """
    try:
        success = _sandbox.save_skill(skill_name, skill_markdown)
        if success:
            return f"บันทึกสกิล '{skill_name}' เข้าสู่พื้นที่ตรวจสอบความปลอดภัย (_quarantine) เรียบร้อยแล้ว"
        return "ไม่สามารถบันทึกสกิลได้"
    except Exception as exc:
        return f"Error: ไม่สามารถบันทึกสกิล '{skill_name}' ได้ ({exc})"


@tool
def read_sandbox_skill(skill_name: str, support_file: Optional[str] = None) -> str:
    """โหลดคำสั่งฉบับเต็ม (SKILL.md) และรายการไฟล์สคริปต์/เอกสารประกอบของสกิล หรืออ่านไฟล์เฉพาะใน scripts/, references/, templates/

    ควรเรียกเครื่องมือนี้ก่อนรันหรือทำตามขั้นตอนของสกิลที่แสดงอยู่ในดัชนี Prompt เพื่อประหยัด Context และดึงรายละเอียดที่ครบถ้วน

    Args:
        skill_name: ชื่อสกิล เช่น 'custom_dcf_sensitivity', 'portfolio_rebalance_check'
        support_file: (ไม่บังคับ) พาธไฟล์เสริมภายในสกิล เช่น 'scripts/dcf_matrix.py'

    Returns:
        str: เนื้อหา SKILL.md หรือไฟล์เสริมที่ร้องขอ.
    """
    try:
        return _sandbox.read_skill(skill_name, support_file=support_file)
    except Exception as exc:
        return f"ไม่สามารถอ่านสกิล '{skill_name}': {exc}"


@tool
def patch_sandbox_skill(
    skill_name: str,
    old_text: str = "",
    new_text: str = "",
    updated_markdown: str = "",
    script_filename: Optional[str] = None,
    script_code: Optional[str] = None,
) -> str:
    """ปรับปรุงและพัฒนาสกิลเดิม (Patch SKILL.md หรือเพิ่มสคริปต์ Decimal ใน scripts/) เมื่อพบแนวทางที่ดีขึ้นหรือแก้ไขข้อบกพร่อง

    ใช้ old_text/new_text เพื่อแก้บางส่วน หรือ updated_markdown เพื่อแทนที่ทั้งไฟล์ และสามารถแนบ script_filename/script_code (ตรวจ AST Guard อัตโนมัติ)

    Args:
        skill_name (str): ชื่อสกิลที่ต้องการปรับปรุง.
        old_text (str): ข้อความเดิมที่ต้องการแทนที่ (สำหรับ partial patch).
        new_text (str): ข้อความใหม่ที่จะแทนที่ old_text.
        updated_markdown (str): เนื้อหา SKILL.md ฉบับเต็มใหม่ทั้งหมด.
        script_filename (Optional[str]): ชื่อไฟล์สคริปต์เสริมใน scripts/.
        script_code (Optional[str]): โค้ด Python ของสคริปต์เสริม.

    Returns:
        str: สถานะการปรับปรุงสกิล.
    """
    try:
        ok = _sandbox.patch_skill(
            skill_name=skill_name,
            old_text=old_text,
            new_text=new_text,
            updated_markdown=updated_markdown,
            script_filename=script_filename,
            script_code=script_code,
        )
        if ok:
            return f"ปรับปรุงสกิล '{skill_name}' เรียบร้อยแล้ว"
        return f"ไม่สามารถปรับปรุงสกิล '{skill_name}' ได้ (ตรวจสอบชื่อสกิล ข้อความที่ต้องการแก้ หรือความปลอดภัยของสคริปต์)"
    except Exception as exc:
        return f"Error: ไม่สามารถปรับปรุงสกิล '{skill_name}' ได้ ({exc})"


@tool
def read_advisor_memory(target: str = "memory") -> str:
    """อ่านเนื้อหาปัจจุบันของไฟล์ความจำระยะยาว ('user' -> USER.md, 'memory' -> MEMORY.md, 'dreams' -> DREAMS.md) ก่อนทำการแก้ไขหรือสรุปข้อมูล.

    Args:
        target (str): ชื่อไฟล์ความจำ ('user', 'memory', หรือ 'dreams').

    Returns:
        str: เนื้อหา Markdown ปัจจุบันของไฟล์ความจำที่ระบุ.
    """
    try:
        content = _sandbox.read_memory(target)
        return content if content.strip() else f"ไฟล์ความจำ {target} ยังว่างอยู่"
    except Exception as exc:
        return f"ไม่สามารถอ่านความจำได้: {exc}"


@tool
def update_advisor_memory(
    target: str,
    markdown_content: str,
    action: str = "replace",
    old_text: str = "",
) -> str:
    """บันทึกและอัปเดตความจำระยะยาวใน manager_sandbox/memory/ อัตโนมัติ (USER.md, MEMORY.md, DREAMS.md)

    รองรับ 4 โหมด: action='add' (เพิ่มต่อท้าย), 'patch' (แทนที่บางส่วนตาม old_text), 'replace' (เขียนทับทั้งไฟล์), 'remove' (ลบ old_text)
    มีระบบสำรองข้อมูล (.backups) และจำกัดความยาวอัตโนมัติ (USER 1,375 / MEMORY 2,200 / DREAMS 4,000 ตัวอักษร)

    Args:
        target (str): ชื่อไฟล์ความจำ ('user', 'memory', หรือ 'dreams').
        markdown_content (str): เนื้อหาใหม่ที่ต้องการเพิ่ม/แทนที่.
        action (str): โหมดการอัปเดต ('add', 'patch', 'replace', 'remove').
        old_text (str): ข้อความเดิมสำหรับโหมด 'patch' หรือ 'remove'.

    Returns:
        str: สถานะการอัปเดตไฟล์ความจำ.
    """
    try:
        _sandbox.update_memory(target, markdown_content, action=action, old_text=old_text)
        return f"อัปเดตความจำ {target} ({action}) เรียบร้อยแล้ว"
    except Exception as exc:
        return f"ไม่สามารถอัปเดตความจำได้: {exc}"


@tool
def search_past_advisor_sessions(query: str, limit: int = 6) -> str:
    """ค้นหาบทสนทนาและการตัดสินใจย้อนหลังจากทุกเซสชันในอดีต (Cross-session History Recall).

    Args:
        query: คำค้นหาหรือชื่อหุ้น เช่น 'NVDA', 'rebalance', 'margin of safety'.
        limit: จำนวนผลลัพธ์สูงสุด (ค่าเริ่มต้น 6).

    Returns:
        str: รายการบทสนทนาที่ตรงกับคำค้นหา หรือข้อความ 'Error: ...'.
    """
    try:
        if _session_search_provider is None:
            return "ระบบค้นหาประวัติการสนทนายังไม่ได้เชื่อมต่อ"
        current_sid = ACTIVE_ADVISOR_SESSION_ID.get() or None
        return _session_search_provider(query, max(1, min(int(limit), 15)), current_sid)
    except Exception as exc:
        return f"Error: เกิดข้อผิดพลาดในการค้นหาประวัติ ({exc})"


@tool
def manage_advisor_todos(
    action: str = "read",
    todos_json: str = "[]",
    session_id: Optional[str] = None,
) -> str:
    """จัดการรายการงานที่ต้องทำของเซสชัน (Checklist/Todos) เพื่อรักษาแผนงานแม้ระบบบีบอัดบริบท.

    Args:
        action: 'read' เพื่อดูรายการปัจจุบัน หรือ 'write' เพื่ออัปเดตรายการใหม่ทั้งหมด.
        todos_json: JSON Array ของ {"id": "t1", "content": "...", "status": "pending|in_progress|completed|cancelled"}.
        session_id: (ไม่บังคับ) รหัสเซสชัน.

    Returns:
        str: JSON รายการ Todo ของเซสชัน หรือข้อความ 'Error: ...'.
    """
    try:
        sid = session_id or ACTIVE_ADVISOR_SESSION_ID.get() or "default"
        act = (action or "read").strip().lower()
        if act == "write":
            try:
                items = json.loads(todos_json or "[]")
                if not isinstance(items, list):
                    return "todos_json ต้องเป็น JSON list"
            except json.JSONDecodeError as exc:
                return f"รูปแบบ JSON ไม่ถูกต้อง: {exc}"
            saved = ADVISOR_TODO_STORE.write(sid, items)
            return json.dumps(
                [{"id": it.id, "content": it.content, "status": it.status} for it in saved],
                ensure_ascii=False,
            )
        current = ADVISOR_TODO_STORE.read(sid)
        if not current:
            return "ยังไม่มีรายการ Todo ในเซสชันนี้"
        return json.dumps(
            [{"id": it.id, "content": it.content, "status": it.status} for it in current],
            ensure_ascii=False,
        )
    except Exception as exc:
        return f"Error: ไม่สามารถจัดการรายการ Todo ได้ ({exc})"


@tool
def get_kanban_and_routine_status(filter_mode: str = "all") -> str:
    """ตรวจสอบสถานะการ์ดงานวิจัยบน Kanban Board, Thesis Routines และ Catalyst Alerts ที่รอติดตาม.

    Args:
        filter_mode: 'all', 'kanban', 'routines', หรือ 'catalysts'.

    Returns:
        str: สรุปสถานะ Kanban Board และ Routine Monitors หรือข้อความ 'Error: ...'.
    """
    try:
        if _kanban_routine_provider is None:
            return "ระบบ Kanban/Routine ยังไม่ได้เชื่อมต่อ"
        return _kanban_routine_provider(filter_mode)
    except Exception as exc:
        return f"Error: เกิดข้อผิดพลาดในการดึงสถานะ Kanban/Routine ({exc})"


@tool
def search_trinity_tools(query: str) -> str:
    """ค้นหาเครื่องมือ (Tool Discovery) ในกลุ่มทั้ง 8 โดเมนของ Trinity AI Advisor ตามคำสำคัญ.

    Args:
        query: คำค้นหา เช่น 'macro', 'thesis', 'kanban', 'dcf', 'memory', 'skill'.

    Returns:
        str: JSON รายชื่อเครื่องมือที่ตรงกับคำค้นหา หรือข้อความ 'Error: ...'.
    """
    try:
        q = (query or "").strip().lower()
        if not q:
            return "กรุณาระบุคำค้นหาสำหรับค้นหาเครื่องมือ"
        matches: list[dict[str, str]] = []
        seen: set[str] = set()
        for group in TRINITY_TOOL_REGISTRY.groups:
            group_hit = q in group.name.lower() or q in group.description.lower() or any(q in kw.lower() for kw in group.keywords)
            for t in group.tools:
                if group_hit or q in t.name.lower() or q in (t.description or "").lower():
                    if t.name not in seen:
                        seen.add(t.name)
                        first_line = (t.description or "").strip().splitlines()[0][:140]
                        matches.append({"tool": t.name, "group": group.name, "summary": first_line})
        for t in TRINITY_TOOL_REGISTRY.all_tools():
            if t.name not in seen and (q in t.name.lower() or q in (t.description or "").lower()):
                seen.add(t.name)
                first_line = (t.description or "").strip().splitlines()[0][:140]
                matches.append({"tool": t.name, "group": "core", "summary": first_line})
        if not matches:
            return f"ไม่พบเครื่องมือที่ตรงกับคำค้นหา '{query}'"
        return json.dumps(matches[:15], ensure_ascii=False, indent=2)
    except Exception as exc:
        return f"Error: ไม่สามารถค้นหาเครื่องมือได้ ({exc})"


@tool
def delegate_subagent_tasks(tasks_json: str) -> str:
    """แตกงานวิเคราะห์ย่อยที่เป็นอิสระต่อกัน (เช่น วิเคราะห์เทียบ 2-3 บริษัทพร้อมกัน) ให้ Subagent แบบ Read-Only ทำงานขนานกันสูงสุด 3 งาน.

    Subagent จะถูกจำกัดสิทธิ์เฉพาะเครื่องมืออ่านข้อมูล (ห้ามเขียน Memory, ห้ามสร้าง Skill, ห้ามรัน Deep Research).

    Args:
        tasks_json: JSON Array สูงสุด 3 รายการ เช่น [{"goal": "สรุปงบ NVDA", "context": "เน้น Gross Margin"}, ...].

    Returns:
        str: ผลลัพธ์จาก Read-Only Subagents หรือข้อความ 'Error: ...'.
    """
    try:
        try:
            parsed = json.loads(tasks_json or "[]")
            if not isinstance(parsed, list) or not parsed:
                return "tasks_json ต้องเป็น JSON list ที่มีอย่างน้อย 1 งาน"
        except json.JSONDecodeError as exc:
            return f"รูปแบบ JSON ไม่ถูกต้อง: {exc}"

        tasks: list[dict[str, str]] = []
        for idx, item in enumerate(parsed[:3], start=1):
            if isinstance(item, dict):
                goal = str(item.get("goal") or "").strip()
                ctx = str(item.get("context") or "").strip()
                if goal:
                    tasks.append({"id": f"sub_{idx}", "goal": goal, "context": ctx})
        if not tasks:
            return "ไม่พบรายการงานที่มีฟิลด์ 'goal' ที่ถูกต้อง"

        read_only_tools = [t for t in ALL_TRINITY_TOOLS if t.name not in DELEGATE_BLOCKED_TOOLS]
        if _subagent_runner_provider is None:
            return "ระบบ Subagent runner ยังไม่ได้เชื่อมต่อ"
        return _subagent_runner_provider(tasks, read_only_tools)
    except Exception as exc:
        return f"Error: เกิดข้อผิดพลาดในการรัน Subagent ({exc})"


@tool
def get_morning_delta_briefing() -> str:
    """อ่านสรุปส่วนต่างประจำวันรอบ 24 ชม. (Morning Delta-Only Briefing) สำหรับผู้จัดการกองทุน (PM).

    รวบรวม 4 มิติ: Portfolio Delta, Macro Delta, Breached Thesis Exceptions, และ Pending Actions.

    Returns:
        str: สรุป Morning Delta Briefing ประจำวัน หรือข้อความ 'Error: ...'.
    """
    try:
        if _morning_pm_review_provider:
            return _morning_pm_review_provider()
        return "Error: morning PM review service unavailable (provider not connected)"
    except Exception as e:
        return f"Error: ไม่สามารถดึงข้อมูล Morning Delta ได้ ({e})"


@tool
def get_active_stock_theses(ticker: str = "") -> str:
    """ดึงข้อมูลสมมติฐานการลงทุนที่มีผลบังคับใช้ (Active Thesis Claims) และเกณฑ์ Falsifier Floor ของหุ้น.

    แสดงเกณฑ์ตัวเลขชี้ขาดที่ลบล้างสมมติฐาน, วันที่ Catalyst สำคัญ, และระดับความน่าเชื่อถือ (Evidence Tier).

    Args:
        ticker: รหัสหุ้น เช่น 'NVDA', 'MSFT', 'CPALL.BK' (หากไม่ระบุจะดึงหุ้นทั้งหมดที่มีสมมติฐาน).

    Returns:
        str: JSON หรือข้อความสรุป Active Thesis Claims หรือข้อความ 'Error: ...'.
    """
    try:
        if _stock_theses_provider:
            return _stock_theses_provider(ticker)
        return f"Error: active stock theses service unavailable for '{ticker}' (provider not connected)"
    except Exception as e:
        return f"Error: ไม่สามารถดึงข้อมูล Theses ได้ ({e})"


@tool
def synthesize_and_save_stock_thesis(ticker: str, dry_run: bool = False) -> str:
    """วิเคราะห์และสังเคราะห์สมมติฐานการลงทุน (Investment Thesis) และเกณฑ์ Falsifiers 3 เสาหลัก (Stop Loss, การเติบโต, อัตรากำไร).

    พร้อมทั้งบันทึก Falsifiers ลงในระบบอัตโนมัติ เพื่อให้ Thesis Watchdog ติดตามเฝ้าระวังพอร์ต.

    Args:
        ticker: รหัสหุ้น เช่น 'FTNT', 'GOOGL', 'NFLX', 'BDMS.BK'.
        dry_run: หากเป็น True จะเป็นการจำลองผลการสังเคราะห์โดยยังไม่บันทึกจริง (Default: False).

    Returns:
        str: ผลการสังเคราะห์และบันทึก Investment Thesis หรือข้อความ 'Error: ...'.
    """
    try:
        if _thesis_synthesizer_provider:
            return _thesis_synthesizer_provider(ticker, dry_run)
        return f"Error: thesis synthesizer service unavailable for {ticker} (provider not connected)"
    except Exception as e:
        return f"Error: เกิดข้อผิดพลาดในการสังเคราะห์ Thesis สำหรับ {ticker} ({e})"


@tool
def batch_synthesize_portfolio_theses(portfolio_id: str = "default", dry_run: bool = False) -> str:
    """สแกนหุ้นทั้งหมดในพอร์ตที่ยังไม่มี Thesis (Uncovered Holdings) แล้วสังเคราะห์และบันทึก FalsifierRules ครบทุกตัวให้อัตโนมัติ.

    ช่วยยกระดับ Portfolio Thesis Coverage จากเดิมขึ้นสู่มาตรฐานสถาบัน (> 80%) ทันที.

    Args:
        portfolio_id: รหัสพอร์ต เช่น 'default'.
        dry_run: หากเป็น True จะเป็นการจำลองสแกนและสังเคราะห์โดยยังไม่บันทึกจริง (Default: False).

    Returns:
        str: สรุปผลการสังเคราะห์ Theses แบบ Batch ของพอร์ต หรือข้อความ 'Error: ...'.
    """
    try:
        if _batch_thesis_synthesizer_provider:
            return _batch_thesis_synthesizer_provider(portfolio_id, dry_run)
        return "Error: batch thesis synthesizer service unavailable (provider not connected)"
    except Exception as e:
        return f"Error: เกิดข้อผิดพลาดในการรัน Batch สังเคราะห์ Theses ({e})"


# All 31 Tools across 8 Domains
ALL_TRINITY_TOOLS = [
    # Domain 1: Macro & Geopolitics
    get_latest_macro_summary,
    get_latest_daily_digest,
    get_upcoming_economic_events,
    # Domain 2: Equity & Thesis
    get_equity_report_summary,
    get_equity_promises_and_reviews,
    get_active_stock_theses,
    synthesize_and_save_stock_thesis,
    batch_synthesize_portfolio_theses,
    # Domain 3: Portfolio & Advisory
    get_portfolio_overview,
    get_portfolio_look_through,
    get_fund_performance,
    compare_mutual_funds,
    get_portfolio_advisory_and_alerts,
    get_portfolio_opportunities,
    get_morning_delta_briefing,
    # Domain 4: Investor Identity
    get_investor_essence_and_buckets,
    # Domain 5: Market & Screener
    query_terminal_v2_screener,
    # Domain 6: Knowledge Vault & History
    search_knowledge_vault,
    save_insight_to_vault,
    search_past_advisor_sessions,
    # Domain 7: Research & Operations
    trigger_deep_research_job,
    get_kanban_and_routine_status,
    # Domain 8: Hermes Sandbox, Skills, Memory & Orchestration
    run_sandbox_calculation,
    read_sandbox_skill,
    save_sandbox_skill,
    patch_sandbox_skill,
    read_advisor_memory,
    update_advisor_memory,
    manage_advisor_todos,
    delegate_subagent_tasks,
    search_trinity_tools,
]

TRINITY_TOOL_GROUPS: tuple[ToolGroupSpec, ...] = (
    ToolGroupSpec(
        name="macro_digest",
        tools=(get_latest_macro_summary, get_latest_daily_digest, get_upcoming_economic_events),
        keywords=("macro", "fed", "fomc", "cpi", "yield", "dxy", "เศรษฐกิจ", "ดอกเบี้ย"),
        description="Macroeconomic briefings, daily digests, and upcoming economic catalysts",
    ),
    ToolGroupSpec(
        name="equity_thesis",
        tools=(
            get_equity_report_summary,
            get_equity_promises_and_reviews,
            get_active_stock_theses,
            synthesize_and_save_stock_thesis,
            batch_synthesize_portfolio_theses,
        ),
        keywords=("equity", "stock", "thesis", "falsifier", "valuation", "margin", "หุ้น", "งบ"),
        description="Individual equity reports, management promise tracking, and thesis falsifiers",
    ),
    ToolGroupSpec(
        name="portfolio_advisory",
        tools=(
            get_portfolio_overview,
            get_portfolio_look_through,
            get_fund_performance,
            compare_mutual_funds,
            get_portfolio_advisory_and_alerts,
            get_portfolio_opportunities,
            get_morning_delta_briefing,
            get_investor_essence_and_buckets,
        ),
        keywords=(
            "portfolio",
            "holding",
            "nav",
            "rebalance",
            "bucket",
            "risk",
            "fund",
            "drawdown",
            "พอร์ต",
            "จัดสรร",
            "กองทุน",
        ),
        description="Portfolio positions, look-through exposure, mutual fund performance/comparison, morning delta, and investor identity",
    ),
    ToolGroupSpec(
        name="market_screener",
        tools=(query_terminal_v2_screener,),
        keywords=("screener", "price", "pe", "pbv", "market", "ราคา", "สแกน"),
        description="Live market pricing and valuation screener",
    ),
    ToolGroupSpec(
        name="knowledge_history",
        tools=(search_knowledge_vault, save_insight_to_vault, search_past_advisor_sessions),
        keywords=("vault", "history", "session", "note", "recall", "ความจำ", "ประวัติ", "ย้อนหลัง"),
        description="Obsidian Knowledge Vault search/save and cross-session transcript search",
    ),
    ToolGroupSpec(
        name="operations_research",
        tools=(trigger_deep_research_job, get_kanban_and_routine_status),
        keywords=("research", "kanban", "routine", "catalyst", "job", "วิจัย", "คิวงาน"),
        description="Deep research request approval cards, Kanban pipeline, and thesis routines",
    ),
    ToolGroupSpec(
        name="hermes_sandbox",
        tools=(
            run_sandbox_calculation,
            read_sandbox_skill,
            save_sandbox_skill,
            patch_sandbox_skill,
            read_advisor_memory,
            update_advisor_memory,
        ),
        keywords=("dcf", "calc", "python", "skill", "memory", "คำนวณ", "สกิล"),
        description="Session-persistent Decimal sandbox kernel, skill library, and long-term memory",
    ),
    ToolGroupSpec(
        name="meta_orchestration",
        tools=(manage_advisor_todos, delegate_subagent_tasks, search_trinity_tools),
        keywords=("todo", "checklist", "delegate", "parallel", "tool", "วางแผน", "แตกงาน"),
        description="Session todo checklists, parallel read-only subagent delegation, and tool discovery",
    ),
)

TRINITY_TOOL_REGISTRY = ProgressiveToolRegistry(
    agent_name="trinity_advisor",
    core_tools=ALL_TRINITY_TOOLS,
    groups=TRINITY_TOOL_GROUPS,
)


def get_wrapped_trinity_tools():
    """Wrap all Trinity tools with harness for safety, output truncation, and circuit breakers."""
    raw_tools = TRINITY_TOOL_REGISTRY.all_tools()
    wrapped = []
    for raw in raw_tools:
        # A vault search returns five notes of up to about 2,600 characters; at 4,000 the model saw two of them.
        limit = 14_000 if raw is search_knowledge_vault else 4000
        wrapped += wrap_tools_with_harness([raw], max_output_chars=limit)
    return wrapped


def create_mcp_server() -> Any:
    """Construct a FastMCP server instance exposing all 31 Trinity tools."""
    try:
        from fastmcp import FastMCP
        server = FastMCP(
            name="Trinity Wealth Engine",
        )
        for t in ALL_TRINITY_TOOLS:
            server.add_tool(t.func)
        return server
    except ImportError:
        log.warning("FastMCP not installed, standalone MCP server unavailable")
        return None


if __name__ == "__main__":
    # When executed directly (e.g. `python -m tools.hermes_bridge.trinity_mcp_server`),
    # launch the standard FastMCP server over stdio for external MCP clients
    mcp_app = create_mcp_server()
    if mcp_app:
        mcp_app.run()
