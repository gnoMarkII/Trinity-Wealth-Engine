"""Concrete outbound adapters for Trinity Guru Roundtable (tools layer).

Architecture Rule: Lives in ``tools/roundtable/``; NEVER imports ``api.*``.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from application.roundtable.ports import (
    ContextDataProvidersPort,
    SandboxCalcPort,
    SettlementPricePort,
    ThesisUpdaterPort,
    VaultNoteWriterPort,
)
from core.roundtable.models import FrozenContextPacket
from tools.hermes_bridge.sandbox_adapter import SandboxAdapter
from tools.roundtable.what_if import read_question, write_script
from core.portfolio.security_identity import resolve_market

log = logging.getLogger(__name__)


class CallableContextDataProvidersAdapter(ContextDataProvidersPort):
    """Bridges narrow domain query callables into ContextDataProvidersPort without api.* imports."""

    def __init__(
        self,
        *,
        instrument_resolver: Callable[[str], Dict[str, Any]],
        equity_detail_reader: Callable[[str], Optional[Dict[str, Any]]],
        equity_review_reader: Callable[[str, str], Optional[Dict[str, Any]]],
        macro_dashboard_reader: Callable[[], Optional[Dict[str, Any]]],
        daily_digest_reader: Callable[[], Optional[Dict[str, Any]]],
        portfolio_state_reader: Callable[[str], Optional[Dict[str, Any]]],
        confirmed_axis_reader: Callable[[str], Optional[Dict[str, Any]]],
        active_thesis_reader: Callable[[str], Optional[Dict[str, Any]]],
        research_dispatcher: Optional[Callable[[str], Optional[str]]] = None,
        equity_news_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        equity_notes_lister: Optional[Callable[[str, int], Optional[Dict[str, Any]]]] = None,
        equity_note_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        financial_context_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        bucket_policy_reader: Optional[Callable[[str], Optional[List[Dict[str, Any]]]]] = None,
        watchlist_reader: Optional[Callable[[str], Optional[List[Dict[str, Any]]]]] = None,
        thesis_exceptions_reader: Optional[Callable[[str], Optional[List[Dict[str, Any]]]]] = None,
        promise_scores_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        analyst_context_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        insider_db_summary_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        portfolio_advisory_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        investor_essence_reader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        live_macro_reader: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        self._instrument_resolver = instrument_resolver
        self._equity_detail_reader = equity_detail_reader
        self._equity_review_reader = equity_review_reader
        self._macro_dashboard_reader = macro_dashboard_reader
        self._daily_digest_reader = daily_digest_reader
        self._portfolio_state_reader = portfolio_state_reader
        self._confirmed_axis_reader = confirmed_axis_reader
        self._active_thesis_reader = active_thesis_reader
        self._research_dispatcher = research_dispatcher
        self._equity_news_reader = equity_news_reader
        self._equity_notes_lister = equity_notes_lister
        self._equity_note_reader = equity_note_reader
        self._financial_context_reader = financial_context_reader
        self._bucket_policy_reader = bucket_policy_reader
        self._watchlist_reader = watchlist_reader
        self._thesis_exceptions_reader = thesis_exceptions_reader
        self._promise_scores_reader = promise_scores_reader
        self._analyst_context_reader = analyst_context_reader
        self._insider_db_summary_reader = insider_db_summary_reader
        self._portfolio_advisory_reader = portfolio_advisory_reader
        self._investor_essence_reader = investor_essence_reader
        self._live_macro_reader = live_macro_reader

    def resolve_instrument(self, ticker: str) -> Dict[str, Any]:
        try:
            return self._instrument_resolver(ticker) or {}
        except Exception as exc:
            log.debug("resolve_instrument(%s) error: %s", ticker, exc)
            return {}

    def get_equity_detail(self, ticker: str) -> Optional[Dict[str, Any]]:
        try:
            return self._equity_detail_reader(ticker)
        except Exception as exc:
            log.debug("get_equity_detail(%s) error: %s", ticker, exc)
            return None

    def get_equity_position_review(self, ticker: str, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        try:
            return self._equity_review_reader(ticker, portfolio_id)
        except Exception as exc:
            log.debug("get_equity_position_review(%s) error: %s", ticker, exc)
            return None

    def get_equity_news(self, ticker: str) -> Optional[Dict[str, Any]]:
        if self._equity_news_reader is None:
            return None
        try:
            return self._equity_news_reader(ticker)
        except Exception as exc:
            log.debug("get_equity_news(%s) error: %s", ticker, exc)
            return None

    def list_equity_notes(self, ticker: str, days: int = 30) -> Optional[Dict[str, Any]]:
        if self._equity_notes_lister is None:
            return None
        try:
            return self._equity_notes_lister(ticker, days)
        except Exception as exc:
            log.debug("list_equity_notes(%s) error: %s", ticker, exc)
            return None

    def read_equity_note(self, relative_path: str) -> Optional[Dict[str, Any]]:
        if self._equity_note_reader is None:
            return None
        try:
            return self._equity_note_reader(relative_path)
        except Exception as exc:
            log.debug("read_equity_note(%s) error: %s", relative_path, exc)
            return None

    def get_macro_dashboard(self) -> Optional[Dict[str, Any]]:
        try:
            return self._macro_dashboard_reader()
        except Exception as exc:
            log.debug("get_macro_dashboard error: %s", exc)
            return None

    def get_live_macro_observables(self) -> Optional[Dict[str, Any]]:
        if self._live_macro_reader is None:
            return None
        try:
            return self._live_macro_reader()
        except Exception as exc:
            log.debug("get_live_macro_observables error: %s", exc)
            return None

    def get_daily_digest(self) -> Optional[Dict[str, Any]]:
        try:
            return self._daily_digest_reader()
        except Exception as exc:
            log.debug("get_daily_digest error: %s", exc)
            return None

    def get_portfolio_state(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        try:
            return self._portfolio_state_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_portfolio_state error: %s", exc)
            return None

    def get_confirmed_investment_axis(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        try:
            return self._confirmed_axis_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_confirmed_investment_axis error: %s", exc)
            return None

    def get_financial_context(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        if self._financial_context_reader is None:
            return None
        try:
            return self._financial_context_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_financial_context error: %s", exc)
            return None

    def get_bucket_policy(self, portfolio_id: str = "default") -> Optional[List[Dict[str, Any]]]:
        if self._bucket_policy_reader is None:
            return None
        try:
            return self._bucket_policy_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_bucket_policy error: %s", exc)
            return None

    def get_watchlist(self, portfolio_id: str = "default") -> Optional[List[Dict[str, Any]]]:
        if self._watchlist_reader is None:
            return None
        try:
            return self._watchlist_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_watchlist error: %s", exc)
            return None

    def get_active_thesis(self, ticker: str) -> Optional[Dict[str, Any]]:
        try:
            return self._active_thesis_reader(ticker)
        except Exception as exc:
            log.debug("get_active_thesis(%s) error: %s", ticker, exc)
            return None

    def get_thesis_pending_exceptions(self, ticker: str) -> Optional[List[Dict[str, Any]]]:
        if self._thesis_exceptions_reader is None:
            return None
        try:
            return self._thesis_exceptions_reader(ticker)
        except Exception as exc:
            log.debug("get_thesis_pending_exceptions(%s) error: %s", ticker, exc)
            return None

    def get_promise_ledger_scores(self, ticker: str) -> Optional[Dict[str, Any]]:
        if self._promise_scores_reader is None:
            return None
        try:
            return self._promise_scores_reader(ticker)
        except Exception as exc:
            log.debug("get_promise_ledger_scores(%s) error: %s", ticker, exc)
            return None

    def get_analyst_context(self, ticker: str) -> Optional[Dict[str, Any]]:
        if self._analyst_context_reader is None:
            return None
        try:
            return self._analyst_context_reader(ticker)
        except Exception as exc:
            log.debug("get_analyst_context(%s) error: %s", ticker, exc)
            return None

    def get_insider_db_summary(self, ticker: str) -> Optional[Dict[str, Any]]:
        if self._insider_db_summary_reader is None:
            return None
        try:
            return self._insider_db_summary_reader(ticker)
        except Exception as exc:
            log.debug("get_insider_db_summary(%s) error: %s", ticker, exc)
            return None

    def get_portfolio_advisory_summary(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        if self._portfolio_advisory_reader is None:
            return None
        try:
            return self._portfolio_advisory_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_portfolio_advisory_summary error: %s", exc)
            return None

    def get_investor_essence(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        if self._investor_essence_reader is None:
            return None
        try:
            return self._investor_essence_reader(portfolio_id)
        except Exception as exc:
            log.debug("get_investor_essence error: %s", exc)
            return None

    def dispatch_equity_research_if_needed(self, ticker: str) -> Optional[str]:
        if self._research_dispatcher is None:
            return None
        try:
            return self._research_dispatcher(ticker)
        except Exception as exc:
            log.warning("dispatch_equity_research_if_needed(%s) error: %s", ticker, exc)
            return None


class OhlcvSettlementPriceAdapter(SettlementPricePort):
    """Fetches daily close prices via injected OHLCV query callable using Decimal."""

    def __init__(self, ohlcv_fetcher: Callable[[str, str, str], Any]) -> None:
        self._fetcher = ohlcv_fetcher

    def _candles_with_dates(self, ticker: str) -> list[tuple[str, Decimal]]:
        try:
            res = self._fetcher(ticker, "1y", "1d")
            candles = getattr(res, "candles", None) or []
            tz = ZoneInfo("Asia/Bangkok") if resolve_market(ticker) == "TH" else ZoneInfo("UTC")
            out: list[tuple[str, Decimal]] = []
            for c in candles:
                ts_ms = getattr(c, "timestamp", None)
                close_val = getattr(c, "close", None)
                if ts_ms is None or close_val is None:
                    continue
                date_str = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=tz).date().isoformat()
                try:
                    out.append((date_str, Decimal(str(close_val))))
                except InvalidOperation:
                    continue
            return out
        except Exception as exc:
            log.debug("Settlement OHLCV fetch error for %s: %s", ticker, exc)
            return []

    def get_close_on_or_after(self, ticker: str, target_date_iso: str) -> Optional[Tuple[str, Decimal]]:
        target = target_date_iso[:10]
        rows = self._candles_with_dates(ticker)
        for d, px in rows:
            if d >= target:
                return d, px
        return rows[-1] if rows else None

    def get_latest_close(self, ticker: str) -> Optional[Tuple[str, Decimal]]:
        rows = self._candles_with_dates(ticker)
        return rows[-1] if rows else None


class RoundtableSandboxCalcAdapter(SandboxCalcPort):
    """Runs safe AST-whitelisted Python Decimal calculations inside manager_sandbox/."""

    def __init__(self, sandbox: Optional[SandboxAdapter] = None) -> None:
        self._sandbox = sandbox or SandboxAdapter()

    def _extract_usd_thb_fx_rate(self, packet: FrozenContextPacket) -> Optional[str]:
        eq_data = packet.equity_data if isinstance(packet.equity_data, dict) else {}
        for key in ("fx_usd_thb", "usd_thb_fx_rate", "usd_thb", "fx_rate"):
            val = eq_data.get(key)
            if val is not None:
                try:
                    d = Decimal(str(val).replace(",", ""))
                    if d > 0:
                        return str(d)
                except InvalidOperation:
                    pass
        fx_rates = eq_data.get("fx_rates") if isinstance(eq_data.get("fx_rates"), dict) else {}
        for k in ("THB", "USD_THB", "USD/THB"):
            if fx_rates.get(k) is not None:
                try:
                    d = Decimal(str(fx_rates[k]).replace(",", ""))
                    if d > 0:
                        return str(d)
                except InvalidOperation:
                    pass

        for txt in (packet.portfolio_guard.summary_text or "", packet.macro_report_text or ""):
            m = re.search(r"(?:FX\s+)?USD/THB\s*[:=]\s*(\d+(?:\.\d+)?)", txt, re.IGNORECASE)
            if m:
                try:
                    d = Decimal(m.group(1))
                    if d > 0:
                        return str(d)
                except InvalidOperation:
                    pass
        return None

    def run_what_if_calculation(self, question: str, packet: FrozenContextPacket) -> Dict[str, Any]:
        # Build deterministic Decimal calculation script anchored on packet numbers + user question parameters
        cur_price = (
            packet.instrument_anchor.current_price
            if packet.instrument_anchor and packet.instrument_anchor.current_price
            else None
        )
        stock_currency = (
            (packet.instrument_anchor.currency or "USD").strip().upper()
            if packet.instrument_anchor
            else "USD"
        )
        usd_thb_fx = self._extract_usd_thb_fx_rate(packet)

        asked = read_question(question, stock_currency, usd_thb_fx)
        script = write_script(
            question, asked, stock_currency=stock_currency, cur_price=cur_price, usd_thb_fx=usd_thb_fx,
            pg=packet.portfolio_guard,
        )
        exec_res = self._sandbox.execute_scratch_script("roundtable_calc.py", script)
        return {
            "is_success": exec_res.is_success,
            "output": exec_res.output,
            "duration_ms": int(exec_res.duration_seconds * 1000),
            "script": script,
        }


class ObsidianRoundtableVaultWriterAdapter(VaultNoteWriterPort):
    """Writes distilled Roundtable notes to Obsidian Vault using save_memory / KnowledgeWriteService."""

    def __init__(self, writer_fn: Optional[Callable[[str, str, Optional[str], Sequence[str]], Dict[str, Any]]] = None) -> None:
        self._writer_fn = writer_fn

    def save_roundtable_note(
        self,
        *,
        title: str,
        markdown_content: str,
        ticker: Optional[str],
        tags: Sequence[str],
    ) -> Dict[str, Any]:
        if self._writer_fn is not None:
            return self._writer_fn(title, markdown_content, ticker, tags)
        from tools.archivist.writer import save_memory

        folder = f"20_Stocks/{ticker.strip().upper()}" if ticker else "30_Knowledge_Base/Advisor_Notes"
        res = save_memory.invoke(
            {
                "title": title,
                "content": markdown_content,
                "folder_path": folder,
                "tags": list(tags),
                "entity_type": "concept",
            }
        )
        return {"ok": True, "vault_path": str(res)}


class RoundtableThesisUpdaterAdapter(ThesisUpdaterPort):
    """Revises active stock thesis using an injected ThesisApplicationService."""

    def __init__(self, thesis_service_getter: Callable[[], Any]) -> None:
        self._getter = thesis_service_getter

    def revise_thesis_from_roundtable(
        self,
        *,
        ticker: str,
        claim_statement: str,
        kill_switches: Sequence[str],
    ) -> Dict[str, Any]:
        svc = self._getter()
        existing = svc.get_active_thesis(ticker)
        falsifiers = list(getattr(existing, "falsifiers", ()) or ()) if existing else []
        catalysts = list(getattr(existing, "linked_catalysts", ()) or ()) if existing else []

        ks_note = ""
        if kill_switches:
            ks_note = "\n\n[Kill-Switches from Guru Roundtable]\n" + "\n".join(f"- {k}" for k in kill_switches)
        full_claim = f"{claim_statement.strip()}{ks_note}"

        if existing is None:
            rec = svc.record_new_thesis(
                ticker=ticker,
                claim_statement=full_claim,
                falsifiers=falsifiers,
                catalysts=catalysts,
                author_role="HERMES_ROUNDTABLE",
            )
        else:
            rec = svc.revise_thesis(
                ticker=ticker,
                claim_statement=full_claim,
                falsifiers=falsifiers,
                catalysts=catalysts,
                author_role="HERMES_ROUNDTABLE",
                prior_claim_id=getattr(existing, "claim_id", None),
            )
        return {"claim_id": getattr(rec, "claim_id", ""), "ticker": ticker}
