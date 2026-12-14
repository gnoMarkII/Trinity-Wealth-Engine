"""Concrete Infrastructure Adapters for PVD Allocation Advisor.

Architecture Layer: tools/portfolio/adapters/ (Infrastructure / Driven Adapters)
Implements:
- PvdSidecarVaultAdapter (Atomic JSON cache in Obsidian Vault)
- PvdMultiPortfolioReaderAdapter (PortfolioService multi-portfolio reader)
- PvdResearchIntelAdapter (Equity Sidecars, Theses, Daily News Digest)
- PvdAiSignalAnalystAdapter (Structured LLM bounded signal extraction)
"""
from __future__ import annotations

from decimal import Decimal
import html
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from core.llm_factory import invoke_structured_llm
from core.model_registry import REGISTRY
from core.portfolio_advisory.pvd_models import AiFundSignal
from core.security import validate_ticker
from schemas.pvd_allocation_schemas import PvdAiSidecarRecord
from tools._atomic_io import _atomic_write_to
from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter

log = logging.getLogger(__name__)


class _LlmFundSignalItem(BaseModel):
    fund_code: str
    conviction_tilt_pct: float = Field(default=0.0, description="Bounded qualitative conviction tilt strictly between -5.0 and +5.0")
    fx_alignment: Literal["favorable", "neutral", "unfavorable"] = "neutral"
    rationale: str = Field(default="", description="Concise Thai rationale citing specific system evidence")
    risk_flags: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)


class _LlmSignalAnalysisResponse(BaseModel):
    ai_summary: str = Field(default="", description="Short Thai executive summary of key adjustments and evidence")
    signals: List[_LlmFundSignalItem] = Field(default_factory=list)


class PvdSidecarVaultAdapter:
    """Persists and retrieves PVD AI Signal sidecar caches atomically."""

    def __init__(self, vault_path: Optional[Path] = None) -> None:
        self.vault_path = vault_path or Path(os.getenv("OBSIDIAN_VAULT_PATH", "memories"))
        self.advisory_dir = self.vault_path / "30_Knowledge_Base" / "Portfolio" / "Advisory"

    def _sidecar_path(self, portfolio_id: str) -> Path:
        suffix = "" if portfolio_id == "default" else f"_{portfolio_id}"
        return self.advisory_dir / f"PVD_Allocation{suffix}_latest.json"

    def load_latest_ai_cache(self, portfolio_id: str = "default") -> Optional[PvdAiSidecarRecord]:
        path = self._sidecar_path(portfolio_id)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return PvdAiSidecarRecord.model_validate(raw)
        except Exception as e:
            log.warning("Failed to load PVD AI sidecar cache: %s", e)
            return None

    def save_ai_cache(self, record: PvdAiSidecarRecord, portfolio_id: str = "default") -> None:
        self.advisory_dir.mkdir(parents=True, exist_ok=True)
        path = self._sidecar_path(portfolio_id)
        _atomic_write_to(path, record.model_dump_json(indent=2))


class PvdMultiPortfolioReaderAdapter:
    """Reads portfolio metadata and structured states across all user portfolios."""

    def __init__(self, portfolio_service: Any) -> None:
        self._svc = portfolio_service

    def list_portfolios(self) -> List[Any]:
        return self._svc.list_portfolios()

    def get_portfolio_state(self, portfolio_id: str = "default") -> Any:
        return self._svc.get_structured_portfolio_state(
            refresh_prices=False,
            fetch_fundamentals=False,
            portfolio_id=portfolio_id,
        )


def _ticker_lookup_candidates(raw_tk: str) -> List[str]:
    """Expand Finnomena/Bloomberg ticker formats (e.g. NVDA/US, PTT/TH, CPALL) into lookup candidates."""
    s = (raw_tk or "").strip().upper()
    if not s:
        return []
    if "/" in s:
        base, suffix = s.split("/", 1)
        base = base.strip()
        suffix = suffix.strip()
        cands = [f"{base}.BK", base] if suffix == "TH" and base else ([base] if base else [])
    elif s.endswith(".BK"):
        base = s[:-3]
        cands = [s, base] if base else [s]
    else:
        cands = [s, f"{s}.BK"]
    seen: set[str] = set()
    return [c for c in cands if c and not (c in seen or seen.add(c))]


def _strip_rss_html(text: Any) -> str:
    cleaned = html.unescape(str(text or ""))
    cleaned = re.sub(r"</?[A-Za-z][^>]*>", " ", cleaned)
    cleaned = re.sub(r"</?[A-Za-z][^\n]*$", "", cleaned)
    return " ".join(cleaned.split())


def _append_normalized_news_items(
    raw_items: Any,
    out: List[Dict[str, Any]],
    seen_titles: set[str],
    limit: int,
) -> None:
    if not isinstance(raw_items, list):
        return
    for item in reversed(raw_items):
        if len(out) >= limit:
            return
        if not isinstance(item, dict):
            continue
        title = _strip_rss_html(item.get("title") or item.get("headline") or item.get("topic") or "")[:140]
        if not title or title.upper() in seen_titles:
            continue
        seen_titles.add(title.upper())
        out.append({
            "title": title,
            "summary": _strip_rss_html(item.get("summary") or item.get("impact") or item.get("description") or "")[:200],
            "date": str(item.get("date") or item.get("published_at") or item.get("published") or item.get("fetched_at") or "").strip()[:10],
        })


class PvdResearchIntelAdapter:
    """Reads existing system intel (Equity Sidecars, Theses, News Digest) fail-open."""

    def __init__(
        self,
        vault_path: Optional[Path] = None,
        thesis_dir: Optional[Path] = None,
        digest_path: Optional[Path] = None,
        news_funnel_path: Optional[Path] = None,
    ) -> None:
        self.vault_path = vault_path or Path(os.getenv("OBSIDIAN_VAULT_PATH", "memories"))
        self._sidecar_adapter = EquitySidecarAdapter(vault_path=self.vault_path)
        self._thesis_dir = thesis_dir or Path(os.environ.get("THESIS_DATA_DIR", "data/theses"))
        self._digest_path = digest_path or Path(os.environ.get("DIGEST_STORE_PATH", "data/digest_store.json"))
        self._news_funnel_path = news_funnel_path or Path(os.environ.get("NEWS_FUNNEL_STATE_PATH", "data/news_funnel_state.json"))

    def get_equity_sidecars(self) -> Dict[str, Any]:
        try:
            return self._sidecar_adapter.get_all_equity_sidecars()
        except Exception as e:
            log.debug("Equity sidecar read failed: %s", e)
            return {}

    def get_theses_for_tickers(self, tickers: List[str]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        if not self._thesis_dir.exists():
            return result
        for raw_tk in tickers:
            key_norm = (raw_tk or "").strip().upper()
            if not key_norm:
                continue
            fpath: Optional[Path] = None
            for cand in _ticker_lookup_candidates(key_norm):
                try:
                    safe_cand = validate_ticker(cand)
                except Exception:
                    continue
                candidate_path = self._thesis_dir / f"{safe_cand}_theses.json"
                if candidate_path.exists():
                    fpath = candidate_path
                    break
            if fpath is None:
                continue
            try:
                raw = json.loads(fpath.read_text(encoding="utf-8"))
                claims = raw if isinstance(raw, list) else raw.get("claims", [])
                active: List[str] = []
                for c in claims[-6:]:
                    if not isinstance(c, dict):
                        continue
                    status = str(c.get("status") or "").strip().upper()
                    if status in ("INVALIDATED", "ARCHIVED", "EXPIRED"):
                        continue
                    text = str(
                        c.get("claim_statement")
                        or c.get("claim_text")
                        or c.get("statement")
                        or c.get("summary")
                        or ""
                    ).strip()[:200]
                    if text:
                        active.append(text)
                if active:
                    result[key_norm] = active[-3:]
            except Exception:
                continue
        return result

    def get_recent_news_digest(self, limit: int = 10) -> List[Dict[str, Any]]:
        cleaned: List[Dict[str, Any]] = []
        seen_titles: set[str] = set()

        if self._digest_path.exists():
            try:
                raw = json.loads(self._digest_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    _append_normalized_news_items(raw, cleaned, seen_titles, limit)
                elif isinstance(raw, dict):
                    for key in ("items", "digests", "cached_news_candidates"):
                        _append_normalized_news_items(raw.get(key), cleaned, seen_titles, limit)
                    for digest_key in ("latest_daily", "latest_weekly"):
                        block = raw.get(digest_key)
                        if isinstance(block, dict):
                            for sub_key in ("items", "highlights", "sections"):
                                _append_normalized_news_items(block.get(sub_key), cleaned, seen_titles, limit)
            except Exception as e:
                log.debug("News digest read failed: %s", e)

        if len(cleaned) < limit and self._news_funnel_path.exists():
            try:
                funnel = json.loads(self._news_funnel_path.read_text(encoding="utf-8"))
                if isinstance(funnel, dict):
                    for key in ("pending_events", "raw_candidates"):
                        _append_normalized_news_items(funnel.get(key), cleaned, seen_titles, limit)
            except Exception as e:
                log.debug("News funnel state read failed: %s", e)

        return cleaned[:limit]


class PvdAiSignalAnalystAdapter:
    """Invokes LLM to synthesize qualitative conviction tilts (-5% to +5%) from system data."""

    def analyze_fund_signals(
        self,
        context_payload: Dict[str, Any],
    ) -> Tuple[Dict[str, AiFundSignal], str]:
        slot = REGISTRY.get("portfolio_synthesizer") or REGISTRY["extractor"]
        prompt_lines = [
            "You are a quantitative-disciplined PVD Portfolio Analyst for a Thai investor.",
            "Analyze the provided system intelligence (Investor Axis asset targets & risk_profile, Macro regime & regional scores, FX outlook, Total-Wealth asset class mix vs external portfolios, fund risk/return & fee metrics including multi-year CAGR, volatility, max drawdown, and TER, plus secondary bottom-up top_holdings_intel & recent news).",
            "IMPORTANT RULES:",
            "1. Do NOT invent final portfolio weights or calculate totals. The deterministic Decimal optimizer will compute final weights.",
            "2. For each fund in `funds`, emit a strictly bounded `conviction_tilt_pct` between -5.0 and +5.0 ONLY (positive = stronger conviction relative to peers; negative = headwinds/crowding/FX risk).",
            "3. Compare `fx_hedged` against `macro_fx_view` to set `fx_alignment` ('favorable', 'neutral', or 'unfavorable').",
            "4. Write `rationale` and `ai_summary` in concise Thai, referencing ONLY evidence present in the JSON context below.",
            "",
            "SYSTEM CONTEXT JSON:",
            json.dumps(context_payload, ensure_ascii=False),
        ]
        response: _LlmSignalAnalysisResponse = invoke_structured_llm(
            _LlmSignalAnalysisResponse,
            model_env=slot.env_var,
            prompt_lines=prompt_lines,
            purpose="pvd_ai_signal_analysis",
            default_model=slot.default,
            max_output_tokens=6000,
        )

        signals: Dict[str, AiFundSignal] = {}
        for item in response.signals:
            code = item.fund_code.strip().upper()
            clamped = max(-5.0, min(5.0, float(item.conviction_tilt_pct)))
            signals[code] = AiFundSignal(
                fund_code=code,
                conviction_tilt_pct=Decimal(str(round(clamped, 2))),
                fx_alignment=item.fx_alignment,
                rationale=item.rationale.strip(),
                risk_flags=[str(x).strip() for x in item.risk_flags if str(x).strip()],
                evidence_refs=[str(x).strip() for x in item.evidence_refs if str(x).strip()],
            )

        return signals, response.ai_summary.strip()
