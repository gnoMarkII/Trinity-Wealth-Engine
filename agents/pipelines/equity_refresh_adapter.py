"""Concrete adapter bundle wiring tools and agents into EquityRefreshPorts.

Architecture Layer: agents/pipelines/ (Composition/Adapter boundary)
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

from application.equity.refresh_ports import (
    CyclicalBusiness,
    EquityNewsPort,
    EquityQuantPort,
    EquityRefreshPorts,
    EquitySynthesizerPort,
    EquityVaultPort,
)
from core.portfolio.stock_cap import DEFAULT_STOCK_CAP, StockCap

log = logging.getLogger(__name__)


class DefaultEquityQuantAdapter(EquityQuantPort):
    def compute_signals(self, ticker: str, market: str) -> Any:
        from langchain_core.tools import BaseTool
        from tools.market.equity_quant_tool import compute_equity_quant_signals

        if isinstance(compute_equity_quant_signals, BaseTool):
            return compute_equity_quant_signals.invoke({"ticker": ticker, "market": market})
        return compute_equity_quant_signals(ticker=ticker, market=market)


class DefaultEquityNewsAdapter(EquityNewsPort):
    def fetch_news(self, ticker: str, market: str) -> str:
        try:
            from tools.market.news import ingest_stock_news

            return ingest_stock_news.invoke({"ticker": ticker, "market": market})
        except Exception as exc:
            return f"Error fetching news: {exc}"

    def persist_news(self, ticker: str, news_text: str) -> None:
        if not news_text or not news_text.strip().startswith("---"):
            return
        try:
            from tools.market.news import save_company_news_to_vault

            save_company_news_to_vault(news_text, ticker)
        except Exception as exc:
            log.warning("Failed to persist stock news to vault for %s: %s", ticker, exc)


class DefaultEquityVaultAdapter(EquityVaultPort):
    def __init__(self, stock_cap: StockCap = DEFAULT_STOCK_CAP) -> None:
        self._stock_cap = stock_cap

    def write_sidecar(self, output: Any) -> None:
        from tools.market.equity_sidecar import write_equity_sidecar

        write_equity_sidecar(output)

    def search_memories(self, keyword: str) -> str:
        try:
            from tools.archivist.search import search_memories_with_evidence

            return search_memories_with_evidence.invoke(
                {
                    "keyword": keyword,
                    "retrieval_namespace": "primary",
                    "production_mode": False,
                }
            )
        except Exception as exc:
            return f"Error searching vault: {exc}"

    def compute_thesis_delta(
        self, ticker: str, signals: Any, *, current_date: Optional[str] = None
    ) -> Any:
        from agents.pipelines.equity_helpers import compute_thesis_delta_from_vault

        return compute_thesis_delta_from_vault(ticker, signals, current_date=current_date)

    def load_portfolio_holding_context(
        self, ticker: str, market: str, signals: Any
    ) -> Any:
        from agents.pipelines.equity_helpers import load_portfolio_holding_context

        return load_portfolio_holding_context(ticker, market, signals, stock_cap=self._stock_cap)


class DefaultEquitySynthesizerAdapter(EquitySynthesizerPort):
    def check_preflight(self) -> Tuple[bool, str]:
        from core.llm_factory import check_llm_preflight

        return check_llm_preflight()

    def synthesize_narrative(self, *, quant_json: str, narrative_json: str) -> Any:
        from agents.equity_synthesizer import invoke_equity_synthesizer
        from core.llm_factory import get_chat_model
        from core.model_registry import REGISTRY

        synth_slot = REGISTRY["equity_synthesizer"]
        synth_model = get_chat_model(synth_slot.env_var, default=synth_slot.default)
        return invoke_equity_synthesizer(
            synth_model,
            quant_json=quant_json,
            narrative_json=narrative_json,
        )

    def classify_exception(self, exc: Exception) -> Tuple[str, str]:
        from core.equity_analytics.narrative_check import MISMATCH_CODE, NarrativeMismatchError
        from core.llm_factory import classify_llm_exception

        if isinstance(exc, NarrativeMismatchError):
            return MISMATCH_CODE, str(exc)
        return classify_llm_exception(exc)


def build_default_equity_refresh_ports(
    stock_cap: StockCap = DEFAULT_STOCK_CAP, cyclical_business: CyclicalBusiness = lambda ticker: None,
) -> EquityRefreshPorts:
    """Construct concrete EquityRefreshPorts for production job execution."""
    return EquityRefreshPorts(
        quant=DefaultEquityQuantAdapter(),
        news=DefaultEquityNewsAdapter(),
        vault=DefaultEquityVaultAdapter(stock_cap),
        synthesizer=DefaultEquitySynthesizerAdapter(),
        cyclical_business=cyclical_business,
    )
