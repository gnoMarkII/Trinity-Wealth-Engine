"""Protocol ports for the deterministic Equity Refresh Workflow.

Architecture Layer: application/equity/ (Ports)
Decouples execute_equity_refresh_workflow from concrete tools, agents, and LLM SDKs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, Tuple


class EquityQuantPort(Protocol):
    """Computes deterministic equity quant signals for a ticker and market."""

    def compute_signals(self, ticker: str, market: str) -> Any:
        ...


class EquityNewsPort(Protocol):
    """Fetches and optionally persists stock news context."""

    def fetch_news(self, ticker: str, market: str) -> str:
        ...

    def persist_news(self, ticker: str, news_text: str) -> None:
        ...


class EquityVaultPort(Protocol):
    """Reads/writes equity sidecars, thesis deltas, portfolio context, and vault memories."""

    def write_sidecar(self, output: Any) -> None:
        ...

    def search_memories(self, keyword: str) -> str:
        ...

    def compute_thesis_delta(
        self, ticker: str, signals: Any, *, current_date: Optional[str] = None
    ) -> Any:
        ...

    def load_portfolio_holding_context(
        self, ticker: str, market: str, signals: Any
    ) -> Any:
        ...


class EquitySynthesizerPort(Protocol):
    """Checks LLM readiness, synthesizes equity narrative, and classifies provider errors."""

    def check_preflight(self) -> Tuple[bool, str]:
        ...

    def synthesize_narrative(self, *, quant_json: str, narrative_json: str) -> Any:
        ...

    def classify_exception(self, exc: Exception) -> Tuple[str, str]:
        ...


# What the text must say about a stock whose profit comes and goes, by ticker. Never raises.
CyclicalBusiness = Callable[[str], Optional[Mapping[str, Any]]]


@dataclass(frozen=True)
class EquityRefreshPorts:
    """Bundled ports required by execute_equity_refresh_workflow."""

    quant: EquityQuantPort
    news: EquityNewsPort
    vault: EquityVaultPort
    synthesizer: EquitySynthesizerPort
    cyclical_business: CyclicalBusiness = lambda ticker: None
