"""Protocol Ports for PVD Allocation Advisor Application Boundary.

Architecture Layer: application/portfolio/ (Ports)
Decouples PvdAllocationService from concrete storage, Finnomena HTTP,
Vault, and LLM adapters.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple

from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.fund_performance_models import FundFacts, FundNavHistory
from core.portfolio_advisory.pvd_models import AiFundSignal
from schemas.pvd_allocation_schemas import PvdAiSidecarRecord
from tools.portfolio.domain.pvd_plan_models import PvdPlanConfig


class PvdPlanConfigPort(Protocol):
    """Port for reading and persisting Bank PVD Fund Menu & Plan Constraints."""

    def get_plan_config(self, portfolio_id: str = "default") -> PvdPlanConfig:
        ...

    def save_plan_config(self, config: PvdPlanConfig, portfolio_id: str = "default") -> PvdPlanConfig:
        ...

    def seed_plan_config(
        self,
        portfolio_id: str = "default",
        preset: Literal["statement", "bblam_sinsa", "both"] = "both",
        overwrite: bool = False,
    ) -> PvdPlanConfig:
        ...


class PvdMultiPortfolioReaderPort(Protocol):
    """Port for listing and reading portfolio states across all user portfolios."""

    def list_portfolios(self) -> List[Any]:
        ...

    def get_portfolio_state(self, portfolio_id: str = "default") -> Any:
        ...


class PvdFundDataPort(Protocol):
    """Port for searching Thai mutual funds and fetching look-through + NAV series."""

    def search_funds(self, query: str, limit: int = 20) -> List[Dict[str, str]]:
        ...

    def fetch_constituents(self, symbol: str) -> Optional[Any]:
        ...

    def fetch_nav_series(self, symbol: str, lookback_days: int = 756) -> List[Tuple[str, Decimal]]:
        ...

    def fetch_nav_history(self, symbol: str) -> FundNavHistory:
        ...

    def fetch_fund_facts(self, fund_id: str) -> FundFacts:
        ...


class PvdInvestorAxisReaderPort(Protocol):
    """Port for reading confirmed Investment Axis / policy targets."""

    def get_confirmed_investment_axis(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        ...


class PvdResearchIntelReaderPort(Protocol):
    """Port for gathering system-wide equity sidecars, theses, and news digest context."""

    def get_equity_sidecars(self) -> Dict[str, AnalysisView]:
        ...

    def get_theses_for_tickers(self, tickers: List[str]) -> Dict[str, Any]:
        ...

    def get_recent_news_digest(self, limit: int = 10) -> List[Dict[str, Any]]:
        ...


class PvdAiSignalAnalystPort(Protocol):
    """Port for invoking AI Signal Analyst to emit bounded qualitative tilts per fund."""

    def analyze_fund_signals(
        self,
        context_payload: Dict[str, Any],
    ) -> Tuple[Dict[str, AiFundSignal], str]:
        ...


class PvdSidecarPort(Protocol):
    """Port for caching AI Signal sidecars atomically by portfolio & state_hash."""

    def load_latest_ai_cache(self, portfolio_id: str = "default") -> Optional[PvdAiSidecarRecord]:
        ...

    def save_ai_cache(self, record: PvdAiSidecarRecord, portfolio_id: str = "default") -> None:
        ...
