"""Concrete adapter implementing PortfolioActionEnginePort using tools.market.portfolio_action_engine."""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Tuple

from application.portfolio.advisory_ports import PortfolioActionEnginePort
from tools.market.portfolio_action_engine import (
    PortfolioActionVerdict,
    build_action_portfolio_state,
    compute_portfolio_action,
)


class DefaultPortfolioActionEngineAdapter(PortfolioActionEnginePort):
    """Wraps pure multi-constraint portfolio action engine functions behind a Port."""

    def build_action_portfolio_state(
        self,
        portfolio_state: Any,
        market: Literal["TH", "US"],
        target_ticker: str = "",
        target_sector: Optional[str] = None,
        sector_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[Optional[dict[str, Any]], Optional[str]]:
        return build_action_portfolio_state(
            portfolio_state,
            market=market,
            target_ticker=target_ticker,
            target_sector=target_sector,
            sector_map=sector_map,
        )

    def compute_portfolio_action(self, **kwargs: Any) -> PortfolioActionVerdict:
        return compute_portfolio_action(**kwargs)

    def make_unavailable_verdict(
        self,
        *,
        ticker: str,
        portfolio_id: str,
        action: str,
        security_stance: Any,
        currency: str,
        action_reasoning: str,
        status: str = "unavailable",
    ) -> PortfolioActionVerdict:
        return PortfolioActionVerdict(
            ticker=ticker,
            portfolio_id=portfolio_id,
            action=action,
            security_stance=security_stance,
            currency=currency,
            action_reasoning=action_reasoning,
            status=status,
        )
