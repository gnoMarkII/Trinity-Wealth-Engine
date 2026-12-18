"""Legacy facade for dividend sync — delegates to ``PortfolioCashFlowService``.

The calculation (withholding by currency, dated USD/THB with fail-closed fallback,
received vs upcoming partition, anti-drift summary) lives only in the service; this
module keeps the historical import path and signature for agent tools and tests.
"""
from tools.portfolio import get_default_service


def sync_dividends_from_history(portfolio_id: str = "default") -> dict:
    """Calculate and synchronize accumulated dividends from Trades_Log and dividend history."""
    return get_default_service().sync_dividends_from_history(portfolio_id=portfolio_id)
