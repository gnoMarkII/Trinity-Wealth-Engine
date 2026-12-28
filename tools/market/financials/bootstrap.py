"""Financials Service Composition Root."""
from typing import Optional

from tools.market.financials.ports.cache_port import FinancialCachePort
from tools.market.financials.ports.provider_port import FinancialStatementProviderPort
from tools.market.financials.service import FinancialsService


def build_financials_service(
    cache_port: Optional[FinancialCachePort] = None,
    us_provider: Optional[FinancialStatementProviderPort] = None,
    th_provider: Optional[FinancialStatementProviderPort] = None,
    us_fallback_provider: Optional[FinancialStatementProviderPort] = None,
) -> FinancialsService:
    """Build FinancialsService with injected or default concrete adapters."""
    from tools.market.financials.adapters.foreign_annual_report import read_annual_eps, read_year_before
    from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
    from tools.market.financials.adapters.composite_us_provider import CompositeUsFinancialProvider
    from tools.market.financials.adapters.thai_set_provider import ThaiSetFinancialProvider
    from tools.market.financials.adapters.yahoo_currency_source import fetch_currencies
    from tools.market.financials.adapters.yahoo_split_source import fetch_splits

    return FinancialsService(
        cache_port=cache_port or SQLiteCacheAdapter(),
        us_provider=us_provider or CompositeUsFinancialProvider(split_source=fetch_splits),
        us_fallback_provider=us_fallback_provider or ThaiSetFinancialProvider(
            market="US", currency_source=fetch_currencies, older_year_source=read_year_before,
            eps_source=read_annual_eps,
        ),
        th_provider=th_provider or ThaiSetFinancialProvider(currency_source=fetch_currencies),
    )


def build_default_financials_service() -> FinancialsService:
    """Build default FinancialsService wiring default concrete adapters."""
    return build_financials_service()
