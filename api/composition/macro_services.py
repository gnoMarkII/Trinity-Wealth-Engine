"""Services about the economy, its calendar and the daily digest."""
from functools import lru_cache

from api.composition.entrance import wiring
from application.macro.economic_calendar_service import EconomicCalendarService
from application.macro.service import MacroApplicationService, PortfolioCalendarApplicationService
from tools.macro.adapters.economic_calendar_adapter import JsonEconomicReleaseStore, official_sources
from tools.macro.adapters.market_calendar_adapter import (
    MarketAssetResolverAdapter as MacroMarketAssetResolverAdapter,
    MarketCalendarAdapter,
)
from tools.macro.adapters.news_funnel_store_adapter import NewsFunnelStoreAdapter
from tools.macro.adapters.strategy_vault_adapter import IndicatorSeriesAdapter, StrategyVaultAdapter
from tools.portfolio.service import PortfolioService


def get_macro_service() -> MacroApplicationService:
    """Compose Macro read-model ports at the application boundary."""
    strategy = StrategyVaultAdapter(vault_path=wiring()._get_vault_path())
    return MacroApplicationService(
        strategy=strategy,
        indicators=IndicatorSeriesAdapter(strategy),
        news_funnel=NewsFunnelStoreAdapter(),
    )


class _PortfolioReadAdapter:
    """Narrow read port over the legacy Portfolio facade."""

    def __init__(self, service: PortfolioService) -> None:
        self._service = service

    def get_state(self, portfolio_id: str):
        return self._service.get_structured_portfolio_state(portfolio_id=portfolio_id)

    def get_watchlist(self, portfolio_id: str):
        return self._service.get_structured_watchlist(portfolio_id=portfolio_id)


def get_portfolio_calendar_service() -> PortfolioCalendarApplicationService:
    """Compose the Portfolio Calendar application service."""
    return PortfolioCalendarApplicationService(
        portfolio=wiring()._PortfolioReadAdapter(wiring().get_portfolio_service()),
        resolver=MacroMarketAssetResolverAdapter(),
        calendar=MarketCalendarAdapter(),
    )


@lru_cache(maxsize=1)
def get_economic_calendar_service() -> EconomicCalendarService:
    """One instance, so that requests share the daily reading and its failures."""
    return EconomicCalendarService(sources=official_sources(), store=JsonEconomicReleaseStore())


def get_digest_service():
    """Dependency provider for DigestApplicationService."""
    from application.macro.digest_service import DigestApplicationService
    from tools.macro.adapters.digest_adapter import (
        DigestCalendarAdapter,
        DigestPortfolioReaderAdapter,
        DigestCandidateFetcherAdapter,
        DigestTranscriptAdapter,
        DigestLLMAdapter,
        DigestStorageAdapter,
    )
    vault_path = wiring()._get_vault_path()
    port_svc = wiring().get_portfolio_service()
    look_through_svc = wiring().get_fund_look_through_service()
    cal_svc = wiring().get_portfolio_calendar_service()
    reader = DigestPortfolioReaderAdapter(
        portfolio_service=port_svc,
        vault_root=str(vault_path),
        look_through_service=look_through_svc,
    )

    return DigestApplicationService(
        portfolio_reader=reader,
        candidate_fetcher=DigestCandidateFetcherAdapter(portfolio_reader=reader),
        transcript_port=DigestTranscriptAdapter(),
        llm_port=DigestLLMAdapter(),
        storage_port=DigestStorageAdapter(vault_root=str(vault_path)),
        calendar_port=DigestCalendarAdapter(calendar_service=cal_svc),
    )


def get_macro_vintage_service():
    """Dependency provider for MacroVintageApplicationService (Chapter 6 & App H)."""
    from application.macro.vintage_service import MacroVintageApplicationService
    return MacroVintageApplicationService()


def get_thai_hard_data_service():
    """Dependency provider for keyless Thai Hard Data sync & official release updates."""
    from application.macro.thai_hard_data_service import ThaiHardDataApplicationService
    from tools.macro.adapters.thai_hard_data_adapter import ThaiHardDataStoreAdapter
    return ThaiHardDataApplicationService(store=ThaiHardDataStoreAdapter())
