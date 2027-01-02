"""Services about stocks: prices, accounts, the screener and earnings calls."""
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from api.composition.entrance import wiring
from api.db.adapters import (
    SqliteAnalystCacheAdapter,
    SqliteEarningsCallWorkflowAdapter,
    SqliteInsiderLedgerAdapter,
    SqliteInsiderSyncAdapter,
    SqliteValuationLedgerAdapter,
)
from application.earnings_call.bootstrap import build_earnings_call_service
from application.earnings_call.service import EarningsCallApplicationService
from application.equity.company_profile_service import CompanyProfileService
from application.equity.margin_cycle_service import MarginCycleService
from application.equity.query_service import EquityResearchQueryService
from application.equity.screener_follow_up import ScreenerFollowUpService
from application.equity.screener_service import EquityScreenerService
from application.equity.service import (
    EquityAnalystApplicationService,
    EquityFinancialsApplicationService,
    EquityInsiderApplicationService,
    EquityValuationApplicationService,
)
from application.equity.stock_buzz_service import StockBuzzService
from tools.archivist.composition import build_knowledge_note_writer
from tools.archivist.vault_paths import VaultPaths
from tools.content.earnings_call.adapters.kanban_adapter import KanbanEarningsCallAdapter
from tools.content.earnings_call.adapters.llm_adapter import LlmEarningsCallSummarizerAdapter
from tools.content.earnings_call.adapters.obsidian_adapter import ObsidianEarningsCallAdapter
from tools.market.adapters.equity_research import (
    EquitySidecarValuationAdapter,
    MarketAssetResolverAdapter,
    YFinanceAnalystProviderAdapter,
)
from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
from tools.market.adapters.insider_provider import YFinanceInsiderHistoryAdapter
from tools.market.financials.bootstrap import build_default_financials_service
from tools.market.financials.service import FinancialsService
from tools.market.ohlcv.application.query_service import OHLCVQueryService


def get_ohlcv_service() -> OHLCVQueryService:
    """Dependency provider for the canonical OHLCV query service."""
    return wiring()._OHLCV_SERVICE


def get_financials_service() -> FinancialsService:
    """Dependency provider for FinancialsService."""
    return build_default_financials_service()


def get_equity_financials_service() -> EquityFinancialsApplicationService:
    """Compose the equity financials use case and outbound dependencies."""
    return EquityFinancialsApplicationService(
        resolver=MarketAssetResolverAdapter(),
        financials=build_default_financials_service(),
    )


@lru_cache(maxsize=1)
def get_revenue_parts() -> Any:
    """One reader per process, so the stock page and the arena share what was read."""
    from tools.market.adapters.revenue_parts_adapter import RevenueParts

    return RevenueParts()


@lru_cache(maxsize=1)
def get_company_profile_service() -> CompanyProfileService:
    """One per process, so a page opened twice reads its sources once."""
    from datetime import datetime, timezone

    from tools.market.adapters.company_profile_adapter import CompanyProfileSource, FileCompanyProfileStore
    from tools.market.adapters.yearly_accounts_adapter import YearlyAccounts
    from tools.market.company_facts_source import get_company_info

    return CompanyProfileService(
        resolver=MarketAssetResolverAdapter(),
        source=CompanyProfileSource(get_company_info, wiring().get_revenue_parts().reports, YearlyAccounts().of),
        # Can be fetched again, so backups skip it
        store=FileCompanyProfileStore(Path(__file__).resolve().parents[2] / "data" / "cache" / "company_profiles"),
        clock=lambda: datetime.now(timezone.utc),
        sector_rank=lambda symbol: wiring().get_equity_screener_service().sector_rank(symbol),
    )


@lru_cache(maxsize=1)
def get_margin_cycle_service() -> MarginCycleService:
    """One per process, so a page opened twice reads its sources once."""
    from datetime import datetime, timezone

    from tools.market.adapters.company_profile_adapter import FileCompanyProfileStore
    from tools.market.adapters.quarterly_margins_adapter import MarginCycleSource

    return MarginCycleService(
        resolver=MarketAssetResolverAdapter(),
        source=MarginCycleSource(),
        store=FileCompanyProfileStore(Path(__file__).resolve().parents[2] / "data" / "cache" / "margin_cycles"),
        clock=lambda: datetime.now(timezone.utc),
    )


@lru_cache(maxsize=1)
def get_equity_screener_service() -> EquityScreenerService:
    """One screener per process, so page views share its result and its background refresh."""
    from tools.market.adapters.screener_snapshot_store import FileScreenerSnapshotStore
    from tools.market.adapters.sec_frames_adapter import SecFramesAdapter
    from tools.market.adapters.yahoo_screener_adapter import (
        YahooAnnualAccountsAdapter,
        YahooDividendAdapter,
        YahooExchangeRateAdapter,
        YahooScreenerAdapter,
    )

    data = Path(__file__).resolve().parents[2] / "data"
    cache = data / "cache" / "screener"  # can be fetched again, so backups skip it
    return EquityScreenerService(
        market=YahooScreenerAdapter(),
        sec_accounts=SecFramesAdapter(cache / "sec_frames"),
        other_accounts=YahooAnnualAccountsAdapter(cache / "yahoo_accounts.json"),
        dividend_history=YahooDividendAdapter(cache / "yahoo_dividends.json"),
        exchange_rates=YahooExchangeRateAdapter(),
        store=FileScreenerSnapshotStore(data / "screener"),
    )


@lru_cache(maxsize=1)
def get_stock_buzz_service() -> StockBuzzService:
    """One per process, so page views share the hourly answer."""
    from tools.market.adapters.stock_buzz_adapter import StockBuzzAdapter

    return StockBuzzService(source=StockBuzzAdapter(), screener=wiring().get_equity_screener_service())


def get_equity_analyst_service() -> EquityAnalystApplicationService:
    """Compose the analyst application service and its outbound adapters."""
    return EquityAnalystApplicationService(
        resolver=MarketAssetResolverAdapter(),
        cache=SqliteAnalystCacheAdapter(),
        provider=YFinanceAnalystProviderAdapter(
            calendar_fetcher=wiring().get_asset_calendar,
            earnings_fetcher=wiring().fetch_earnings_dates,
        ),
    )


def get_equity_query_service() -> EquityResearchQueryService:
    """Compose the read-only Equity Vault query service."""
    return EquityResearchQueryService(query_port=EquityVaultQueryAdapter())


def get_second_source_service():
    """Compares the figures behind the analyses with the SEC's, once a week for each stock."""
    from application.equity.second_source_service import SecondSourceService
    from tools.market.adapters.second_source_adapter import ComparedDaysFile, figures_in_use
    from tools.market.adapters.yearly_accounts_adapter import YearlyAccounts

    return SecondSourceService(
        portfolios=wiring().get_portfolio_service(),
        analyses=wiring().get_equity_query_service().list_latest,
        in_use=figures_in_use,
        filed=YearlyAccounts().filed,
        days=ComparedDaysFile(Path(__file__).resolve().parents[2] / "data" / "second_source.json"),
    )


def get_asset_resolver() -> MarketAssetResolverAdapter:
    """Provide the market asset resolver through an outbound port."""
    return MarketAssetResolverAdapter()


def get_equity_valuation_service() -> EquityValuationApplicationService:
    """Compose the valuation application service and its ledger/sidecar ports."""
    return EquityValuationApplicationService(
        ledger=SqliteValuationLedgerAdapter(),
        sidecar=EquitySidecarValuationAdapter(),
    )


def get_equity_insider_service() -> EquityInsiderApplicationService:
    """Compose the insider application service and its ledger/sync ports."""
    return EquityInsiderApplicationService(
        ledger=SqliteInsiderLedgerAdapter(),
        sync=SqliteInsiderSyncAdapter(provider=YFinanceInsiderHistoryAdapter()),
    )


def get_earnings_call_service() -> EarningsCallApplicationService:
    """Compose the earnings call application service with driven adapters."""
    kanban_service = wiring().get_kanban_service()
    return build_earnings_call_service(
        llm_port=LlmEarningsCallSummarizerAdapter(),
        writer_port=ObsidianEarningsCallAdapter(
            vault_path=wiring()._get_vault_path(),
            note_writer=build_knowledge_note_writer(vault_paths=VaultPaths(wiring()._get_vault_path())),
        ),
        workflow_port=SqliteEarningsCallWorkflowAdapter(),
        kanban_port=KanbanEarningsCallAdapter(kanban_service=kanban_service),
    )


def get_promise_service():
    """Compose the Promise Check application service with extractor and scraper/vault adapters."""
    from application.earnings_call.promise_service import PromiseApplicationService
    from tools.market.adapters.promise_extractor_adapter import PromiseExtractorAdapter
    from tools.market.adapters.transcript_vault_adapter import (
        StockAnalysisTranscriptScraperAdapter,
        ObsidianTranscriptVaultAdapter,
        YFinanceFiscalCalendarAdapter,
    )
    return PromiseApplicationService(
        extractor_port=PromiseExtractorAdapter(),
        scraper_port=StockAnalysisTranscriptScraperAdapter(),
        vault_port=ObsidianTranscriptVaultAdapter(),
        fiscal_calendar_port=YFinanceFiscalCalendarAdapter(),
    )


def get_screener_follow_up_service() -> ScreenerFollowUpService:
    """Portfolio fit, filed accounts and watchlist changes for stocks of the screener."""
    from tools.portfolio.adapters.markdown.watchlist_adapter import MarkdownWatchlistAdapter

    return ScreenerFollowUpService(
        screener=wiring().get_equity_screener_service(),
        portfolios=wiring().get_portfolio_opportunity_service(),
        watchlists=MarkdownWatchlistAdapter(),
        accounts=build_default_financials_service(),
    )


def get_event_study_service():
    """Dependency provider for EventStudyApplicationService."""
    from application.equity.event_study_service import EventStudyApplicationService
    return EventStudyApplicationService(ohlcv_service=wiring()._OHLCV_SERVICE)


def get_position_review_service():
    """Dependency provider for PositionReviewApplicationService."""
    from application.equity.position_review_service import PositionReviewApplicationService
    from tools.market.adapters.position_review_adapter import YFinancePositionReviewAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    from tools.portfolio.domain.calculations import active_trade_rows

    def _trade_reader(portfolio_id: str) -> List[Dict[str, Any]]:
        return active_trade_rows(wiring().get_portfolio_service().repo.read_trade_log(portfolio_id))

    def _portfolio_reader(portfolio_id: str = "default", refresh_prices: bool = False):
        if wiring()._EXPORT_READ_CACHE.get() is not None and not refresh_prices:
            return wiring().get_portfolio_service().get_structured_portfolio_state(
                portfolio_id=portfolio_id, refresh_prices=False
            )
        return get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=refresh_prices
        )

    return PositionReviewApplicationService(
        ohlcv_service=wiring()._OHLCV_SERVICE,
        fundamentals_provider=YFinancePositionReviewAdapter(),
        portfolio_reader=_portfolio_reader,
        thesis_provider=wiring().get_thesis_service(),
        trade_reader=_trade_reader,
    )


@lru_cache(maxsize=1)
def get_estimate_ledger_service():
    """Dependency provider for EstimateLedgerApplicationService (Chapter 2 & 5)."""
    from application.equity.estimate_service import EstimateLedgerApplicationService
    from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
    return EstimateLedgerApplicationService(ledger_repository=SqliteInstitutionalLedgerRepositoryAdapter())
