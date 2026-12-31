"""FastAPI Application Dependencies & Composition Provider."""
import contextvars
from functools import lru_cache
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import Depends, Request
from core.logger import get_logger
from core.portfolio.security_identity import bare_symbol, resolve_market
from core.portfolio.stock_cap import StockCap

logger = get_logger(__name__)

from tools.portfolio.bootstrap import (
    PortfolioDependencies,
    PortfolioApplication,
    build_default_portfolio_dependencies,
    build_portfolio_application,
    build_legacy_portfolio_service,
)
from tools.portfolio.service import PortfolioService
from tools.portfolio.services.yearly_report_service import YearlyReportService
from application.jobs.service import JobApplicationService
from application.kanban.service import KanbanApplicationService
from application.notebooklm.service import (
    NotebookLMApplicationService,
    NotebookLMPreflightError,
    NOTEBOOKLM_SOURCES_DIR,
)
from application.notebooklm.bootstrap import build_notebooklm_service
from application.earnings_call.service import EarningsCallApplicationService
from application.earnings_call.bootstrap import build_earnings_call_service
from tools.content.earnings_call.adapters.llm_adapter import LlmEarningsCallSummarizerAdapter
from tools.content.earnings_call.adapters.obsidian_adapter import ObsidianEarningsCallAdapter
from tools.content.earnings_call.adapters.kanban_adapter import KanbanEarningsCallAdapter
from tools.market.ohlcv.bootstrap import build_ohlcv_service
from tools.market.ohlcv.application.query_service import OHLCVQueryService
from tools.market.financials.service import FinancialsService
from tools.market.financials.bootstrap import build_default_financials_service
from api.db.adapters import (
    SqliteJobRepositoryAdapter,
    SqliteKanbanRepositoryAdapter,
    SqliteNotebookLMJobRepositoryAdapter,
    SqliteNotebookLMCardRepositoryAdapter,
    SqliteAnalystCacheAdapter,
    SqliteValuationLedgerAdapter,
    SqliteInsiderLedgerAdapter,
    SqliteInsiderSyncAdapter,
    SqliteEarningsCallWorkflowAdapter,
)
from application.equity.service import (
    EquityAnalystApplicationService,
    EquityFinancialsApplicationService,
    EquityInsiderApplicationService,
    EquityValuationApplicationService,
)
from application.equity.company_profile_service import CompanyProfileService
from application.equity.query_service import EquityResearchQueryService
from application.arena.ai_round import AiRound
from application.arena.notices import StartReminder
from application.arena.service import ArenaService
from application.arena.stock_list import ScreenerStockList
from application.equity.screener_follow_up import ScreenerFollowUpService
from application.equity.screener_service import EquityScreenerService
from application.equity.stock_buzz_service import StockBuzzService
from application.macro.economic_calendar_service import EconomicCalendarService
from application.macro.service import MacroApplicationService, PortfolioCalendarApplicationService
from application.macro.sector_rotation_service import SectorRotationApplicationService
from application.macro.card_service import NewsFunnelCardApplicationService
from api.db.legacy_adapter import LegacyNewsFunnelCardAdapter, NewsFunnelPromptAdapter
from application.notebooklm.ports import NotebookLMDispatchPort, NotebookLMBinaryPort
from tools.content.notebooklm.adapters.filesystem import (
    FilesystemManifestAdapter,
    FilesystemSourceCatalogAdapter,
)
from tools.content.notebooklm.adapter import check_binary_available
from tools.archivist import core as archivist_core
from application.knowledge.write_service import KnowledgeWriteService
from tools.archivist.vault_paths import VaultPaths
from tools.archivist.composition import build_knowledge_note_writer, build_knowledge_write_port
from tools.market.calendar import get_asset_calendar
from tools.market.earnings import fetch_earnings_dates
from tools.market.adapters.equity_research import (
    MarketAssetResolverAdapter,
    YFinanceAnalystProviderAdapter,
    EquitySidecarValuationAdapter,
)
from tools.market.adapters.insider_provider import YFinanceInsiderHistoryAdapter
from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
from tools.macro.adapters.economic_calendar_adapter import JsonEconomicReleaseStore, official_sources
from tools.macro.adapters.market_calendar_adapter import (
    MarketAssetResolverAdapter as MacroMarketAssetResolverAdapter,
    MarketCalendarAdapter,
)
from tools.macro.sector_rotation.bootstrap import get_sector_rotation_service
from tools.macro.adapters.news_funnel_store_adapter import NewsFunnelStoreAdapter
from tools.macro.adapters.strategy_vault_adapter import IndicatorSeriesAdapter, StrategyVaultAdapter

# What was moved to its own file keeps its name here: everybody, the tests too, asks this module for it.
from api.composition.advisory_snapshot import (  # noqa: F401
    _compute_offline_look_through_summary,
    _read_holding_advisory_for_ticker,
    _read_offline_portfolio_advisory,
)
from api.composition.insider_snapshot import (  # noqa: F401
    _read_insider_db_summary_snapshot,
)
from api.composition.investor_readers import (  # noqa: F401
    _bucket_policy_reader,
    _confirmed_axis_reader,
    _financial_context_reader,
    _floatify,
    _goals_reader,
    _investor_essence_reader,
    _portfolio_state_reader,
    _read_investor_essence_bundle,
    _read_portfolio_overview_for_export,
)
from api.composition.macro_observables import (  # noqa: F401
    _read_live_macro_observables,
    _warm_macro_observables_cache,
)
from api.composition.notebooklm_exports import (  # noqa: F401
    build_equity_notebooklm_export_service,
    build_macro_notebooklm_export_service,
    build_pvd_notebooklm_export_service,
)
from api.composition.price_cache_readers import (  # noqa: F401
    _read_cached_ohlcv_snapshot,
    _read_offline_cached_financials,
)
from api.composition.snapshot_readers import (  # noqa: F401
    _equity_ticker_candidates,
    _match_ticker_symbol,
    _read_active_thesis_snapshot,
    _read_analyst_context_snapshot,
    _read_daily_digest_snapshot,
    _read_equity_position_review,
    _read_macro_dashboard_snapshot,
    _read_promise_scores_snapshot,
    _read_thesis_pending_exceptions,
    _read_watchlist_item_for_ticker,
    _read_watchlist_items,
    _read_weekly_digest_snapshot,
    _resolve_candidate_symbols,
    _unwrap_digest_response,
)

# Compatibility seam for legacy tests/importers that patch the composition
# root's vault path.  Production code resolves adapters here; routers and
# application services never import this symbol.
VAULT_PATH = archivist_core.VAULT_PATH
_INITIAL_VAULT_PATH = VAULT_PATH


def _get_vault_path() -> Path:
    """Resolve the injectable vault path while honoring legacy patch seams.

    New callers can patch the archivist core path; older tests/importers patch
    ``api.dependencies.VAULT_PATH``.  Both remain composition-root concerns
    and neither leaks into the application layer.
    """
    if VAULT_PATH != _INITIAL_VAULT_PATH:
        return Path(VAULT_PATH)
    return Path(archivist_core.VAULT_PATH)


def get_knowledge_write_service() -> KnowledgeWriteService:
    """Compose the local durable write broker for multi-app callers."""
    vault_paths = VaultPaths(_get_vault_path())
    return KnowledgeWriteService(build_knowledge_write_port(vault_paths=vault_paths))


def get_knowledge_query_service():
    """Compose KnowledgeQueryService backed by the Vault note catalog and link resolver."""
    from application.knowledge.query_service import KnowledgeQueryService
    from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter
    from tools.archivist.catalog_runtime import resolve_catalog_path
    from tools.archivist.link_resolver import VaultLinkResolver

    vault_root = _get_vault_path()
    try:
        resolve_catalog_path(vault_root, require_exists=True)
        read_only = True
    except FileNotFoundError:
        read_only = False
    catalog = SqliteNoteCatalogAdapter(vault_root=vault_root, read_only=read_only)
    resolver = VaultLinkResolver(catalog=catalog, vault_root=vault_root)
    return KnowledgeQueryService(catalog=catalog, link_resolver=resolver)

# Process-scoped query service: the cache is application state, not a new
# object per request.  Tests can clear ``_OHLCV_SERVICE._cache`` directly.
_OHLCV_SERVICE = build_ohlcv_service()


# Per-capture memo cache scoped cleanly to an active export snapshot via ContextVar.
_EXPORT_READ_CACHE: contextvars.ContextVar[Optional[Dict[Any, Any]]] = contextvars.ContextVar(
    "export_read_cache", default=None
)


class _ScopedReadCachingPortfolioProxy:
    """Memoizes read-only PortfolioService calls within one active export capture."""

    def __init__(self, inner: PortfolioService, cache: Dict[Any, Any]) -> None:
        self._inner = inner
        self._cache = cache

    def get_structured_portfolio_state(
        self, portfolio_id: str = "default", refresh_prices: bool = False
    ) -> Any:
        key = ("pf_state", portfolio_id, bool(refresh_prices))
        if key not in self._cache:
            self._cache[key] = self._inner.get_structured_portfolio_state(
                portfolio_id=portfolio_id, refresh_prices=refresh_prices
            )
        return self._cache[key]

    def get_structured_goals(self, portfolio_id: str = "default") -> Any:
        key = ("pf_goals", portfolio_id)
        if key not in self._cache:
            self._cache[key] = self._inner.get_structured_goals(portfolio_id=portfolio_id)
        return self._cache[key]

    def get_structured_watchlist(self, portfolio_id: str = "default") -> Any:
        key = ("pf_watchlist", portfolio_id)
        if key not in self._cache:
            self._cache[key] = self._inner.get_structured_watchlist(portfolio_id=portfolio_id)
        return self._cache[key]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def get_portfolio_service() -> PortfolioService:
    """Dependency provider for unified PortfolioService facade."""
    # Construct concrete adapters in the composition root and inject them into
    # the compatibility facade.  This keeps the production path explicit;
    # ``PortfolioService()`` remains available only for legacy callers.
    deps = build_default_portfolio_dependencies()
    svc = build_legacy_portfolio_service(deps)
    export_cache = _EXPORT_READ_CACHE.get()
    if export_cache is not None:
        return _ScopedReadCachingPortfolioProxy(svc, export_cache)  # type: ignore[return-value]
    return svc


def get_net_worth_service():
    """Adds up every portfolio as saved."""
    from api.db.adapters import SqliteNetWorthItemsAdapter
    from application.net_worth.service import NetWorthService
    from tools.portfolio.adapters.gold_buyback_adapter import GoldTradersBuyback

    return NetWorthService(portfolios=get_portfolio_service(), items=SqliteNetWorthItemsAdapter(), gold=GoldTradersBuyback())


def get_portfolio_application() -> PortfolioApplication:
    """Dependency provider for granular PortfolioApplication aggregate."""
    return build_portfolio_application()


@lru_cache(maxsize=1)
def get_yearly_report_service() -> YearlyReportService:
    """One per process, so page views and the morning run share a build."""
    from tools.portfolio.adapters.price_history_adapter import PriceHistoryAdapter
    from tools.portfolio.adapters.yearly_report_store_adapter import YearlyReportStoreAdapter

    deps = build_default_portfolio_dependencies()
    return YearlyReportService(
        repo=deps.repo,
        snapshots=deps.perf_repo,
        prices=PriceHistoryAdapter(deps.thai_fund_adapter),
        store=YearlyReportStoreAdapter(Path(__file__).resolve().parents[1] / "data" / "portfolio_yearly"),
    )


def get_pvd_sync_service():
    """Compose the PVD use case with the portfolio transaction source and shared staging store."""
    from tools.archivist.vault_paths import VaultPaths
    from tools.portfolio.adapters.bblam_pvd.bblam_pvd_pdf_parser_adapter import BblamPvdPdfParserAdapter
    from tools.portfolio.adapters.bblam_pvd.local_filesystem_pvd_archive_adapter import LocalFilesystemPvdArchiveAdapter
    from tools.portfolio.services.pvd_sync_service import PvdSyncService

    deps = build_default_portfolio_dependencies()
    return PvdSyncService(
        repo=deps.repo,
        parser=BblamPvdPdfParserAdapter(),
        archive=LocalFilesystemPvdArchiveAdapter(VaultPaths(_get_vault_path())),
        staging=deps.staging,
    )


def get_job_service() -> JobApplicationService:
    """Dependency provider for JobApplicationService."""
    return JobApplicationService(repo=SqliteJobRepositoryAdapter())


def get_kanban_service() -> KanbanApplicationService:
    """Dependency provider for KanbanApplicationService."""
    return KanbanApplicationService(repo=SqliteKanbanRepositoryAdapter())


class _JobQueueDispatchAdapter(NotebookLMDispatchPort):
    def __init__(self, queue) -> None:
        self._queue = queue

    def dispatch(
        self,
        instruction: str,
        card_id: Optional[str] = None,
        flow: str = "notebooklm",
        scope: str = "both",
    ) -> str:
        if self._queue is None:
            raise RuntimeError("NotebookLM job queue is not running")
        return self._queue.dispatch(instruction, card_id, flow=flow, scope=scope)


class _NotebookLMBinaryAdapter(NotebookLMBinaryPort):
    def __init__(self, checker) -> None:
        self._checker = checker

    def check_available(self) -> None:
        try:
            self._checker()
        except Exception as exc:
            # Translate the concrete CLI adapter's exception into an
            # application-owned error before it crosses the port boundary.
            raise NotebookLMPreflightError(str(exc)) from exc


def get_notebooklm_service(request: Request) -> NotebookLMApplicationService:
    """Dependency provider for NotebookLMApplicationService."""
    return build_notebooklm_service(
        repo=SqliteNotebookLMJobRepositoryAdapter(),
        source_catalog=FilesystemSourceCatalogAdapter(NOTEBOOKLM_SOURCES_DIR),
        manifest_port=FilesystemManifestAdapter(),
        card_repo=SqliteNotebookLMCardRepositoryAdapter(),
        dispatcher=_JobQueueDispatchAdapter(getattr(request.app.state, "notebooklm_job_queue", None)),
        binary=_NotebookLMBinaryAdapter(check_binary_available),
    )


def get_macro_notebooklm_export_service(
    request: Request,
) -> "MacroNotebookLMExportService":
    """Dependency provider for MacroNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return build_macro_notebooklm_export_service(queue=queue)


def get_equity_notebooklm_export_service(
    request: Request,
) -> "EquityNotebookLMExportService":
    """Dependency provider for EquityNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return build_equity_notebooklm_export_service(queue=queue)


def get_ohlcv_service() -> OHLCVQueryService:
    """Dependency provider for the canonical OHLCV query service."""
    return _OHLCV_SERVICE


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
        source=CompanyProfileSource(get_company_info, get_revenue_parts().reports, YearlyAccounts().of),
        # Can be fetched again, so backups skip it
        store=FileCompanyProfileStore(Path(__file__).resolve().parents[1] / "data" / "cache" / "company_profiles"),
        clock=lambda: datetime.now(timezone.utc),
        sector_rank=lambda symbol: get_equity_screener_service().sector_rank(symbol),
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

    data = Path(__file__).resolve().parents[1] / "data"
    cache = data / "cache" / "screener"  # can be fetched again, so backups skip it
    return EquityScreenerService(
        market=YahooScreenerAdapter(),
        sec_accounts=SecFramesAdapter(cache / "sec_frames"),
        other_accounts=YahooAnnualAccountsAdapter(cache / "yahoo_accounts.json"),
        dividend_history=YahooDividendAdapter(cache / "yahoo_dividends.json"),
        exchange_rates=YahooExchangeRateAdapter(),
        store=FileScreenerSnapshotStore(data / "screener"),
    )


def get_arena_service() -> ArenaService:
    """The simulated stock league, for the web page and for its background job."""
    from datetime import datetime, timezone
    from uuid import uuid4

    from api.config import arena_enabled
    from api.db.adapters import SqliteArenaStoreAdapter
    from tools.arena.adapters.economy_refresh import refresh_economy
    from tools.arena.adapters.llm_contestant_adapter import LlmContestants
    from tools.desktop_notice import show_desktop_notice
    from tools.arena.adapters.price_adapter import YahooArenaPrices
    from tools.arena.adapters.research_adapter import ArenaResearch
    from tools.market.terminal_v2.adapters.rss_news_adapter import RssNewsDiscoveryAdapter

    def plain(found: Any) -> Any:
        return found.model_dump(mode="json") if hasattr(found, "model_dump") else found

    store = SqliteArenaStoreAdapter()
    research = ArenaResearch(
        report=lambda: plain(get_macro_service().dashboard()),
        rotation=lambda: plain(get_sector_rotation_service().latest(timeframe="weekly", tail=1)),
        calendar=lambda: plain(get_economic_calendar_service().get_calendar()),
        refresh=refresh_economy,
        headlines=RssNewsDiscoveryAdapter().company_news,
        after_reports=lambda symbol: get_event_study_service().run_event_study(symbol, "earnings", horizons=[5]),
        talked_about=lambda: get_stock_buzz_service().current()["stocks"],
        revenue=get_revenue_parts().of,
    )
    return ArenaService(
        store=store,
        prices=YahooArenaPrices(),
        stock_list=ScreenerStockList(get_equity_screener_service()),
        research=research,
        ai=AiRound(store, research, LlmContestants(), lambda: datetime.now(timezone.utc), lambda: uuid4().hex),
        notify=show_desktop_notice,
        enabled=arena_enabled(),
    )


def make_arena_start_reminder() -> StartReminder:
    from datetime import datetime, timezone

    from api.db.adapters import SqliteArenaStoreAdapter
    from tools.desktop_notice import show_desktop_notice

    return StartReminder(SqliteArenaStoreAdapter(), show_desktop_notice, lambda: datetime.now(timezone.utc))


@lru_cache(maxsize=1)
def get_stock_buzz_service() -> StockBuzzService:
    """One per process, so page views share the hourly answer."""
    from tools.market.adapters.stock_buzz_adapter import StockBuzzAdapter

    return StockBuzzService(source=StockBuzzAdapter(), screener=get_equity_screener_service())


def get_equity_analyst_service() -> EquityAnalystApplicationService:
    """Compose the analyst application service and its outbound adapters."""
    return EquityAnalystApplicationService(
        resolver=MarketAssetResolverAdapter(),
        cache=SqliteAnalystCacheAdapter(),
        provider=YFinanceAnalystProviderAdapter(
            calendar_fetcher=get_asset_calendar,
            earnings_fetcher=fetch_earnings_dates,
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
        portfolios=get_portfolio_service(),
        analyses=get_equity_query_service().list_latest,
        in_use=figures_in_use,
        filed=YearlyAccounts().filed,
        days=ComparedDaysFile(Path(__file__).resolve().parents[1] / "data" / "second_source.json"),
    )


def get_asset_resolver() -> MarketAssetResolverAdapter:
    """Provide the market asset resolver through an outbound port."""
    return MarketAssetResolverAdapter()


def get_macro_service() -> MacroApplicationService:
    """Compose Macro read-model ports at the application boundary."""
    strategy = StrategyVaultAdapter(vault_path=_get_vault_path())
    card_service = NewsFunnelCardApplicationService(
        storage=LegacyNewsFunnelCardAdapter(),
        prompt=NewsFunnelPromptAdapter(),
    )
    return MacroApplicationService(
        strategy=strategy,
        indicators=IndicatorSeriesAdapter(strategy),
        news_funnel=NewsFunnelStoreAdapter(card_sync=card_service.upsert),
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
        portfolio=_PortfolioReadAdapter(get_portfolio_service()),
        resolver=MacroMarketAssetResolverAdapter(),
        calendar=MarketCalendarAdapter(),
    )


@lru_cache(maxsize=1)
def get_economic_calendar_service() -> EconomicCalendarService:
    """One instance, so that requests share the daily reading and its failures."""
    return EconomicCalendarService(sources=official_sources(), store=JsonEconomicReleaseStore())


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
    kanban_service = get_kanban_service()
    return build_earnings_call_service(
        llm_port=LlmEarningsCallSummarizerAdapter(),
        writer_port=ObsidianEarningsCallAdapter(
            vault_path=_get_vault_path(),
            note_writer=build_knowledge_note_writer(vault_paths=VaultPaths(_get_vault_path())),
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


def get_investor_uow_factory():
    """Dependency provider for Investor Essence SQLite UoW Factory."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    return SqliteInvestorRuntimeUowFactory()


def get_interview_service():
    """Dependency provider for InterviewService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.investor_essence import InterviewService
    from tools.investor_essence.adapters.llm_adapter import LlmInvestorEssenceAdapter
    from tools.investor_essence.adapters.system_adapter import SystemClockAdapter, UuidGeneratorAdapter

    return InterviewService(
        uow_factory=SqliteInvestorRuntimeUowFactory(),
        generator=LlmInvestorEssenceAdapter(),
        clock=SystemClockAdapter(),
        id_gen=UuidGeneratorAdapter(),
    )


def get_claim_review_service():
    """Dependency provider for ClaimReviewService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.investor_essence import ClaimReviewService
    from tools.investor_essence.adapters.llm_adapter import LlmInvestorEssenceAdapter
    from tools.investor_essence.adapters.system_adapter import SystemClockAdapter, UuidGeneratorAdapter

    adapter = LlmInvestorEssenceAdapter()
    return ClaimReviewService(
        uow_factory=SqliteInvestorRuntimeUowFactory(),
        essence_generator=adapter,
        interview_generator=adapter,
        clock=SystemClockAdapter(),
        id_gen=UuidGeneratorAdapter(),
    )


def get_confirmation_service():
    """Dependency provider for ConfirmationService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.investor_essence import ConfirmationService
    from tools.investor_essence.adapters.knowledge_publication_adapter import KnowledgePublicationAdapter
    from tools.investor_essence.adapters.system_adapter import SystemClockAdapter, UuidGeneratorAdapter

    knowledge_write_port = None
    try:
        knowledge_write_port = build_knowledge_write_port(vault_paths=VaultPaths(_get_vault_path()))
    except Exception:
        pass

    return ConfirmationService(
        uow_factory=SqliteInvestorRuntimeUowFactory(),
        clock=SystemClockAdapter(),
        id_gen=UuidGeneratorAdapter(),
        knowledge_write=knowledge_write_port,
        knowledge_publisher=KnowledgePublicationAdapter(knowledge_write_port) if knowledge_write_port is not None else None,
    )


def get_financial_context_service():
    """Dependency provider for FinancialContextService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.investor_essence import FinancialContextService
    from tools.investor_essence.adapters.portfolio_planning_adapter import PortfolioPlanningAdapter
    from tools.investor_essence.adapters.system_adapter import SystemClockAdapter, UuidGeneratorAdapter

    return FinancialContextService(
        uow_factory=SqliteInvestorRuntimeUowFactory(),
        clock=SystemClockAdapter(),
        id_gen=UuidGeneratorAdapter(),
        portfolio_port=PortfolioPlanningAdapter(),
    )


def get_investment_axis_service():
    """Dependency provider for InvestmentAxisService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.investor_essence import InvestmentAxisService
    from tools.investor_essence.adapters.knowledge_publication_adapter import KnowledgePublicationAdapter
    from tools.investor_essence.adapters.llm_adapter import LlmInvestorEssenceAdapter
    from tools.investor_essence.adapters.portfolio_planning_adapter import PortfolioPlanningAdapter
    from tools.investor_essence.adapters.system_adapter import SystemClockAdapter, UuidGeneratorAdapter

    knowledge_write_port = None
    try:
        knowledge_write_port = build_knowledge_write_port(vault_paths=VaultPaths(_get_vault_path()))
    except Exception:
        pass

    return InvestmentAxisService(
        uow_factory=SqliteInvestorRuntimeUowFactory(),
        axis_generator=LlmInvestorEssenceAdapter(),
        clock=SystemClockAdapter(),
        id_gen=UuidGeneratorAdapter(),
        knowledge_write=knowledge_write_port,
        portfolio_planning=PortfolioPlanningAdapter(),
        knowledge_publisher=KnowledgePublicationAdapter(knowledge_write_port) if knowledge_write_port is not None else None,
    )


def get_bucket_planning_service():
    """Dependency provider for BucketPlanningService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.investor_essence import BucketPlanningService
    from tools.investor_essence.adapters.llm_adapter import LlmInvestorEssenceAdapter
    from tools.investor_essence.adapters.portfolio_planning_adapter import PortfolioPlanningAdapter
    from tools.investor_essence.adapters.system_adapter import SystemClockAdapter, UuidGeneratorAdapter

    return BucketPlanningService(
        uow_factory=SqliteInvestorRuntimeUowFactory(),
        bucket_generator=LlmInvestorEssenceAdapter(),
        portfolio_port=PortfolioPlanningAdapter(),
        clock=SystemClockAdapter(),
        id_gen=UuidGeneratorAdapter(),
    )


_FUND_LOOK_THROUGH_CACHE_KEY: Optional[tuple[str, str]] = None
_FUND_LOOK_THROUGH_SERVICE = None
_FUND_PERFORMANCE_CACHE_KEY: Optional[tuple[str, str]] = None
_FUND_PERFORMANCE_SERVICE = None


def get_fund_look_through_service():
    """Dependency provider for FundLookThroughService (cached singleton per vault/cache dir)."""
    global _FUND_LOOK_THROUGH_SERVICE, _FUND_LOOK_THROUGH_CACHE_KEY
    current_key = (str(_get_vault_path()), os.environ.get("FINNOMENA_CACHE_DIR", ""))
    if _FUND_LOOK_THROUGH_SERVICE is None or _FUND_LOOK_THROUGH_CACHE_KEY != current_key:
        from application.portfolio.fund_look_through_service import FundLookThroughService
        from tools.portfolio.adapters.advisory_vault_adapter import PortfolioStateAdapter

        _FUND_LOOK_THROUGH_SERVICE = FundLookThroughService(
            portfolio_reader=PortfolioStateAdapter(),
            fund_port=_get_pvd_finnomena_adapter(),
            policy_reader=_build_confirmed_policy_reader(),
        )
        _FUND_LOOK_THROUGH_CACHE_KEY = current_key
    return _FUND_LOOK_THROUGH_SERVICE


def get_fund_performance_service():
    """Dependency provider for FundPerformanceService (cached singleton per vault/cache dir)."""
    global _FUND_PERFORMANCE_SERVICE, _FUND_PERFORMANCE_CACHE_KEY
    current_key = (str(_get_vault_path()), os.environ.get("FINNOMENA_CACHE_DIR", ""))
    if _FUND_PERFORMANCE_SERVICE is None or _FUND_PERFORMANCE_CACHE_KEY != current_key:
        from application.portfolio.fund_performance_service import FundPerformanceService
        from tools.portfolio.adapters.advisory_vault_adapter import PortfolioStateAdapter
        from tools.portfolio.adapters.thai_fund.benchmark_history_adapter import (
            YFinanceBenchmarkHistoryAdapter,
        )

        _FUND_PERFORMANCE_SERVICE = FundPerformanceService(
            portfolio_reader=PortfolioStateAdapter(),
            fund_port=_get_pvd_finnomena_adapter(),
            benchmark_port=YFinanceBenchmarkHistoryAdapter(),
        )
        _FUND_PERFORMANCE_CACHE_KEY = current_key
    return _FUND_PERFORMANCE_SERVICE


def get_portfolio_advisory_service():
    """Dependency provider for PortfolioAdvisoryService."""
    from application.portfolio.advisory_service import PortfolioAdvisoryService
    from tools.portfolio.adapters.advisory_vault_adapter import (
        AdvisorySynthesizerAdapter,
        AdvisoryVaultAdapter,
        EquitySidecarAdapter,
        MacroContextAdapter,
        PortfolioStateAdapter,
    )

    from tools.portfolio.adapters.portfolio_action_adapter import DefaultPortfolioActionEngineAdapter

    vault_path = _get_vault_path()
    return PortfolioAdvisoryService(
        portfolio_reader=PortfolioStateAdapter(),
        macro_reader=MacroContextAdapter(vault_path=vault_path),
        sidecar_reader=EquitySidecarAdapter(vault_path=vault_path),
        vault_port=AdvisoryVaultAdapter(vault_path=vault_path),
        synthesizer_port=AdvisorySynthesizerAdapter(),
        look_through_service=get_fund_look_through_service(),
        action_engine=DefaultPortfolioActionEngineAdapter(),
        fund_performance_service=get_fund_performance_service(),
        policy_reader=_build_confirmed_policy_reader(),
    )


class ConfirmedPolicyAdapter:
    """Adapter reading confirmed axis and applied bucket policy from SQLite runtime UoW."""
    def __init__(self, uow_factory: Optional[Any] = None) -> None:
        self._uow_factory = uow_factory

    def get_confirmed_investment_axis(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        try:
            return self.read_investment_axis(portfolio_id)
        except Exception as exc:
            logger.warning("Could not read the investor's confirmed rules for %s: %s", portfolio_id, exc)
            return None

    def read_investment_axis(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        """The confirmed rules, or None when there are none. Raises when they cannot be read."""
        if not self._uow_factory:
            return None
        with self._uow_factory.open() as uow:
            return uow.planning.get_confirmed_snapshot(
                f"portfolio:{portfolio_id}", "investment_axis"
            ) or uow.planning.get_confirmed_snapshot("workspace", "investment_axis")

    def get_applied_bucket_policy(self, portfolio_id: str = "default") -> List[Dict[str, Any]]:
        if self._uow_factory:
            try:
                if buckets := self._confirmed_buckets(portfolio_id):
                    return buckets
            except Exception as exc:
                logger.warning("Could not read the confirmed bucket policy for %s: %s", portfolio_id, exc)
        try:
            if buckets := self._portfolio_buckets(portfolio_id):
                return buckets
        except Exception as exc:
            logger.warning("Could not read the portfolio's bucket targets for %s: %s", portfolio_id, exc)
        return [
            {"id": "core", "name": "Core Compounder", "target_pct": 50},
            {"id": "growth", "name": "Growth & Speculative", "target_pct": 30},
            {"id": "income", "name": "Income & Dividend", "target_pct": 20},
        ]

    def read_bucket_policy(self, portfolio_id: str = "default") -> List[Dict[str, Any]]:
        """The investor's own buckets, empty when none are set. Raises when they cannot be read."""
        return self._confirmed_buckets(portfolio_id) or self._portfolio_buckets(portfolio_id)

    def _confirmed_buckets(self, portfolio_id: str) -> List[Dict[str, Any]]:
        if not self._uow_factory:
            return []
        with self._uow_factory.open() as uow:
            snap = uow.planning.get_confirmed_snapshot(f"portfolio:{portfolio_id}", "bucket_policy") or {}
        return snap.get("buckets") or snap.get("purpose_buckets") or []

    @staticmethod
    def _portfolio_buckets(portfolio_id: str) -> List[Dict[str, Any]]:
        from tools.portfolio.core import get_structured_portfolio_state

        state = get_structured_portfolio_state(portfolio_id=portfolio_id, refresh_prices=False)
        for policy in (getattr(state, "accepted_policy_snapshot", None), getattr(state, "allocation_policy", None)):
            if isinstance(policy, dict) and (buckets := policy.get("purpose_buckets") or policy.get("buckets")):
                return buckets
        return [
            {"id": t.bucket_id, "name": t.name, "target_pct": float(t.target_percent)}
            for t in getattr(state, "allocation_targets", None) or []
        ]


def _build_confirmed_policy_reader() -> ConfirmedPolicyAdapter:
    """Reader of the investor's confirmed rules; it reports no rules when the runtime database cannot open."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

    try:
        return ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory())
    except Exception:
        return ConfirmedPolicyAdapter()


def get_single_stock_cap(portfolio_id: str = "default") -> StockCap:
    """The most the portfolio may hold in one stock, read from the confirmed rules now in force."""
    from application.portfolio.opportunity_ports import read_stock_cap

    return read_stock_cap(_build_confirmed_policy_reader(), portfolio_id)


def get_screener_follow_up_service() -> ScreenerFollowUpService:
    """Portfolio fit, filed accounts and watchlist changes for stocks of the screener."""
    from tools.portfolio.adapters.markdown.watchlist_adapter import MarkdownWatchlistAdapter

    return ScreenerFollowUpService(
        screener=get_equity_screener_service(),
        portfolios=get_portfolio_opportunity_service(),
        watchlists=MarkdownWatchlistAdapter(),
        accounts=build_default_financials_service(),
    )


_PORTFOLIO_OPPORTUNITY_CACHE_KEY: Optional[tuple[str, str]] = None
_PORTFOLIO_OPPORTUNITY_SERVICE = None


def get_portfolio_opportunity_service():
    """Dependency provider for PortfolioOpportunityService (cached singleton per vault/cache dir)."""
    global _PORTFOLIO_OPPORTUNITY_SERVICE, _PORTFOLIO_OPPORTUNITY_CACHE_KEY
    vault_path = _get_vault_path()
    current_key = (str(vault_path), os.environ.get("FINNOMENA_CACHE_DIR", ""))
    if _PORTFOLIO_OPPORTUNITY_SERVICE is None or _PORTFOLIO_OPPORTUNITY_CACHE_KEY != current_key:
        from application.portfolio.opportunity_service import PortfolioOpportunityService
        from tools.portfolio.adapters.advisory_vault_adapter import (
            EquitySidecarAdapter,
            MacroContextAdapter,
            PortfolioStateAdapter,
        )
        from tools.portfolio.adapters.markdown.watchlist_adapter import MarkdownWatchlistAdapter
        from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter

        _PORTFOLIO_OPPORTUNITY_SERVICE = PortfolioOpportunityService(
            portfolio_reader=PortfolioStateAdapter(),
            fund_port=FinnomenaFundAdapter(),
            equity_reader=EquitySidecarAdapter(vault_path=vault_path),
            policy_reader=_build_confirmed_policy_reader(),
            macro_reader=MacroContextAdapter(vault_path=vault_path),
            watchlist_reader=MarkdownWatchlistAdapter(),
            look_through_service=get_fund_look_through_service(),
        )
        _PORTFOLIO_OPPORTUNITY_CACHE_KEY = current_key
    return _PORTFOLIO_OPPORTUNITY_SERVICE


_PVD_FINNOMENA_CACHE_KEY: Optional[str] = None
_PVD_FINNOMENA_ADAPTER: Optional[Any] = None


def _get_pvd_finnomena_adapter():
    """Return shared FinnomenaFundAdapter instance for PVD flows (reuses in-memory catalog & NAV cache)."""
    global _PVD_FINNOMENA_ADAPTER, _PVD_FINNOMENA_CACHE_KEY
    current_key = os.environ.get("FINNOMENA_CACHE_DIR", "")
    if _PVD_FINNOMENA_ADAPTER is None or _PVD_FINNOMENA_CACHE_KEY != current_key:
        from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter

        _PVD_FINNOMENA_ADAPTER = FinnomenaFundAdapter()
        _PVD_FINNOMENA_CACHE_KEY = current_key
    return _PVD_FINNOMENA_ADAPTER


def _build_pvd_sidecar_cache_adapter(vault_path: Path):
    """PVD AI sidecar cache lives in the vault-scoped runtime root, never in the Vault."""
    from tools.archivist.runtime_layout import runtime_layout
    from tools.portfolio.adapters.pvd_sidecar_cache_adapter import PvdSidecarRuntimeCacheAdapter

    return PvdSidecarRuntimeCacheAdapter(cache_dir=runtime_layout(vault_path).advisory_cache_root / "pvd")


def get_pvd_allocation_service():
    """Dependency provider for PvdAllocationService."""
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.portfolio.pvd_allocation_service import PvdAllocationService
    from tools.portfolio.adapters.advisory_vault_adapter import MacroContextAdapter
    from tools.portfolio.adapters.pvd_allocation_adapters import (
        PvdAiSignalAnalystAdapter,
        PvdMultiPortfolioReaderAdapter,
        PvdResearchIntelAdapter,
    )

    vault_path = _get_vault_path()
    uow_factory = None
    try:
        uow_factory = SqliteInvestorRuntimeUowFactory()
    except Exception:
        pass

    portfolio_svc = get_portfolio_service()

    class _PlanConfigPortAdapter:
        def get_plan_config(self, portfolio_id: str = "default"):
            return portfolio_svc.get_pvd_plan_config(portfolio_id=portfolio_id)

        def save_plan_config(self, config, portfolio_id: str = "default"):
            return portfolio_svc.save_pvd_plan_config(config=config, portfolio_id=portfolio_id)

        def seed_plan_config(self, portfolio_id: str = "default", preset="both", overwrite: bool = False):
            return portfolio_svc.seed_pvd_plan_config(
                portfolio_id=portfolio_id,
                preset=preset,
                overwrite=overwrite,
            )

    return PvdAllocationService(
        plan_config_port=_PlanConfigPortAdapter(),
        portfolio_reader=PvdMultiPortfolioReaderAdapter(portfolio_svc),
        fund_data_port=_get_pvd_finnomena_adapter(),
        macro_reader=MacroContextAdapter(vault_path=vault_path),
        axis_reader=ConfirmedPolicyAdapter(uow_factory=uow_factory),
        intel_reader=PvdResearchIntelAdapter(vault_path=vault_path),
        ai_analyst=PvdAiSignalAnalystAdapter(),
        sidecar_port=_build_pvd_sidecar_cache_adapter(vault_path),
    )


def get_pvd_notebooklm_export_service(
    request: Request,
) -> "PvdNotebookLMExportService":
    """Dependency provider for PvdNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return build_pvd_notebooklm_export_service(queue=queue)


def get_event_study_service():
    """Dependency provider for EventStudyApplicationService."""
    from application.equity.event_study_service import EventStudyApplicationService
    return EventStudyApplicationService(ohlcv_service=_OHLCV_SERVICE)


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
    vault_path = _get_vault_path()
    port_svc = get_portfolio_service()
    look_through_svc = get_fund_look_through_service()
    cal_svc = get_portfolio_calendar_service()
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


def get_thesis_service():
    """Dependency provider for ThesisApplicationService."""
    from application.thesis.thesis_service import ThesisApplicationService
    from tools.thesis.thesis_file_store import ThesisFileStore
    from api.db.adapters import SqliteEnteredFigureRepositoryAdapter, SqliteThesisExceptionRepositoryAdapter
    from tools.thesis.market_observation_adapter import VaultMarketObservationAdapter
    from tools.thesis.quarter_figure_adapter import QuarterFigureAdapter
    from decimal import Decimal
    from core.portfolio_advisory.guardrails import native_prices_by_symbol
    from tools.portfolio.core import get_structured_portfolio_state

    def _holding_prices() -> Dict[str, Decimal]:
        return native_prices_by_symbol(get_structured_portfolio_state(refresh_prices=False).holdings or [])

    return ThesisApplicationService(
        store=ThesisFileStore(),
        exception_store=SqliteThesisExceptionRepositoryAdapter(),
        market_observer=VaultMarketObservationAdapter(holding_prices=_holding_prices),
        quarter_figures=QuarterFigureAdapter(
            saved_statements=_read_offline_cached_financials,
            fetch_statements=lambda ticker, market: get_financials_service().get_financial_statements(ticker, market),
            entered=SqliteEnteredFigureRepositoryAdapter(),
        ),
        results_days=get_equity_analyst_service(),
    )


def get_thesis_synthesis_service():
    """Dependency provider for ThesisSynthesisApplicationService."""
    from core.equity_analytics.analysis_view import AnalysisView
    from application.thesis.thesis_synthesis_service import ThesisSynthesisApplicationService
    from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    from typing import Optional

    vault_path = _get_vault_path()
    sidecar_adapter = EquitySidecarAdapter(vault_path=vault_path)

    def _sidecar_reader(ticker: str) -> Optional[AnalysisView]:
        sidecars = sidecar_adapter.get_all_equity_sidecars()
        clean = ticker.strip().upper()
        return sidecars.get(clean) or sidecars.get(bare_symbol(clean))

    def _earnings_date_reader(ticker: str) -> Optional[str]:
        context = get_equity_analyst_service().get_context(ticker)
        # A saved answer can be older than the results; a day that has passed is not the next one.
        return context["next_earnings_date"] if context["days_to_earnings"] is not None else None

    return ThesisSynthesisApplicationService(
        thesis_service=get_thesis_service(),
        sidecar_reader=_sidecar_reader,
        earnings_date_reader=_earnings_date_reader,
        portfolio_reader=lambda portfolio_id="default", refresh_prices=False: get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=refresh_prices
        ),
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


def get_pm_review_service():
    """Dependency provider for PMReviewApplicationService (Chapters 6, 8, 9, 10)."""
    from application.manager.pm_review_service import PMReviewApplicationService
    from api.db.adapters import SqlitePMReviewSignoffRepositoryAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    portfolio_application = get_portfolio_application()

    def _macro_reader():
        try:
            macro_svc = get_macro_service()
            dash = macro_svc.dashboard()
            if isinstance(dash, dict):
                by_id = {}
                indicators_list = dash.get("dashboard_indicators", [])
                if isinstance(indicators_list, list):
                    for item in indicators_list:
                        if isinstance(item, dict):
                            i_id = item.get("indicator_id") or item.get("observable_id")
                            if i_id:
                                by_id[i_id] = item.get("value")
                if not by_id and isinstance(dash.get("indicators"), dict):
                    by_id = dash["indicators"]

                strat = dash.get("strategy", {}) or {}
                regime = (
                    dash.get("overall_regime")
                    or strat.get("regime_label")
                    or strat.get("macro_regime_label")
                    or "Unavailable"
                )
                shift_risk = (
                    dash.get("regime_shift_risk")
                    or strat.get("regime_shift_risk")
                    or "Unavailable"
                )

                # Helper for selecting first non-None value (preserving valid 0.0)
                def _first_non_none(*vals):
                    for v in vals:
                        if v is not None:
                            return v
                    return None

                # Map OFR Stress Index (canonical: obs_ofr_financial_stress)
                ofr_stress = _first_non_none(
                    by_id.get("obs_ofr_financial_stress"),
                    by_id.get("ofr_stress_index"),
                    by_id.get("ofr_financial_stress_index"),
                )

                # Map 10Y-2Y Yield Spread (canonical: obs_ust_10y_yield, obs_ust_2y_yield)
                spread_bps = _first_non_none(
                    by_id.get("yield_spread_10y_2y_bps"),
                    by_id.get("yield_spread_10y_2y"),
                )
                if spread_bps is None:
                    y10 = by_id.get("obs_ust_10y_yield")
                    y2 = by_id.get("obs_ust_2y_yield")
                    if y10 is not None and y2 is not None:
                        try:
                            from decimal import Decimal
                            spread_bps = float((Decimal(str(y10)) - Decimal(str(y2))) * Decimal("100"))
                        except Exception:
                            spread_bps = None

                return {
                    "yield_spread_10y_2y_bps": float(spread_bps) if spread_bps is not None else None,
                    "yield_spread_24h_change_bps": float(by_id["yield_spread_24h_change_bps"]) if by_id.get("yield_spread_24h_change_bps") is not None else None,
                    "ofr_stress_index": float(ofr_stress) if ofr_stress is not None else None,
                    "macro_regime_label": regime,
                    "regime_shift_risk": shift_risk,
                }
        except Exception:
            pass
        return {}

    return PMReviewApplicationService(
        signoff_repo=SqlitePMReviewSignoffRepositoryAdapter(),
        thesis_service=get_thesis_service(),
        portfolio_reader=lambda portfolio_id="default", refresh_prices=False: get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=refresh_prices
        ),
        performance_reader=lambda days=5, portfolio_id="default", as_of_utc=None: portfolio_application.performance_service.get_structured_performance_history(
            days=days, portfolio_id=portfolio_id, as_of_utc=as_of_utc
        ),
        advisory_reader=lambda portfolio_id="default": get_portfolio_advisory_service().get_portfolio_advisory(
            portfolio_id=portfolio_id, refresh_prices=False
        ),
        macro_reader=_macro_reader,
        macro_vintage_service=get_macro_vintage_service(),
        catalyst_service=get_catalyst_service(),
        routine_monitor_service=get_routine_monitor_service(),
    )


def get_position_review_service():
    """Dependency provider for PositionReviewApplicationService."""
    from application.equity.position_review_service import PositionReviewApplicationService
    from tools.market.adapters.position_review_adapter import YFinancePositionReviewAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    from tools.portfolio.domain.calculations import active_trade_rows

    def _trade_reader(portfolio_id: str) -> List[Dict[str, Any]]:
        return active_trade_rows(get_portfolio_service().repo.read_trade_log(portfolio_id))

    def _portfolio_reader(portfolio_id: str = "default", refresh_prices: bool = False):
        if _EXPORT_READ_CACHE.get() is not None and not refresh_prices:
            return get_portfolio_service().get_structured_portfolio_state(
                portfolio_id=portfolio_id, refresh_prices=False
            )
        return get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=refresh_prices
        )

    return PositionReviewApplicationService(
        ohlcv_service=_OHLCV_SERVICE,
        fundamentals_provider=YFinancePositionReviewAdapter(),
        portfolio_reader=_portfolio_reader,
        thesis_provider=get_thesis_service(),
        trade_reader=_trade_reader,
    )


_GLOBAL_APP_JOB_QUEUE: Optional[Any] = None


def set_global_app_job_queue(queue: Any) -> None:
    """Register running FastAPI application job queue for background dispatchers."""
    global _GLOBAL_APP_JOB_QUEUE
    _GLOBAL_APP_JOB_QUEUE = queue


def _get_global_app_job_queue() -> Optional[Any]:
    """Return the active application queue without retaining a request object."""
    return _GLOBAL_APP_JOB_QUEUE



def _dispatch_roundtable_research(ticker: str) -> Optional[str]:
    """Delegate prerequisite research to its application use case and atomic queue port."""
    from application.roundtable.research_dispatch_service import RoundtableResearchDispatchService
    from tools.market.ticker_resolver import resolve_equity_ticker

    active_queue = _get_global_app_job_queue()
    if active_queue is None or not callable(getattr(active_queue, "dispatch_approval_with_card", None)):
        raise RuntimeError("Roundtable research dispatch requires the running application job queue")

    known = None
    try:
        known = get_equity_query_service().list_latest()
    except Exception:
        known = None
    clean = resolve_equity_ticker(ticker, known_records=known) or ticker.strip().upper()
    return RoundtableResearchDispatchService(active_queue).dispatch_prerequisite_research(clean)


@lru_cache(maxsize=1)
def _get_shared_sandbox_adapter():
    """Singleton SandboxAdapter preserving session-persistent Python kernels across requests."""
    from tools.hermes_bridge.sandbox_adapter import SandboxAdapter
    adapter = SandboxAdapter()
    return adapter


def get_manager_chat_service(request: Request = None):
    """Dependency provider for ManagerChatService with all 8-domain real data providers wired."""
    from api.composition.hermes_tools import connect_tools
    from api.db.adapters import SqliteAdvisorSessionRepositoryAdapter
    from application.manager.manager_chat_service import ManagerChatService
    from tools.hermes_bridge.gemini_stream_engine import GeminiStreamEngine

    repo = SqliteAdvisorSessionRepositoryAdapter()
    sandbox = _get_shared_sandbox_adapter()
    connect_tools(request, repo, sandbox)
    return ManagerChatService(
        session_repo=repo,
        sandbox_adapter=sandbox,
        stream_engine=GeminiStreamEngine(sandbox_adapter=sandbox),
    )


@lru_cache(maxsize=1)
def get_hermes_sync_service():
    """Dependency provider for HermesSyncService (cached singleton)."""
    from application.manager.hermes_sync_service import HermesSyncService
    from tools.hermes_bridge.git_sync_adapter import SubprocessGitSyncAdapter

    return HermesSyncService(sync_port=SubprocessGitSyncAdapter())

@lru_cache(maxsize=1)
def get_catalyst_service():
    """Dependency provider for CatalystApplicationService (Chapter 7)."""
    from application.thesis.catalyst_service import CatalystApplicationService
    from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
    return CatalystApplicationService(ledger_repository=SqliteInstitutionalLedgerRepositoryAdapter())


@lru_cache(maxsize=1)
def get_estimate_ledger_service():
    """Dependency provider for EstimateLedgerApplicationService (Chapter 2 & 5)."""
    from application.equity.estimate_service import EstimateLedgerApplicationService
    from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
    return EstimateLedgerApplicationService(ledger_repository=SqliteInstitutionalLedgerRepositoryAdapter())


@lru_cache(maxsize=1)
def get_task_routing_service():
    """Dependency provider for TaskRoutingGovernanceService (Chapter 1)."""
    from application.governance.routing_service import TaskRoutingGovernanceService
    from tools.storage.json_state_store_adapter import JsonDirectoryStateStoreAdapter

    audit_root = os.environ.get("AUDIT_STATE_DIR")
    routing_dir = (Path(audit_root) / "routing") if audit_root else Path("data/audit_state/routing")
    return TaskRoutingGovernanceService(audit_store=JsonDirectoryStateStoreAdapter(routing_dir))


@lru_cache(maxsize=1)
def get_routine_monitor_service():
    """Dependency provider for RoutineMonitorApplicationService (Chapter 10)."""
    from application.resilience.routine_monitor_service import RoutineMonitorApplicationService
    from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
    return RoutineMonitorApplicationService(ledger_repository=SqliteInstitutionalLedgerRepositoryAdapter())


def get_readiness_audit_service(repo_root: Optional[Path] = None):
    """Dependency provider for InstitutionalReadinessAuditService (Appendix J)."""
    from application.resilience.readiness_audit_service import InstitutionalReadinessAuditService
    from tools.storage.json_state_store_adapter import LocalReadinessFilesystemAdapter

    return InstitutionalReadinessAuditService(
        repo_root=repo_root,
        filesystem=LocalReadinessFilesystemAdapter(),
    )


_ROUNDTABLE_CACHE_KEY: Optional[tuple[str, str]] = None
_ROUNDTABLE_SERVICE = None
_ROUNDTABLE_INITIALIZATION_LOCK = threading.RLock()


def _create_roundtable_service(current_key: tuple[str, str]):
    """Construct and publish one Roundtable service while the provider lock is held."""
    global _ROUNDTABLE_SERVICE, _ROUNDTABLE_CACHE_KEY
    import dataclasses
    import json
    from api.db.adapters import SqliteRoundtableRepositoryAdapter
    from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory
    from application.roundtable.context_assembler import RoundtableContextAssembler
    from application.roundtable.service import RoundtableApplicationService
    from tools.roundtable.adapters import (
        CallableContextDataProvidersAdapter,
        ObsidianRoundtableVaultWriterAdapter,
        OhlcvSettlementPriceAdapter,
        RoundtableSandboxCalcAdapter,
        RoundtableThesisUpdaterAdapter,
    )
    from tools.roundtable.debate_engine import GeminiRoundtableEngine
    from tools.roundtable.tts_adapter import GeminiTTSAdapter
    from validators.roundtable_verifier import RoundtableConsistencyVerifier

    def _resolve_instrument(ticker: str) -> Dict[str, Any]:
        try:
            res = get_asset_resolver().resolve(ticker)
            return {
                "raw_symbol": res.raw_symbol,
                "provider_symbol": res.provider_symbol,
                "asset_class": res.asset_class.value if hasattr(res.asset_class, "value") else str(res.asset_class),
                "market": resolve_market(ticker, res.market) or "US",
                "confidence": res.confidence,
            }
        except Exception:
            return {}

    def _equity_detail_reader(ticker: str) -> Optional[Dict[str, Any]]:
        try:
            return get_equity_query_service().get_detail(ticker)
        except Exception:
            return None

    def _equity_news_reader(ticker: str) -> Optional[Dict[str, Any]]:
        try:
            return get_equity_query_service().get_news(ticker)
        except Exception:
            return None

    def _equity_notes_lister(ticker: str, days: int = 30) -> Optional[Dict[str, Any]]:
        try:
            return get_equity_query_service().list_notes(ticker, days=days)
        except Exception:
            return None

    def _equity_note_reader(relative_path: str) -> Optional[Dict[str, Any]]:
        try:
            return get_equity_query_service().read_note(relative_path)
        except Exception:
            return None

    repo = SqliteRoundtableRepositoryAdapter()
    providers = CallableContextDataProvidersAdapter(
        instrument_resolver=_resolve_instrument,
        equity_detail_reader=_equity_detail_reader,
        equity_review_reader=_read_equity_position_review,
        macro_dashboard_reader=_read_macro_dashboard_snapshot,
        live_macro_reader=_read_live_macro_observables,
        daily_digest_reader=_read_daily_digest_snapshot,
        portfolio_state_reader=_portfolio_state_reader,
        confirmed_axis_reader=_confirmed_axis_reader,
        active_thesis_reader=_read_active_thesis_snapshot,
        research_dispatcher=_dispatch_roundtable_research,
        equity_news_reader=_equity_news_reader,
        equity_notes_lister=_equity_notes_lister,
        equity_note_reader=_equity_note_reader,
        financial_context_reader=_financial_context_reader,
        bucket_policy_reader=_bucket_policy_reader,
        watchlist_reader=_read_watchlist_items,
        thesis_exceptions_reader=_read_thesis_pending_exceptions,
        promise_scores_reader=_read_promise_scores_snapshot,
        analyst_context_reader=_read_analyst_context_snapshot,
        insider_db_summary_reader=_read_insider_db_summary_snapshot,
        portfolio_advisory_reader=_read_offline_portfolio_advisory,
        investor_essence_reader=_investor_essence_reader,
    )
    settlement_prices = OhlcvSettlementPriceAdapter(
        ohlcv_fetcher=lambda t, r, i: _OHLCV_SERVICE.get_ohlcv(t, range_str=r, interval_str=i)
    )
    assembler = RoundtableContextAssembler(
        providers=providers,
        repo=repo,
        settlement_prices=settlement_prices,
    )
    service = RoundtableApplicationService(
        repo=repo,
        assembler=assembler,
        engine=GeminiRoundtableEngine(),
        tts=GeminiTTSAdapter(),
        verifier=RoundtableConsistencyVerifier(),
        sandbox_calc=RoundtableSandboxCalcAdapter(),
        vault_writer=ObsidianRoundtableVaultWriterAdapter(),
        thesis_updater=RoundtableThesisUpdaterAdapter(thesis_service_getter=get_thesis_service),
        providers=providers,
    )
    _ROUNDTABLE_SERVICE = service
    _ROUNDTABLE_CACHE_KEY = current_key
    return service


def get_roundtable_service(request: Request = None):
    """Dependency provider for RoundtableApplicationService (Trinity Guru Roundtable Studio)."""
    if request is not None:
        app_state = getattr(getattr(request, "app", None), "state", None)
        request_queue = getattr(app_state, "job_queue", None)
        if request_queue is not None:
            set_global_app_job_queue(request_queue)

    current_key = (os.environ.get("WEBUI_STATE_DB_PATH", ""), str(_get_vault_path()))
    with _ROUNDTABLE_INITIALIZATION_LOCK:
        if _ROUNDTABLE_SERVICE is not None and _ROUNDTABLE_CACHE_KEY == current_key:
            return _ROUNDTABLE_SERVICE
        return _create_roundtable_service(current_key)


def get_data_health_service(request: Request):
    """The service that is taking notes, or one that only reads them while recording is off."""
    recording = getattr(request.app.state, "data_health", None)
    if recording is not None:
        return recording
    from api.db.adapters import SqliteDataHealthAdapter
    from application.resilience.data_health_service import DataHealthService

    return DataHealthService(SqliteDataHealthAdapter())


def get_ai_cost_service(portfolios: PortfolioService = Depends(get_portfolio_service)):
    """AI costs from the monthly notes, in baht at the rate last saved with the portfolio."""
    from decimal import Decimal

    from api.db.adapters import SqliteAiBudgetAdapter
    from application.resilience.ai_cost_service import AiCostService
    from tools.telemetry.ai_costs import AiCostLog

    def thb_per_usd() -> Optional[Decimal]:
        rate = portfolios.get_structured_portfolio_state(refresh_prices=False).fx_rates.get("USDTHB")
        return None if rate is None else Decimal(str(rate))

    return AiCostService(AiCostLog(), SqliteAiBudgetAdapter(), thb_per_usd)


def get_system_health_service(data_health=Depends(get_data_health_service)):
    """Composition root provider for SystemHealthService (database, LLM, telemetry ports)."""
    from api.db.adapters import SqliteDatabaseHealthAdapter
    from application.resilience.health_service import SystemHealthService
    from core.llm_factory import check_llm_preflight
    from tools.telemetry.failure_ledger import aggregate_probe_statistics

    return SystemHealthService(
        db_health=SqliteDatabaseHealthAdapter(),
        llm_health=check_llm_preflight,
        telemetry_stats=aggregate_probe_statistics,
        market_status=lambda: data_health.get_component_status("portfolio.prices"),
    )


def get_hitl_approval_service():
    """Dependency provider for HitlApprovalService."""
    from application.agents.hitl_service import HitlApprovalService

    return HitlApprovalService()


def get_arr_gold_sync_service(
    service: PortfolioService = Depends(get_portfolio_service),
):
    """Dependency provider exposing the ARR Gold sync service without router-level private access."""
    return getattr(service, "_arr_gold_sync_service", None)


def get_dime_sync_service(
    service: PortfolioService = Depends(get_portfolio_service),
):
    """Dependency provider exposing the Dime sync service without router-level private access."""
    return getattr(service, "_dime_sync_service", None)


def get_scbam_sync_service(
    service: PortfolioService = Depends(get_portfolio_service),
):
    """Dependency provider exposing the SCBAM sync service without router-level private access."""
    return getattr(service, "_scbam_sync_service", None)


def get_wealthx_sync_service(
    service: PortfolioService = Depends(get_portfolio_service),
):
    """Dependency provider exposing the WealthX sync service without router-level private access."""
    return getattr(service, "_wealthx_sync_service", None)


def get_bucket_recommendation_fn():
    """Dependency provider for AI holding bucket recommender."""
    from functools import partial

    from tools.portfolio.services.bucket_ai_service import recommend_holding_buckets

    return partial(recommend_holding_buckets, fund_provider=_get_pvd_finnomena_adapter())


from tools.market.terminal_v2.bootstrap import (  # noqa: E402
    get_terminal_data_service,
    get_terminal_service,
)
