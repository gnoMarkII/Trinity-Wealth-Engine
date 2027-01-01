"""Services of the portfolios, their advice, and the funds in them."""
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from api.composition.entrance import wiring
from core.logger import get_logger
from core.portfolio.stock_cap import StockCap
from tools.portfolio.bootstrap import (
    PortfolioApplication,
    build_default_portfolio_dependencies,
    build_legacy_portfolio_service,
    build_portfolio_application,
)
from tools.portfolio.service import PortfolioService
from tools.portfolio.services.yearly_report_service import YearlyReportService

logger = get_logger(__name__)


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
    export_cache = wiring()._EXPORT_READ_CACHE.get()
    if export_cache is not None:
        return wiring()._ScopedReadCachingPortfolioProxy(svc, export_cache)  # type: ignore[return-value]
    return svc


def get_net_worth_service():
    """Adds up every portfolio as saved."""
    from api.db.adapters import SqliteNetWorthItemsAdapter
    from application.net_worth.service import NetWorthService
    from tools.portfolio.adapters.gold_buyback_adapter import GoldTradersBuyback

    return NetWorthService(portfolios=wiring().get_portfolio_service(), items=SqliteNetWorthItemsAdapter(), gold=GoldTradersBuyback())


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
        store=YearlyReportStoreAdapter(Path(__file__).resolve().parents[2] / "data" / "portfolio_yearly"),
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
        archive=LocalFilesystemPvdArchiveAdapter(VaultPaths(wiring()._get_vault_path())),
        staging=deps.staging,
    )


def get_fund_look_through_service():
    """Dependency provider for FundLookThroughService (cached singleton per vault/cache dir)."""
    current_key = (str(wiring()._get_vault_path()), os.environ.get("FINNOMENA_CACHE_DIR", ""))
    if wiring()._FUND_LOOK_THROUGH_SERVICE is None or wiring()._FUND_LOOK_THROUGH_CACHE_KEY != current_key:
        from application.portfolio.fund_look_through_service import FundLookThroughService
        from tools.portfolio.adapters.advisory_vault_adapter import PortfolioStateAdapter

        wiring()._FUND_LOOK_THROUGH_SERVICE = FundLookThroughService(
            portfolio_reader=PortfolioStateAdapter(),
            fund_port=wiring()._get_pvd_finnomena_adapter(),
            policy_reader=wiring()._build_confirmed_policy_reader(),
        )
        wiring()._FUND_LOOK_THROUGH_CACHE_KEY = current_key
    return wiring()._FUND_LOOK_THROUGH_SERVICE


def get_fund_performance_service():
    """Dependency provider for FundPerformanceService (cached singleton per vault/cache dir)."""
    current_key = (str(wiring()._get_vault_path()), os.environ.get("FINNOMENA_CACHE_DIR", ""))
    if wiring()._FUND_PERFORMANCE_SERVICE is None or wiring()._FUND_PERFORMANCE_CACHE_KEY != current_key:
        from application.portfolio.fund_performance_service import FundPerformanceService
        from tools.portfolio.adapters.advisory_vault_adapter import PortfolioStateAdapter
        from tools.portfolio.adapters.thai_fund.benchmark_history_adapter import (
            YFinanceBenchmarkHistoryAdapter,
        )

        wiring()._FUND_PERFORMANCE_SERVICE = FundPerformanceService(
            portfolio_reader=PortfolioStateAdapter(),
            fund_port=wiring()._get_pvd_finnomena_adapter(),
            benchmark_port=YFinanceBenchmarkHistoryAdapter(),
        )
        wiring()._FUND_PERFORMANCE_CACHE_KEY = current_key
    return wiring()._FUND_PERFORMANCE_SERVICE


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

    vault_path = wiring()._get_vault_path()
    return PortfolioAdvisoryService(
        portfolio_reader=PortfolioStateAdapter(),
        macro_reader=MacroContextAdapter(vault_path=vault_path),
        sidecar_reader=EquitySidecarAdapter(vault_path=vault_path),
        vault_port=AdvisoryVaultAdapter(vault_path=vault_path),
        synthesizer_port=AdvisorySynthesizerAdapter(),
        look_through_service=wiring().get_fund_look_through_service(),
        fund_performance_service=wiring().get_fund_performance_service(),
        policy_reader=wiring()._build_confirmed_policy_reader(),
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
        return wiring().ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory())
    except Exception:
        return wiring().ConfirmedPolicyAdapter()


def get_single_stock_cap(portfolio_id: str = "default") -> StockCap:
    """The most the portfolio may hold in one stock, read from the confirmed rules now in force."""
    from application.portfolio.opportunity_ports import read_stock_cap

    return read_stock_cap(wiring()._build_confirmed_policy_reader(), portfolio_id)


def get_portfolio_opportunity_service():
    """Dependency provider for PortfolioOpportunityService (cached singleton per vault/cache dir)."""
    vault_path = wiring()._get_vault_path()
    current_key = (str(vault_path), os.environ.get("FINNOMENA_CACHE_DIR", ""))
    if wiring()._PORTFOLIO_OPPORTUNITY_SERVICE is None or wiring()._PORTFOLIO_OPPORTUNITY_CACHE_KEY != current_key:
        from application.portfolio.opportunity_service import PortfolioOpportunityService
        from tools.portfolio.adapters.advisory_vault_adapter import (
            EquitySidecarAdapter,
            MacroContextAdapter,
            PortfolioStateAdapter,
        )
        from tools.portfolio.adapters.markdown.watchlist_adapter import MarkdownWatchlistAdapter
        from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter

        wiring()._PORTFOLIO_OPPORTUNITY_SERVICE = PortfolioOpportunityService(
            portfolio_reader=PortfolioStateAdapter(),
            fund_port=FinnomenaFundAdapter(),
            equity_reader=EquitySidecarAdapter(vault_path=vault_path),
            policy_reader=wiring()._build_confirmed_policy_reader(),
            macro_reader=MacroContextAdapter(vault_path=vault_path),
            watchlist_reader=MarkdownWatchlistAdapter(),
            look_through_service=wiring().get_fund_look_through_service(),
        )
        wiring()._PORTFOLIO_OPPORTUNITY_CACHE_KEY = current_key
    return wiring()._PORTFOLIO_OPPORTUNITY_SERVICE


def _get_pvd_finnomena_adapter():
    """Return shared FinnomenaFundAdapter instance for PVD flows (reuses in-memory catalog & NAV cache)."""
    current_key = os.environ.get("FINNOMENA_CACHE_DIR", "")
    if wiring()._PVD_FINNOMENA_ADAPTER is None or wiring()._PVD_FINNOMENA_CACHE_KEY != current_key:
        from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter

        wiring()._PVD_FINNOMENA_ADAPTER = FinnomenaFundAdapter()
        wiring()._PVD_FINNOMENA_CACHE_KEY = current_key
    return wiring()._PVD_FINNOMENA_ADAPTER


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

    vault_path = wiring()._get_vault_path()
    uow_factory = None
    try:
        uow_factory = SqliteInvestorRuntimeUowFactory()
    except Exception:
        pass

    portfolio_svc = wiring().get_portfolio_service()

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
        fund_data_port=wiring()._get_pvd_finnomena_adapter(),
        macro_reader=MacroContextAdapter(vault_path=vault_path),
        axis_reader=wiring().ConfirmedPolicyAdapter(uow_factory=uow_factory),
        intel_reader=PvdResearchIntelAdapter(vault_path=vault_path),
        ai_analyst=PvdAiSignalAnalystAdapter(),
        sidecar_port=wiring()._build_pvd_sidecar_cache_adapter(vault_path),
    )


def get_bucket_recommendation_fn():
    """Dependency provider for AI holding bucket recommender."""
    from functools import partial

    from tools.portfolio.services.bucket_ai_service import recommend_holding_buckets

    return partial(recommend_holding_buckets, fund_provider=wiring()._get_pvd_finnomena_adapter())
