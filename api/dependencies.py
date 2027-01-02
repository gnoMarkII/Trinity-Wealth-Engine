"""FastAPI Application Dependencies & Composition Provider.

The only entrance to the wiring. What needs one copy per process is kept here; the services are put together in
``api/composition``, whose parts ask this module for everything that may be replaced.
"""
import contextvars
from functools import lru_cache
from pathlib import Path
import threading
from typing import Any, Dict, Optional

from fastapi import Depends, Request

from application.knowledge.write_service import KnowledgeWriteService
from core.logger import get_logger
from tools.archivist import core as archivist_core
from tools.archivist.composition import build_knowledge_write_port
from tools.archivist.vault_paths import VaultPaths
from tools.market.ohlcv.bootstrap import build_ohlcv_service
from tools.portfolio.service import PortfolioService

# The parts ask for these here, so what a test puts in their place counts.
from application.notebooklm.service import NOTEBOOKLM_SOURCES_DIR  # noqa: F401
from tools.content.notebooklm.adapter import check_binary_available  # noqa: F401
from tools.macro.sector_rotation.bootstrap import get_sector_rotation_service  # noqa: F401
from tools.market.calendar import get_asset_calendar  # noqa: F401
from tools.market.earnings import fetch_earnings_dates  # noqa: F401

# What was moved to its own file keeps its name here: everybody, the tests too, asks this module for it.
from api.composition.advisor_services import (  # noqa: F401
    _get_shared_sandbox_adapter,
    get_manager_chat_service,
    get_hermes_sync_service,
    _dispatch_roundtable_research,
    _create_roundtable_service,
    get_roundtable_service,
)
from api.composition.advisory_snapshot import (  # noqa: F401
    _compute_offline_look_through_summary,
    _read_holding_advisory_for_ticker,
    _read_offline_portfolio_advisory,
)
from api.composition.arena_services import get_arena_service, make_arena_start_reminder  # noqa: F401
from api.composition.equity_services import (  # noqa: F401
    get_ohlcv_service,
    get_financials_service,
    get_equity_financials_service,
    get_revenue_parts,
    get_company_profile_service,
    get_margin_cycle_service,
    get_equity_screener_service,
    get_screener_follow_up_service,
    get_stock_buzz_service,
    get_equity_analyst_service,
    get_equity_query_service,
    get_second_source_service,
    get_asset_resolver,
    get_equity_valuation_service,
    get_equity_insider_service,
    get_earnings_call_service,
    get_promise_service,
    get_event_study_service,
    get_estimate_ledger_service,
    get_position_review_service,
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
from api.composition.investor_services import (  # noqa: F401
    get_investor_uow_factory,
    get_interview_service,
    get_claim_review_service,
    get_confirmation_service,
    get_financial_context_service,
    get_investment_axis_service,
    get_bucket_planning_service,
)
from api.composition.macro_observables import (  # noqa: F401
    _read_live_macro_observables,
    _warm_macro_observables_cache,
)
from api.composition.macro_services import (  # noqa: F401
    get_macro_service,
    _PortfolioReadAdapter,
    get_portfolio_calendar_service,
    get_economic_calendar_service,
    get_digest_service,
    get_macro_vintage_service,
    get_thai_hard_data_service,
)
from api.composition.notebooklm_exports import (  # noqa: F401
    build_equity_notebooklm_export_service,
    build_macro_notebooklm_export_service,
    build_pvd_notebooklm_export_service,
)
from api.composition.portfolio_services import (  # noqa: F401
    _ScopedReadCachingPortfolioProxy,
    get_portfolio_service,
    get_net_worth_service,
    get_portfolio_application,
    get_yearly_report_service,
    get_pvd_sync_service,
    get_fund_look_through_service,
    get_fund_performance_service,
    get_portfolio_advisory_service,
    ConfirmedPolicyAdapter,
    _build_confirmed_policy_reader,
    get_single_stock_cap,
    get_portfolio_opportunity_service,
    _get_pvd_finnomena_adapter,
    _build_pvd_sidecar_cache_adapter,
    get_pvd_allocation_service,
    get_bucket_recommendation_fn,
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
from api.composition.thesis_services import (  # noqa: F401
    get_thesis_service,
    get_thesis_synthesis_service,
    get_catalyst_service,
    get_pm_review_service,
)
from api.composition.work_services import (  # noqa: F401
    get_job_service,
    get_kanban_service,
    _JobQueueDispatchAdapter,
    _NotebookLMBinaryAdapter,
    get_notebooklm_service,
    get_macro_notebooklm_export_service,
    get_equity_notebooklm_export_service,
    get_pvd_notebooklm_export_service,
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


# Process-scoped query service: the cache is application state, not a new
# object per request.  Tests can clear ``_OHLCV_SERVICE._cache`` directly.
_OHLCV_SERVICE = build_ohlcv_service()


# Per-capture memo cache scoped cleanly to an active export snapshot via ContextVar.
_EXPORT_READ_CACHE: contextvars.ContextVar[Optional[Dict[Any, Any]]] = contextvars.ContextVar(
    "export_read_cache", default=None
)

# One service per process and the folders it was made for; the parts set them here.
_FUND_LOOK_THROUGH_CACHE_KEY: Optional[tuple[str, str]] = None
_FUND_LOOK_THROUGH_SERVICE = None
_FUND_PERFORMANCE_CACHE_KEY: Optional[tuple[str, str]] = None
_FUND_PERFORMANCE_SERVICE = None
_PORTFOLIO_OPPORTUNITY_CACHE_KEY: Optional[tuple[str, str]] = None
_PORTFOLIO_OPPORTUNITY_SERVICE = None
_PVD_FINNOMENA_CACHE_KEY: Optional[str] = None
_PVD_FINNOMENA_ADAPTER: Optional[Any] = None

_GLOBAL_APP_JOB_QUEUE: Optional[Any] = None


def set_global_app_job_queue(queue: Any) -> None:
    """Register running FastAPI application job queue for background dispatchers."""
    global _GLOBAL_APP_JOB_QUEUE
    _GLOBAL_APP_JOB_QUEUE = queue


def _get_global_app_job_queue() -> Optional[Any]:
    """Return the active application queue without retaining a request object."""
    return _GLOBAL_APP_JOB_QUEUE


@lru_cache(maxsize=1)
def get_routine_monitor_service():
    """Dependency provider for RoutineMonitorApplicationService (Chapter 10)."""
    from application.resilience.routine_monitor_service import RoutineMonitorApplicationService
    from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
    return RoutineMonitorApplicationService(ledger_repository=SqliteInstitutionalLedgerRepositoryAdapter())


_ROUNDTABLE_CACHE_KEY: Optional[tuple[str, str]] = None
_ROUNDTABLE_SERVICE = None
_ROUNDTABLE_INITIALIZATION_LOCK = threading.RLock()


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


from tools.market.terminal_v2.bootstrap import (  # noqa: E402
    get_terminal_data_service,
    get_terminal_service,
)
