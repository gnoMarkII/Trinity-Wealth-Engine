"""The advisor and the guru roundtable."""
from functools import lru_cache
import os
from typing import Any, Dict, Optional

from fastapi import Request

from api.composition.entrance import wiring
from core.portfolio.security_identity import resolve_market


def _dispatch_roundtable_research(ticker: str) -> Optional[str]:
    """Delegate prerequisite research to its application use case and atomic queue port."""
    from application.roundtable.research_dispatch_service import RoundtableResearchDispatchService
    from tools.market.ticker_resolver import resolve_equity_ticker

    active_queue = wiring()._get_global_app_job_queue()
    if active_queue is None or not callable(getattr(active_queue, "dispatch_approval_with_card", None)):
        raise RuntimeError("Roundtable research dispatch requires the running application job queue")

    known = None
    try:
        known = wiring().get_equity_query_service().list_latest()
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
    sandbox = wiring()._get_shared_sandbox_adapter()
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


def _create_roundtable_service(current_key: tuple[str, str]):
    """Construct and publish one Roundtable service while the provider lock is held."""
    from api.db.adapters import SqliteRoundtableRepositoryAdapter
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
            res = wiring().get_asset_resolver().resolve(ticker)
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
            detail = wiring().get_equity_query_service().get_detail(ticker)
        except Exception:
            return None
        cyclical = wiring().get_margin_cycle_service().for_the_text(ticker) if detail else None
        return {**detail, "cyclical_business": cyclical} if detail and cyclical else detail

    def _equity_news_reader(ticker: str) -> Optional[Dict[str, Any]]:
        try:
            return wiring().get_equity_query_service().get_news(ticker)
        except Exception:
            return None

    def _equity_notes_lister(ticker: str, days: int = 30) -> Optional[Dict[str, Any]]:
        try:
            return wiring().get_equity_query_service().list_notes(ticker, days=days)
        except Exception:
            return None

    def _equity_note_reader(relative_path: str) -> Optional[Dict[str, Any]]:
        try:
            return wiring().get_equity_query_service().read_note(relative_path)
        except Exception:
            return None

    repo = SqliteRoundtableRepositoryAdapter()
    providers = CallableContextDataProvidersAdapter(
        instrument_resolver=_resolve_instrument,
        equity_detail_reader=_equity_detail_reader,
        equity_review_reader=wiring()._read_equity_position_review,
        macro_dashboard_reader=wiring()._read_macro_dashboard_snapshot,
        live_macro_reader=wiring()._read_live_macro_observables,
        daily_digest_reader=wiring()._read_daily_digest_snapshot,
        portfolio_state_reader=wiring()._portfolio_state_reader,
        confirmed_axis_reader=wiring()._confirmed_axis_reader,
        active_thesis_reader=wiring()._read_active_thesis_snapshot,
        research_dispatcher=wiring()._dispatch_roundtable_research,
        equity_news_reader=_equity_news_reader,
        equity_notes_lister=_equity_notes_lister,
        equity_note_reader=_equity_note_reader,
        financial_context_reader=wiring()._financial_context_reader,
        bucket_policy_reader=wiring()._bucket_policy_reader,
        watchlist_reader=wiring()._read_watchlist_items,
        thesis_exceptions_reader=wiring()._read_thesis_pending_exceptions,
        promise_scores_reader=wiring()._read_promise_scores_snapshot,
        analyst_context_reader=wiring()._read_analyst_context_snapshot,
        insider_db_summary_reader=wiring()._read_insider_db_summary_snapshot,
        portfolio_advisory_reader=wiring()._read_offline_portfolio_advisory,
        investor_essence_reader=wiring()._investor_essence_reader,
    )
    settlement_prices = OhlcvSettlementPriceAdapter(
        ohlcv_fetcher=lambda t, r, i: wiring()._OHLCV_SERVICE.get_ohlcv(t, range_str=r, interval_str=i)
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
        thesis_updater=RoundtableThesisUpdaterAdapter(thesis_service_getter=wiring().get_thesis_service),
        providers=providers,
    )
    wiring()._ROUNDTABLE_SERVICE = service
    wiring()._ROUNDTABLE_CACHE_KEY = current_key
    return service


def get_roundtable_service(request: Request = None):
    """Dependency provider for RoundtableApplicationService (Trinity Guru Roundtable Studio)."""
    if request is not None:
        app_state = getattr(getattr(request, "app", None), "state", None)
        request_queue = getattr(app_state, "job_queue", None)
        if request_queue is not None:
            wiring().set_global_app_job_queue(request_queue)

    current_key = (os.environ.get("WEBUI_STATE_DB_PATH", ""), str(wiring()._get_vault_path()))
    with wiring()._ROUNDTABLE_INITIALIZATION_LOCK:
        if wiring()._ROUNDTABLE_SERVICE is not None and wiring()._ROUNDTABLE_CACHE_KEY == current_key:
            return wiring()._ROUNDTABLE_SERVICE
        return wiring()._create_roundtable_service(current_key)
