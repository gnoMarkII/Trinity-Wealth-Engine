"""The services that send the economy, one stock or the provident fund to NotebookLM."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from api.composition.entrance import wiring
from api.composition.equity_export_readers import (
    _get_portfolio_holding,
    _read_catalyst_ledger_snapshot,
    _read_dcf_evaluations_snapshot,
    _read_earnings_call_runs_snapshot,
    _read_estimate_records_snapshot,
    _read_pit_ledger_snapshot,
    _read_roundtable_sessions_snapshot,
    _read_thesis_history_snapshot,
)

if TYPE_CHECKING:
    from application.equity.notebooklm_export_service import EquityNotebookLMExportService
    from application.macro.notebooklm_export_service import MacroNotebookLMExportService
    from application.portfolio.pvd_notebooklm_export_service import PvdNotebookLMExportService


def build_macro_notebooklm_export_service(
    queue: Any = None,
) -> "MacroNotebookLMExportService":
    from application.macro.notebooklm_export_service import MacroNotebookLMExportService
    from tools.archivist.runtime_layout import runtime_root_for
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter
    from tools.macro.notebooklm_bundle_builder import MacroExportBundleBuilder
    from api.db.adapters import SqliteMacroExportRepositoryAdapter
    from tools.content.notebooklm.research_export_pipeline import (
        NotebookLMResearchExportPipelineAdapter,
    )

    vault_root = wiring()._get_vault_path()
    sector_dir_arg: Optional[Path] = None
    env_sr_dir = os.getenv("SECTOR_ROTATION_RUNTIME_DIR")
    if env_sr_dir:
        sector_dir_arg = Path(env_sr_dir)
    else:
        vault_rt_sector = runtime_root_for(vault_root, create=False) / "sector_rotation"
        if (vault_rt_sector / "state.json").is_file() or (vault_rt_sector / "snapshots").is_dir():
            sector_dir_arg = vault_rt_sector

    def _read_evaluated_thailand_hard_data() -> Optional[Dict[str, Any]]:
        try:
            return wiring().get_thai_hard_data_service().get_snapshot()
        except Exception:
            return None

    return MacroNotebookLMExportService(
        corpus_reader=MacroCorpusAdapter(
            vault_path=vault_root,
            sector_dir=sector_dir_arg,
            digest_provider=wiring()._read_daily_digest_snapshot,
            weekly_digest_provider=wiring()._read_weekly_digest_snapshot,
            cache_warmer=wiring()._warm_macro_observables_cache,
            hard_data_provider=_read_evaluated_thailand_hard_data,
        ),
        bundle_builder=MacroExportBundleBuilder(),
        repo=SqliteMacroExportRepositoryAdapter(),
        dispatcher=wiring()._JobQueueDispatchAdapter(queue),
        pipeline=NotebookLMResearchExportPipelineAdapter(),
    )


def build_equity_notebooklm_export_service(
    queue: Any = None,
) -> "EquityNotebookLMExportService":
    from application.equity.notebooklm_export_service import EquityNotebookLMExportService
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
    from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder
    from api.db.adapters import SqliteEquityExportRepositoryAdapter
    from tools.content.notebooklm.research_export_pipeline import (
        NotebookLMEquityExportPipelineAdapter,
    )

    return EquityNotebookLMExportService(
        corpus_reader=_ScopedExportCorpusReader(EquityCorpusAdapter(
            portfolio_provider=_get_portfolio_holding,
            holding_advisory_provider=wiring()._read_holding_advisory_for_ticker,
            watchlist_provider=wiring()._read_watchlist_item_for_ticker,
            active_thesis_provider=wiring()._read_active_thesis_snapshot,
            thesis_exceptions_provider=lambda sym: wiring()._read_thesis_pending_exceptions(sym) or [],
            position_review_provider=wiring()._read_equity_position_review,
            promise_scores_provider=wiring()._read_promise_scores_snapshot,
            analyst_context_provider=wiring()._read_analyst_context_snapshot,
            insider_db_provider=wiring()._read_insider_db_summary_snapshot,
            financials_provider=wiring()._read_offline_cached_financials,
            portfolio_overview_provider=wiring()._read_portfolio_overview_for_export,
            essence_provider=wiring()._read_investor_essence_bundle,
            macro_context_provider=wiring()._read_macro_dashboard_snapshot,
            digest_provider=wiring()._read_daily_digest_snapshot,
            weekly_digest_provider=wiring()._read_weekly_digest_snapshot,
            ohlcv_provider=wiring()._read_cached_ohlcv_snapshot,
            thesis_history_provider=_read_thesis_history_snapshot,
            pit_ledger_provider=_read_pit_ledger_snapshot,
            dcf_evaluations_provider=_read_dcf_evaluations_snapshot,
            estimate_records_provider=_read_estimate_records_snapshot,
            catalyst_ledger_provider=_read_catalyst_ledger_snapshot,
            roundtable_sessions_provider=_read_roundtable_sessions_snapshot,
            earnings_call_runs_provider=_read_earnings_call_runs_snapshot,
            cyclical_business_provider=wiring().get_margin_cycle_service().for_the_text,
        )),
        bundle_builder=EquityExportBundleBuilder(),
        repo=SqliteEquityExportRepositoryAdapter(),
        dispatcher=wiring()._JobQueueDispatchAdapter(queue),
        pipeline=NotebookLMEquityExportPipelineAdapter(),
    )


class _ScopedExportCorpusReader:
    """Scope a per-capture memo cache around capture_snapshot without cross-request staleness."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def capture_snapshot(self, ticker: str, market: str = "US") -> Any:
        token = wiring()._EXPORT_READ_CACHE.set({})
        try:
            return self._inner.capture_snapshot(ticker, market=market)
        finally:
            wiring()._EXPORT_READ_CACHE.reset(token)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def build_pvd_notebooklm_export_service(
    queue: Any = None,
) -> "PvdNotebookLMExportService":
    from application.portfolio.pvd_notebooklm_export_service import PvdNotebookLMExportService
    from tools.content.notebooklm.research_export_pipeline import (
        NotebookLMPvdExportPipelineAdapter,
    )
    from tools.portfolio.adapters.pvd_allocation_adapters import PvdResearchIntelAdapter
    from tools.portfolio.adapters.pvd_notebooklm_adapter import (
        JsonPvdExportRepositoryAdapter,
        PvdCorpusReaderAdapter,
        PvdExportBundleBuilder,
    )

    vault_path = wiring()._get_vault_path()
    return PvdNotebookLMExportService(
        corpus_reader=PvdCorpusReaderAdapter(
            pvd_service=wiring().get_pvd_allocation_service(),
            sidecar_port=wiring()._build_pvd_sidecar_cache_adapter(vault_path),
            intel_reader=PvdResearchIntelAdapter(vault_path=vault_path),
        ),
        bundle_builder=PvdExportBundleBuilder(),
        repo=JsonPvdExportRepositoryAdapter(),
        dispatcher=wiring()._JobQueueDispatchAdapter(queue),
        pipeline=NotebookLMPvdExportPipelineAdapter(),
    )
