"""FastAPI Application Dependencies & Composition Provider."""
import contextvars
import dataclasses
from functools import lru_cache
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import Depends, Request
from core.logger import get_logger
from core.portfolio.security_identity import (
    bare_symbol,
    is_thai_listing_symbol,
    resolve_market,
    same_security,
    symbol_lookup_variants,
    with_thai_suffix,
)
from core.portfolio.stock_cap import StockCap, resolve_stock_cap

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


def _unwrap_digest_response(res: Any) -> Optional[Dict[str, Any]]:
    if isinstance(res, dict) and res.get("has_digest") and res.get("digest"):
        return res["digest"]
    if isinstance(res, dict) and res.get("digest"):
        return res["digest"]
    return res if isinstance(res, dict) and res else None


def _read_daily_digest_snapshot() -> Optional[Dict[str, Any]]:
    """Shared read-only loader for the latest @Digest snapshot."""
    try:
        res = get_digest_service().get_daily_digest()
        return _unwrap_digest_response(res)
    except Exception:
        return None


def _read_weekly_digest_snapshot() -> Optional[Dict[str, Any]]:
    """Shared read-only loader for the latest weekly @Digest snapshot."""
    try:
        res = get_digest_service().get_weekly_digest()
        return _unwrap_digest_response(res)
    except Exception:
        return None


def _equity_ticker_candidates(ticker: str, market: str = "") -> List[str]:
    """Return ordered unique symbol candidates (canonical, provider alias, bare, .BK)."""
    clean = (ticker or "").strip().upper()
    if not clean:
        return []
    clean_mkt, resolved = _resolve_candidate_symbols(clean, market=market or "")
    out: List[str] = []
    for cand in [*resolved, *symbol_lookup_variants(clean, clean_mkt)]:
        norm = str(cand or "").strip().upper()
        if norm and norm not in out:
            out.append(norm)
    return out


def _read_equity_position_review(ticker: str, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Shared read-only loader for structured single-stock PositionReviewReport."""
    svc = get_position_review_service()
    for cand in _equity_ticker_candidates(ticker):
        try:
            rev = svc.run_position_review(cand, portfolio_id=portfolio_id)
            if rev is not None:
                return dataclasses.asdict(rev)
        except Exception as exc:
            logger.debug("Position review lookup failed for %s: %s", cand, exc)
    return None


def _read_watchlist_items(portfolio_id: str = "default") -> List[Dict[str, Any]]:
    """Shared read-only loader for structured portfolio watchlist entries."""
    try:
        wl_state = get_portfolio_service().get_structured_watchlist(portfolio_id=portfolio_id)
        raw_items = getattr(wl_state, "items", None) or ()
        out_wl: List[Dict[str, Any]] = []
        for item in raw_items:
            sym = str(getattr(item, "symbol", "") or "").strip()
            if not sym:
                continue
            out_wl.append({
                "symbol": sym,
                "asset_type": getattr(item, "asset_type", None) or "Stock",
                "target_price": getattr(item, "target_price", None),
                "target_currency": getattr(item, "target_currency", None),
                "target_price_basis": getattr(item, "target_price_basis", None),
                "suggested_bucket_id": getattr(item, "suggested_bucket_id", None),
                "applied_bucket_name": getattr(item, "applied_bucket_name", None),
                "notes": getattr(item, "notes", None),
            })
        return out_wl
    except Exception:
        return []


def _read_active_thesis_snapshot(ticker: str) -> Optional[Dict[str, Any]]:
    """Shared read-only loader for active structured thesis claim and falsifiers."""
    svc = get_thesis_service()
    for cand in _equity_ticker_candidates(ticker):
        try:
            t = svc.get_active_thesis(cand)
            if t is not None:
                return t.to_dict()
        except Exception as exc:
            logger.debug("Active thesis lookup failed for %s: %s", cand, exc)
    return None


def _read_thesis_pending_exceptions(ticker: str) -> Optional[List[Dict[str, Any]]]:
    """Shared read-only loader for pending thesis watchdog breach rows."""
    try:
        from api.db.adapters import SqliteThesisExceptionRepositoryAdapter

        adapter = SqliteThesisExceptionRepositoryAdapter()
        out: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for cand in _equity_ticker_candidates(ticker):
            rows = adapter.list_pending_exceptions(ticker=cand, limit=1000) or []
            for r in rows:
                item = dataclasses.asdict(r) if dataclasses.is_dataclass(r) else (dict(r) if isinstance(r, dict) else None)
                if not isinstance(item, dict):
                    continue
                eid = str(item.get("exception_id") or "")
                if eid and eid in seen_ids:
                    continue
                if eid:
                    seen_ids.add(eid)
                out.append(item)
        return out
    except Exception as exc:
        logger.debug("Pending thesis exceptions lookup failed for %s: %s", ticker, exc)
        return None


def _read_promise_scores_snapshot(ticker: str) -> Optional[Dict[str, Any]]:
    """Shared read-only loader for rolling management Promise Check scores and full ledger."""
    try:
        svc = get_promise_service()
        sync_fn = getattr(svc, "get_sync_response", None)
        for cand in _equity_ticker_candidates(ticker):
            if callable(sync_fn):
                sync_dto = sync_fn(cand)
                if sync_dto is not None:
                    scores_dict = sync_dto.scores.model_dump()
                    ledger_dict = sync_dto.ledger.model_dump()
                    if (
                        scores_dict.get("total_promises", 0) > 0
                        or (ledger_dict.get("promises") or [])
                    ):
                        return {
                            **scores_dict,
                            "scores": scores_dict,
                            "ledger": ledger_dict,
                        }
            dto = svc.get_ledger(cand)
            if dto is not None:
                scores_dict = dto.model_dump()
                if scores_dict.get("total_promises", 0) > 0 or (scores_dict.get("promises") or []):
                    return {
                        **scores_dict,
                        "scores": scores_dict,
                    }
        # Fall back to first non-None empty response so empty ledger status is still preserved
        clean = ticker.strip().upper()
        if callable(sync_fn):
            sync_dto = sync_fn(clean)
            if sync_dto is not None:
                scores_dict = sync_dto.scores.model_dump()
                return {**scores_dict, "scores": scores_dict, "ledger": sync_dto.ledger.model_dump()}
        dto = svc.get_ledger(clean)
        if dto is not None:
            scores_dict = dto.model_dump()
            return {**scores_dict, "scores": scores_dict}
        return None
    except Exception as exc:
        logger.debug("Promise scores lookup failed for %s: %s", ticker, exc)
        return None


def _read_analyst_context_snapshot(ticker: str) -> Optional[Dict[str, Any]]:
    """Shared read-only loader for SQLite Wall Street analyst consensus & EPS surprise history."""
    try:
        from contextlib import closing
        from api.db.connection import get_connection
        from api.db.repositories import cache_repository as cache_repo_dao

        cands = _equity_ticker_candidates(ticker)
        data = None
        with closing(get_connection()) as conn:
            for cand in cands:
                data = cache_repo_dao.get_analyst_context_cache(conn, cand)
                if isinstance(data, dict):
                    break
        if not isinstance(data, dict):
            return None
        source_as_of = str(data.get("source_as_of") or "")
        if "synthetic" in source_as_of.lower():
            return None
        raw_hist = data.get("earnings_history")
        if isinstance(raw_hist, list):
            data["earnings_history"] = [
                item for item in raw_hist
                if isinstance(item, dict) and "synthetic" not in json.dumps(item, ensure_ascii=False).lower()
            ]
        return data
    except Exception as exc:
        logger.debug("Analyst context lookup failed for %s: %s", ticker, exc)
        return None


def _read_insider_db_summary_snapshot(
    ticker: str,
    window_days: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Shared read-only loader for audited SQLite Form 4 / yfinance insider activity."""
    try:
        from contextlib import closing
        from datetime import datetime, timedelta, timezone
        from api.db.connection import get_connection

        clean = ticker.strip().upper()
        cands = _equity_ticker_candidates(ticker)
        placeholders = ",".join("?" for _ in cands)
        params: List[Any] = list(cands)
        date_clause = ""
        if window_days is not None and int(window_days) > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=int(window_days))).strftime("%Y-%m-%d")
            date_clause = " AND t.transaction_date >= ?"
            params.append(cutoff)
        with closing(get_connection()) as conn:
            rows = conn.execute(
                f"""
                SELECT
                    t.transaction_id, t.accession_number, t.transaction_date,
                    t.transaction_code, t.shares, t.price_per_share, t.acquired_or_disposed,
                    t.shares_owned_following, t.ownership_nature, t.is_derivative, t.normalized_weight,
                    f.reporting_owner_name, f.reporting_owner_cik, f.officer_title, f.filed_at,
                    f.filing_url, f.is_director, f.is_officer, f.is_ten_percent_owner,
                    f.is_amendment, f.amends_accession_number,
                    (f.raw_xml_payload IS NOT NULL AND TRIM(f.raw_xml_payload) != '') AS has_raw_xml
                FROM sec_insider_transactions t
                JOIN sec_form4_raw_ledger f ON t.accession_number = f.accession_number
                WHERE UPPER(t.ticker) IN ({placeholders}){date_clause}
                ORDER BY t.transaction_date DESC, f.filed_at DESC
                """,
                params,
            ).fetchall()
        if not rows:
            return None

        normalized_rows: List[Dict[str, Any]] = []
        group_codes: Dict[tuple[str, str], set[str]] = {}
        has_form4_xml = False
        has_yf_heuristic = False
        reclassified_zero_buys = 0

        for r in rows:
            acc = str(r["accession_number"] or "")
            raw_code = str(r["transaction_code"] or "").strip().upper()
            px = float(r["price_per_share"] or 0.0)
            sh = float(r["shares"] or 0.0)
            has_xml = bool(r["has_raw_xml"])
            is_yf = acc.startswith("yf_") and not has_xml
            if is_yf:
                has_yf_heuristic = True
            else:
                has_form4_xml = True

            eff_code = raw_code
            if is_yf and raw_code == "P" and px <= 0.0:
                eff_code = "A"
                reclassified_zero_buys += 1

            owner = str(r["reporting_owner_name"] or "Unknown").strip()
            tx_date = str(r["transaction_date"] or "")[:10]
            group_codes.setdefault((owner, tx_date), set()).add(eff_code)
            normalized_rows.append({
                "transaction_id": r["transaction_id"],
                "accession_number": acc,
                "transaction_date": tx_date,
                "filed_at": str(r["filed_at"] or ""),
                "filing_url": str(r["filing_url"] or ""),
                "owner": owner,
                "reporting_owner_cik": str(r["reporting_owner_cik"] or ""),
                "officer_title": str(r["officer_title"] or "").strip(),
                "is_director": bool(r["is_director"]),
                "is_officer": bool(r["is_officer"]),
                "is_ten_percent_owner": bool(r["is_ten_percent_owner"]),
                "is_amendment": bool(r["is_amendment"]),
                "amends_accession_number": r["amends_accession_number"],
                "raw_code": raw_code,
                "effective_code": eff_code,
                "acquired_or_disposed": str(r["acquired_or_disposed"] or "").strip().upper(),
                "shares": sh,
                "price_per_share": px,
                "usd_value": round(sh * px, 2) if (sh > 0 and px > 0) else 0.0,
                "shares_owned_following": r["shares_owned_following"],
                "ownership_nature": r["ownership_nature"],
                "is_derivative": bool(r["is_derivative"]),
                "normalized_weight": r["normalized_weight"],
                "has_raw_xml": has_xml,
                "is_yf": is_yf,
            })

        buy_cnt = 0
        buy_shares = 0.0
        buy_usd = 0.0
        open_sale_cnt = 0
        paired_sale_cnt = 0
        sale_shares = 0.0
        sale_usd = 0.0
        exercise_cnt = 0
        award_cnt = 0
        tax_cnt = 0
        notable: List[Dict[str, Any]] = []
        all_transactions: List[Dict[str, Any]] = []

        for item in normalized_rows:
            c = item["effective_code"]
            sh = item["shares"]
            usd = item["usd_value"]
            codes_same_day = group_codes.get((item["owner"], item["transaction_date"]), set())
            is_paired = bool(c == "S" and ("M" in codes_same_day or "A" in codes_same_day))
            enriched = {**item, "paired_exercise": is_paired}
            all_transactions.append(enriched)
            if c == "P" and item["price_per_share"] > 0.0:
                buy_cnt += 1
                buy_shares += sh
                buy_usd += usd
                notable.append(enriched)
            elif c == "S":
                if is_paired:
                    paired_sale_cnt += 1
                else:
                    open_sale_cnt += 1
                sale_shares += sh
                sale_usd += usd
                notable.append(enriched)
            elif c == "M":
                exercise_cnt += 1
            elif c == "A":
                award_cnt += 1
            elif c == "F":
                tax_cnt += 1

        if has_form4_xml and has_yf_heuristic:
            provenance = "MIXED_FORM4_AND_YFINANCE"
        elif has_form4_xml:
            provenance = "SEC_FORM4_XML"
        else:
            provenance = "YFINANCE_HEURISTIC"

        return {
            "ticker": clean,
            "window_days": int(window_days) if window_days is not None else "ALL",
            "source_provenance": provenance,
            "total_rows": len(normalized_rows),
            "reclassified_zero_dollar_buys": reclassified_zero_buys,
            "open_market_buy_count": buy_cnt,
            "open_market_buy_shares": round(buy_shares, 2),
            "open_market_buy_usd": round(buy_usd, 2),
            "open_market_sale_count": open_sale_cnt,
            "paired_exercise_sale_count": paired_sale_cnt,
            "total_sale_count": open_sale_cnt + paired_sale_cnt,
            "total_sale_shares": round(sale_shares, 2),
            "total_sale_usd": round(sale_usd, 2),
            "exercise_count": exercise_cnt,
            "award_grant_count": award_cnt,
            "tax_withhold_count": tax_cnt,
            "recent_notable": notable,
            "transactions": all_transactions,
        }
    except Exception:
        return None


def _read_offline_portfolio_advisory(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Shared offline reader for PortfolioAdvisoryService quant report (zero live HTTP calls)."""
    export_cache = _EXPORT_READ_CACHE.get()
    cache_key = ("offline_advisory", portfolio_id)
    if export_cache is not None and cache_key in export_cache:
        return export_cache[cache_key]
    try:
        from application.portfolio.advisory_service import PortfolioAdvisoryService
        from tools.macro.adapters.sector_snapshot_adapter import SectorSnapshotStore
        from tools.portfolio.adapters.advisory_vault_adapter import (
            AdvisoryVaultAdapter,
            EquitySidecarAdapter,
            MacroContextAdapter,
        )

        vault_root = _get_vault_path()

        class _DepsPortfolioReader:
            def get_current_portfolio_state(
                self, refresh_prices: bool = False, portfolio_id: str = "default"
            ) -> Any:
                return get_portfolio_service().get_structured_portfolio_state(
                    portfolio_id=portfolio_id,
                    refresh_prices=False,
                )

        class _OfflineMacroContextAdapter(MacroContextAdapter):
            def get_latest_sector_rotation(self) -> Optional[Any]:
                from tools.archivist.runtime_layout import runtime_root_for

                candidate_roots = [
                    runtime_root_for(self.vault_path, create=False) / "sector_rotation",
                    None,
                ]
                for rt_dir in candidate_roots:
                    try:
                        store = SectorSnapshotStore(rt_dir) if rt_dir is not None else SectorSnapshotStore()
                        res = store.latest()
                        if res and res[0] is not None:
                            return res[0]
                    except Exception:
                        continue
                sr_latest = self.vault_path / "30_Knowledge_Base" / "Macroeconomics" / "Sector_Rotation" / "latest.json"
                if sr_latest.exists():
                    try:
                        return json.loads(sr_latest.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                return None

        adv_svc = PortfolioAdvisoryService(
            portfolio_reader=_DepsPortfolioReader(),
            macro_reader=_OfflineMacroContextAdapter(vault_path=vault_root),
            sidecar_reader=EquitySidecarAdapter(vault_path=vault_root),
            vault_port=AdvisoryVaultAdapter(vault_path=vault_root),
            synthesizer_port=None,  # type: ignore[arg-type]
            look_through_service=None,
            policy_reader=_build_confirmed_policy_reader(),
        )
        rep = adv_svc.get_advisory_quant_report(refresh_prices=False, portfolio_id=portfolio_id)
        rr = rep.risk_radar
        cp = rep.cash_plan
        result_payload = {
            "evaluated_at": rep.evaluated_at,
            "data_mode": rep.data_mode.value if hasattr(rep.data_mode, "value") else str(rep.data_mode),
            "total_nav_thb": float(rep.total_nav_thb),
            "risk_radar": {
                "weighted_beta": float(rr.weighted_beta) if rr.weighted_beta is not None else None,
                "total_portfolio_volatility_pct": float(rr.total_portfolio_volatility_pct) if getattr(rr, "total_portfolio_volatility_pct", None) is not None else None,
                "hhi": float(rr.hhi) if rr.hhi is not None else None,
                "effective_holdings_count": float(rr.effective_holdings_count) if rr.effective_holdings_count is not None else None,
                "top_1_weight_pct": float(getattr(rr, "top_1_weight_pct", 0.0) or 0.0),
                "top_3_weight_pct": float(getattr(rr, "top_3_weight_pct", 0.0) or 0.0),
                "concentration_risk_level": getattr(rr, "concentration_risk_level", "LOW"),
                "bucket_active_share_pct": float(rr.bucket_active_share_pct) if getattr(rr, "bucket_active_share_pct", None) is not None else None,
                "drawdown_pct": float(rr.drawdown_pct) if getattr(rr, "drawdown_pct", None) is not None else None,
                "drawdown_posture_tier": getattr(rr, "drawdown_posture_tier", "NORMAL"),
                "unassigned_holdings_nav_pct": float(rr.unassigned_holdings_nav_pct),
            },
            "cash_plan": {
                "cash_thb_available": float(cp.cash_thb_available),
                "cash_usd_available": float(cp.cash_usd_available),
                "usd_thb_fx_rate": float(cp.usd_thb_fx_rate) if cp.usd_thb_fx_rate is not None else None,
                "immediate_deploy_thb": float(cp.immediate_deploy_thb),
                "immediate_deploy_usd": float(cp.immediate_deploy_usd),
                "conditional_limit_order_thb": float(cp.conditional_limit_order_thb),
                "conditional_limit_order_usd": float(cp.conditional_limit_order_usd),
                "fx_conversion_needed_thb": float(cp.fx_conversion_needed_thb),
            },
            "holdings_advisory": [
                {
                    "symbol": h.symbol,
                    "asset_name": getattr(h, "asset_name", None),
                    "asset_type": getattr(h, "asset_type", None),
                    "market": getattr(h, "market", None),
                    "native_currency": getattr(h, "native_currency", None),
                    "evaluation_track": h.evaluation_track.value if hasattr(h.evaluation_track, "value") else str(h.evaluation_track),
                    "bucket_id": h.bucket_id,
                    "bucket_name": h.bucket_name,
                    "current_units": float(h.current_units) if getattr(h, "current_units", None) is not None else None,
                    "current_price_native": float(h.current_price_native) if getattr(h, "current_price_native", None) is not None else None,
                    "current_value_thb": float(h.current_value_thb) if getattr(h, "current_value_thb", None) is not None else None,
                    "current_weight_pct": float(h.current_weight_pct),
                    "target_weight_pct": float(h.target_weight_pct),
                    "weight_drift_pct": float(h.weight_drift_pct),
                    "action_code": h.action_code.value if hasattr(h.action_code, "value") else str(h.action_code),
                    "action_rationale": getattr(h, "action_rationale", None),
                    "rationale": getattr(h, "action_rationale", None),
                    "lot_sizing": dataclasses.asdict(h.lot_sizing) if dataclasses.is_dataclass(getattr(h, "lot_sizing", None)) else getattr(h, "lot_sizing", None),
                    "is_immediate_execution": bool(h.is_immediate_execution),
                    "conditional_buy_zone_min": float(h.conditional_buy_zone_min) if getattr(h, "conditional_buy_zone_min", None) is not None else None,
                    "conditional_buy_zone_max": float(h.conditional_buy_zone_max) if getattr(h, "conditional_buy_zone_max", None) is not None else None,
                    "core_conviction_score": float(h.core_conviction_score) if getattr(h, "core_conviction_score", None) is not None else None,
                    "business_conviction_score": float(h.business_conviction_score) if getattr(h, "business_conviction_score", None) is not None else None,
                    "price_stage": getattr(h, "price_stage", None),
                    "live_upside_12m_pct": float(h.live_upside_12m_pct) if h.live_upside_12m_pct is not None else None,
                    "macro_alignment": h.macro_alignment,
                    "sector_quadrant": h.sector_quadrant,
                    "breached_falsifiers": list(getattr(h, "breached_falsifiers", []) or []),
                    "data_warnings": list(getattr(h, "data_warnings", []) or []),
                    "risk_contribution_pct": float(h.risk_contribution_pct) if getattr(h, "risk_contribution_pct", None) is not None else None,
                    "estimated_friction_bps": float(h.estimated_friction_bps) if getattr(h, "estimated_friction_bps", None) is not None else None,
                    "volatility_pct": float(h.volatility_pct) if getattr(h, "volatility_pct", None) is not None else None,
                    "volatility_source": getattr(h, "volatility_source", None),
                    "is_volatility_estimated": bool(getattr(h, "is_volatility_estimated", False)),
                }
                for h in rep.holdings_advisory
            ],
            "anomaly_warnings": [
                {
                    "guardrail_code": w.guardrail_code,
                    "ticker": w.ticker,
                    "message": w.message,
                    "severity": w.severity,
                }
                for w in rep.anomaly_warnings
            ],
        }
        if export_cache is not None:
            export_cache[cache_key] = result_payload
        return result_payload
    except Exception:
        return None


def _match_ticker_symbol(candidate: str, target: str) -> bool:
    return same_security(candidate, target) or candidate.strip().upper() == target.strip().upper()


def _read_watchlist_item_for_ticker(sym: str) -> Optional[Dict[str, Any]]:
    for item in _read_watchlist_items(portfolio_id="default"):
        if _match_ticker_symbol(str(item.get("symbol", "")), sym):
            return item
    return None


def _read_holding_advisory_for_ticker(sym: str) -> Optional[Dict[str, Any]]:
    adv = _read_offline_portfolio_advisory(portfolio_id="default")
    if not isinstance(adv, dict):
        return None
    for h in (adv.get("holdings_advisory") or []):
        if isinstance(h, dict) and _match_ticker_symbol(str(h.get("symbol", "")), sym):
            return h
    return None


def _read_macro_dashboard_snapshot() -> Optional[Dict[str, Any]]:
    """Shared read-only loader for @Macro dashboard state."""
    try:
        return get_macro_service().dashboard()
    except Exception:
        return None


def _read_live_macro_observables() -> Optional[Dict[str, Any]]:
    """Fail-open parallel loader for live country-separated Macro observables.

    Aggregates live US, Thailand, EU/Global BIS central-bank, and Cross-Border
    market observables from Terminal V2, Thai Hard Data, and Sector Rotation
    services so @Macro Roundtable briefings stay synchronized with Macro Cockpit.
    Never raises and enforces a bounded wall-clock wait so slow upstreams cannot
    stall debate assembly.
    """
    from concurrent.futures import ThreadPoolExecutor, wait as cf_wait
    from tools.market.terminal_v2.domain.calculations import classify_fsi_regime

    try:
        v2 = get_terminal_data_service()
    except Exception:
        v2 = None
    try:
        v1 = get_terminal_service()
    except Exception:
        v1 = None

    def _safe_us_yield_curve() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        yc = v2.get_treasury_yield_curve()
        by_mat = {y.maturity: y.yield_percent for y in (yc.yields or ())}
        return {
            "observation_date": yc.observation_date,
            "y3m": by_mat.get("3 Mo"),
            "y2": by_mat.get("2 Yr"),
            "y10": by_mat.get("10 Yr"),
            "y30": by_mat.get("30 Yr"),
            "spread_10y_2y_bps": yc.spread_10y_2y_bps,
            "spread_10y_3m_bps": yc.spread_10y_3m_bps,
            "source": yc.source,
            "is_stale": bool(yc.is_stale),
            "stale_reason": yc.stale_reason,
        }

    def _safe_us_financial_stress() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        snap = v2.get_financial_stress()
        return {
            "as_of_date": snap.as_of_date,
            "fsi_value": snap.fsi_value,
            "regime": classify_fsi_regime(snap.fsi_value),
            "data_lag_days": snap.data_lag_days,
            "source": snap.source,
            "is_stale": bool(snap.is_stale),
        }

    def _safe_us_sector_rotation() -> Optional[Dict[str, Any]]:
        res = get_sector_rotation_service().latest(timeframe="weekly", tail=1)
        if not isinstance(res, dict):
            return None
        summary = res.get("summary")
        snap = res.get("snapshot")
        if not isinstance(summary, dict):
            return None
        ranked = summary.get("ranked_by_excess_3m") or []
        breadth = summary.get("sector_breadth_3m") or {}
        return {
            "as_of_date": (
                (snap.get("as_of_date") if isinstance(snap, dict) else None)
                or summary.get("rotation_as_of")
                or res.get("expected_session")
            ),
            "freshness": res.get("freshness"),
            "quadrants": summary.get("quadrant_members") or {},
            "top_3m": [
                {"ticker": r.get("ticker"), "excess_return_pp": r.get("excess_return_pp")}
                for r in ranked[:3]
                if isinstance(r, dict)
            ],
            "bottom_3m": [
                {"ticker": r.get("ticker"), "excess_return_pp": r.get("excess_return_pp")}
                for r in ranked[-3:]
                if isinstance(r, dict)
            ],
            "breadth_outperforming": breadth.get("outperforming"),
            "breadth_valid": breadth.get("valid_sectors"),
        }

    def _safe_us_auction(sec_type: str, sec_term: str) -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        snap = v2.get_auction_demand_summary(security_type=sec_type, security_term=sec_term)
        return {
            "security_type": snap.security_type,
            "security_term": snap.security_term,
            "latest_auction_date": snap.latest_auction_date,
            "bid_to_cover": snap.latest_bid_to_cover_ratio,
            "prior_mean_btc": snap.prior_mean_bid_to_cover,
            "demand_delta": snap.demand_delta,
            "high_yield": snap.latest_high_yield,
            "high_investment_rate": snap.latest_high_investment_rate,
            "is_stale": bool(snap.is_stale),
        }

    def _safe_us_national_debt() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        rows = v2.get_treasury_debt(limit=1)
        if not rows:
            return None
        latest = rows[0]
        return {
            "record_date": latest.record_date,
            "total_public_debt_usd": latest.total_public_debt_usd,
            "is_stale": bool(latest.is_stale),
        }

    def _safe_global_crypto_liquidity() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        snap = v2.get_crypto_macro_liquidity()
        return {
            "as_of_date": snap.as_of_date,
            "btc_price_usd": snap.btc_price_usd,
            "btc_change_7d_pct": snap.btc_change_7d_pct,
            "btc_gold_ratio": snap.btc_gold_ratio,
            "stablecoin_total_usd": snap.stablecoin_total_usd,
            "stablecoin_change_30d_pct": snap.stablecoin_change_30d_pct,
            "etf_daily_net_inflow_usd": snap.etf_daily_net_inflow_usd,
            "etf_report_date": getattr(snap, "etf_report_date", "") or "",
            "etf_source": getattr(snap, "etf_source", "") or "",
            "etf_is_partial": bool(getattr(snap, "etf_is_partial", False)),
            "etf_completeness_notes": getattr(snap, "etf_completeness_notes", "") or "",
            "liquidity_regime": snap.liquidity_regime,
            "is_stale": bool(snap.is_stale),
        }

    def _safe_global_gold_cot() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        snap = v2.get_metals_cot(commodity="gold")
        return {
            "as_of_date": snap.as_of_date,
            "net_managed_money": snap.net_managed_money,
            "percentile_52w": snap.percentile_52w,
            "open_interest": snap.open_interest,
            "is_stale": bool(snap.is_stale),
        }

    def _safe_global_commodity_vol() -> Optional[List[Dict[str, Any]]]:
        if v2 is None:
            return None
        snaps = v2.get_all_commodity_volatilities()
        if not snaps:
            return None
        return [
            {
                "symbol": s.index_symbol,
                "underlying": s.underlying_instrument,
                "close_date": s.close_date,
                "iv": s.implied_volatility,
                "percentile_52w": s.percentile_52w,
                "regime": s.regime_label,
                "is_stale": bool(s.is_stale),
            }
            for s in snaps
        ]

    def _safe_th_hard_data() -> Optional[Dict[str, Any]]:
        snap = get_thai_hard_data_service().get_snapshot()
        if not isinstance(snap, dict):
            return None
        records = []
        for rec in (snap.get("records") or []):
            if not isinstance(rec, dict) or rec.get("value") is None:
                continue
            records.append(
                {
                    "series_id": rec.get("series_id"),
                    "value": rec.get("value"),
                    "prev": rec.get("prev"),
                    "unit": rec.get("unit"),
                    "period": rec.get("period"),
                    "observed_at": rec.get("observed_at"),
                    "status": rec.get("status"),
                    "is_verified": bool(rec.get("is_verified")),
                    "source_authority": rec.get("source_authority"),
                }
            )
        return {
            "as_of_date": snap.get("as_of_date"),
            "verified_count": snap.get("verified_count"),
            "total_count": snap.get("total_count"),
            "records": records,
        }

    def _safe_th_yield_curve() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        curve = v2.get_thai_yield_curve()
        by_tenor = {y.tenor: y.yield_percent for y in (curve.yields or ())}
        return {
            "observation_date": curve.observation_date,
            "y1": by_tenor.get("1Y"),
            "y2": by_tenor.get("2Y"),
            "y5": by_tenor.get("5Y"),
            "y10": by_tenor.get("10Y"),
            "y30": by_tenor.get("30Y"),
            "spread_10y_2y_bps": curve.spread_10y_2y_bps,
            "spread_10y_1y_bps": curve.spread_10y_1y_bps,
            "source": curve.source,
            "is_stale": bool(curve.is_stale),
            "stale_reason": curve.stale_reason,
        }

    def _safe_th_public_debt() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        debt = v2.get_thai_public_debt()
        return {
            "reporting_month": debt.reporting_month,
            "debt_to_gdp_pct": debt.debt_to_gdp_pct,
            "total_debt_thb": debt.total_debt_thb,
            "fx_rate_usd_thb": debt.fx_rate_usd_thb,
            "source": debt.source,
            "is_stale": bool(debt.is_stale),
            "stale_reason": debt.stale_reason,
        }

    def _safe_th_retail_gold() -> Optional[Dict[str, Any]]:
        if v1 is None:
            return None
        gold = v1.get_retail_gold()
        return {
            "announced_at": gold.announced_at,
            "revision": gold.revision,
            "bar_buy": gold.bar.buy,
            "bar_sell": gold.bar.sell,
            "ornament_buy": gold.ornament.buy,
            "ornament_sell": gold.ornament.sell,
            "source": gold.source,
            "is_stale": bool(gold.is_stale),
            "stale_reason": gold.stale_reason,
        }

    def _safe_th_set_flow() -> Optional[Dict[str, Any]]:
        if v1 is None:
            return None
        flow = v1.get_investor_flow(market="SET")
        return {
            "as_of": flow.as_of,
            "total_value": flow.total_value,
            "investors": [
                {
                    "investor_type": row.investor_type,
                    "name_en": row.name_en,
                    "net_value": row.net_value,
                }
                for row in (flow.investors or ())
            ],
            "is_stale": bool(flow.is_stale),
            "stale_reason": flow.stale_reason,
        }

    def _safe_th_set_breadth() -> Optional[Dict[str, Any]]:
        if v1 is None:
            return None
        b = v1.get_market_breadth(market="SET")
        return {
            "as_of": b.as_of,
            "gainers": b.gainers,
            "losers": b.losers,
            "unchanged": b.unchanged,
            "is_stale": bool(b.is_stale),
            "stale_reason": b.stale_reason,
        }

    def _safe_th_set_valuation() -> Optional[Dict[str, Any]]:
        if v1 is None:
            return None
        val = v1.get_market_valuation(market="SET")
        return {
            "as_of": val.as_of,
            "pe_ratio": val.pe_ratio,
            "pbv_ratio": val.pbv_ratio,
            "dividend_yield": val.dividend_yield,
            "is_stale": bool(val.is_stale),
            "stale_reason": val.stale_reason,
        }

    def _safe_central_banks() -> Optional[Dict[str, Any]]:
        if v2 is None:
            return None
        snap = v2.get_global_policy_rates()
        return {
            "as_of_date": snap.as_of_date,
            "is_stale": bool(snap.is_stale),
            "spreads_vs_bot_repo": dict(snap.spreads_vs_bot_repo or {}),
            "rates": [
                {
                    "country": r.country,
                    "central_bank": r.central_bank,
                    "currency": r.currency,
                    "rate_value": r.rate_value,
                    "previous_rate": r.previous_rate,
                    "effective_date": r.effective_date,
                    "last_change_date": r.last_change_date,
                }
                for r in (snap.rates or ())
            ],
        }

    tasks = {
        "us_yield_curve": _safe_us_yield_curve,
        "us_financial_stress": _safe_us_financial_stress,
        "us_sector_rotation": _safe_us_sector_rotation,
        "us_auction_10y": lambda: _safe_us_auction("Note", "10-Year"),
        "us_auction_13w": lambda: _safe_us_auction("Bill", "13-Week"),
        "us_national_debt": _safe_us_national_debt,
        "global_crypto_liquidity": _safe_global_crypto_liquidity,
        "global_gold_cot": _safe_global_gold_cot,
        "global_commodity_vol": _safe_global_commodity_vol,
        "th_hard_data": _safe_th_hard_data,
        "th_yield_curve": _safe_th_yield_curve,
        "th_public_debt": _safe_th_public_debt,
        "th_retail_gold": _safe_th_retail_gold,
        "th_set_flow": _safe_th_set_flow,
        "th_set_breadth": _safe_th_set_breadth,
        "th_set_valuation": _safe_th_set_valuation,
        "central_banks": _safe_central_banks,
    }

    results: Dict[str, Any] = {}
    pool = ThreadPoolExecutor(max_workers=14, thread_name_prefix="roundtable-macro-live")
    try:
        future_map = {pool.submit(fn): key for key, fn in tasks.items()}
        done, _ = cf_wait(future_map.keys(), timeout=10.0)
        for fut in done:
            key = future_map[fut]
            try:
                val = fut.result(timeout=0)
                if val is not None:
                    results[key] = val
            except Exception:
                continue
    except Exception:
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if not results:
        return None

    us_block = {
        k: results[src]
        for k, src in (
            ("yield_curve", "us_yield_curve"),
            ("financial_stress", "us_financial_stress"),
            ("sector_rotation", "us_sector_rotation"),
            ("auction_10y_note", "us_auction_10y"),
            ("auction_13w_bill", "us_auction_13w"),
            ("national_debt", "us_national_debt"),
        )
        if src in results
    }
    th_block = {
        k: results[src]
        for k, src in (
            ("hard_data", "th_hard_data"),
            ("yield_curve", "th_yield_curve"),
            ("public_debt", "th_public_debt"),
            ("retail_gold", "th_retail_gold"),
            ("set_flow", "th_set_flow"),
            ("set_breadth", "th_set_breadth"),
            ("set_valuation", "th_set_valuation"),
        )
        if src in results
    }
    global_block = {
        k: results[src]
        for k, src in (
            ("crypto_liquidity", "global_crypto_liquidity"),
            ("gold_cot", "global_gold_cot"),
            ("commodity_vol", "global_commodity_vol"),
        )
        if src in results
    }
    payload: Dict[str, Any] = {}
    if us_block:
        payload["us"] = us_block
    if th_block:
        payload["th"] = th_block
    if global_block:
        payload["global"] = global_block
    if "central_banks" in results:
        payload["central_banks"] = results["central_banks"]
    return payload or None


def _compute_offline_look_through_summary(
    state: Any, portfolio_id: str, total_val: float, stock_cap: StockCap
) -> Optional[Dict[str, Any]]:
    """Read-only offline look-through from cached fund constituents + static master catalog (zero HTTP calls)."""
    if total_val <= 0:
        return None
    try:
        from decimal import Decimal
        from core.portfolio.look_through_calculator import LookThroughCalculator
        from core.portfolio.look_through_models import (
            FundConstituentHolding,
            FundConstituentsDomain,
            FundConstituentSector,
        )
        from tools.portfolio.adapters.thai_fund.master_fund_catalog import find_master_fund
        from tools.portfolio.adapters.thai_fund.pvd_symbol_mapper import resolve_pvd_symbol

        cache_dir_env = os.environ.get("FINNOMENA_CACHE_DIR")
        cache_file = (Path(cache_dir_env) if cache_dir_env else Path("data/cache")) / "finnomena_constituents_cache.json"
        raw_cache: Dict[str, Any] = {}
        if cache_file.exists():
            try:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw_cache = loaded
            except Exception:
                raw_cache = {}
        normalized_cache = {" ".join(str(k).strip().upper().split()): v for k, v in raw_cache.items()}

        fund_map: Dict[str, Any] = {}
        holdings_list = getattr(state, "holdings", ()) or ()
        for h in holdings_list:
            sym = str(getattr(h, "symbol", "") or "").strip().upper()
            asset_type = str(getattr(h, "asset_type", "") or "").strip().upper()
            is_fund = any(k in asset_type for k in ("FUND", "MUTUAL_FUND", "PVD", "RMF", "SSF", "THAIESG", "ETF")) or sym.startswith("PVD_")
            if not is_fund or not sym or sym in fund_map:
                continue

            norm_sym = " ".join(sym.split())
            cached_entry = normalized_cache.get(norm_sym)
            if isinstance(cached_entry, dict) and isinstance(cached_entry.get("data"), dict):
                cd = cached_entry["data"]
                fund_map[sym] = FundConstituentsDomain(
                    fund_id=str(cd.get("fund_id") or sym),
                    symbol=sym,
                    as_of_date=str(cd.get("as_of_date") or ""),
                    master_fund_name=cd.get("master_fund_name"),
                    master_fund_ticker=cd.get("master_fund_ticker"),
                    top_holdings=[
                        FundConstituentHolding(
                            name=str(item.get("name") or ""),
                            percent=Decimal(str(item.get("percent") or 0)),
                            ticker=item.get("ticker"),
                            asset_type=str(item.get("asset_type") or "EQUITY"),
                        )
                        for item in (cd.get("top_holdings") or [])
                        if isinstance(item, dict)
                    ],
                    sector_breakdown=[
                        FundConstituentSector(
                            sector_name_th=str(sec.get("sector_name_th") or ""),
                            sector_name_en=str(sec.get("sector_name_en") or sec.get("sector") or ""),
                            percent=Decimal(str(sec.get("percent") or 0)),
                        )
                        for sec in (cd.get("sector_breakdown") or [])
                        if isinstance(sec, dict)
                    ],
                    asset_allocation={
                        str(ak): Decimal(str(av))
                        for ak, av in (cd.get("asset_allocation") or {}).items()
                    },
                    is_curated=bool(cd.get("is_curated", False)),
                    source_date=cd.get("as_of_date"),
                )
                continue

            resolved_sym, _ = resolve_pvd_symbol(sym)
            master = find_master_fund(resolved_sym) or find_master_fund(sym)
            if master is not None:
                fund_map[sym] = FundConstituentsDomain(
                    fund_id=sym,
                    symbol=sym,
                    as_of_date="",
                    master_fund_name=getattr(master, "master_name", None),
                    master_fund_ticker=getattr(master, "master_ticker", None),
                    top_holdings=[
                        FundConstituentHolding(
                            name=str(cn),
                            percent=Decimal(str(wt)),
                            ticker=str(tk),
                            asset_type="EQUITY",
                        )
                        for tk, cn, wt in (getattr(master, "top_holdings", ()) or ())
                    ],
                    sector_breakdown=[
                        FundConstituentSector(
                            sector_name_th=str(sn),
                            sector_name_en=str(sn),
                            percent=Decimal(str(wt)),
                        )
                        for sn, wt in (getattr(master, "sector_weights", {}) or {}).items()
                    ],
                    asset_allocation={"Equities": Decimal("100")},
                    is_curated=True,
                )

        if not fund_map:
            return None
        lt = LookThroughCalculator.calculate(
            holdings=list(holdings_list),
            fund_constituents_map=fund_map,
            total_nav_thb=Decimal(str(total_val)),
            portfolio_id=portfolio_id,
            stock_cap=stock_cap,
        )
        return {
            "top_overlapped_stocks": [
                {
                    "ticker": getattr(s, "ticker", ""),
                    "company_name": getattr(s, "company_name", ""),
                    "direct_weight_pct": float(getattr(s, "direct_weight_pct", 0) or 0),
                    "indirect_weight_pct": float(getattr(s, "indirect_weight_pct", 0) or 0),
                    "total_weight_pct": float(getattr(s, "total_weight_pct", 0) or 0),
                    "is_cap_breached": bool(getattr(s, "is_cap_breached", False)),
                    "is_hidden_concentration": bool(getattr(s, "is_hidden_concentration", False)),
                }
                for s in (getattr(lt, "top_overlapped_stocks", None) or [])
            ],
            "hidden_concentration_warnings": list(getattr(lt, "hidden_concentration_warnings", None) or []),
            "crowded_sectors": [
                {
                    "sector_name": getattr(sec, "sector_name", ""),
                    "weight_pct": float(getattr(sec, "weight_pct", 0) or 0),
                }
                for sec in (getattr(lt, "sector_exposure", None) or [])
                if getattr(sec, "is_crowded", False)
            ],
        }
    except Exception:
        return None


def _goals_reader(portfolio_id: str = "default") -> List[Dict[str, Any]]:
    """Shared read-only loader for structured financial goals progress."""
    try:
        raw_goals = get_portfolio_service().get_structured_goals(portfolio_id=portfolio_id) or ()
        out_goals: List[Dict[str, Any]] = []
        for g in raw_goals:
            if not isinstance(g, dict):
                continue
            out_goals.append({
                "name": g.get("name"),
                "goal_type": g.get("goal_type"),
                "target_amount_thb": g.get("target_amount_thb"),
                "current_amount_thb": g.get("current_amount_thb"),
                "progress_pct": g.get("progress_pct"),
                "deadline": g.get("deadline"),
                "deadline_days_left": g.get("deadline_days_left"),
                "priority_tier": g.get("priority_tier") or "wants",
                "flexibility": g.get("flexibility") or "none",
                "monthly_savings_thb": g.get("monthly_savings_thb"),
                "required_return_pct": g.get("required_return_pct"),
                "tension_level": g.get("tension_level"),
                "adjustment_levers": g.get("adjustment_levers"),
            })
        return out_goals
    except Exception:
        return []


def _floatify(d: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-wire boundary: Decimal domain values (B2) -> float in read-model dicts."""
    from decimal import Decimal as _Dec

    return {k: (float(v) if isinstance(v, _Dec) else v) for k, v in d.items()}


def _portfolio_state_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Shared read-only loader for structured portfolio state, cash, targets, goals, look-through."""
    try:
        state = get_portfolio_service().get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=False
        )
        if not state:
            return None
        summary = getattr(state, "summary", None)
        total_val = float(getattr(summary, "total_value_thb", 0.0) or 0.0) if summary else 0.0
        total_cost = float(getattr(summary, "total_cost_basis_thb", 0.0) or 0.0) if summary else 0.0
        total_unrealized = float(getattr(summary, "total_unrealized_profit", 0.0) or 0.0) if summary else 0.0
        fx_rates = getattr(state, "fx_rates", {}) or {}
        fx_usd_thb = float(fx_rates.get("USDTHB") or 0.0)

        cash_thb = float(getattr(summary, "cash_thb", 0.0) or 0.0) if summary else 0.0
        cash_thb_only = 0.0
        cash_usd_val_thb = 0.0
        computed_cash_from_holdings = 0.0
        raw_holdings = getattr(state, "holdings", ()) or ()
        holdings = []
        for h in raw_holdings:
            sym = str(getattr(h, "symbol", "") or "").strip()
            asset_type = str(getattr(h, "asset_type", "") or "").strip()
            h_val = float(getattr(h, "market_value_thb", 0.0) or 0.0)
            is_cash_holding = asset_type.lower() == "cash" or sym.upper() in {"CASH_THB", "CASH_USD", "CASH"}
            if is_cash_holding:
                computed_cash_from_holdings += h_val
                if sym.upper() == "CASH_USD":
                    cash_usd_val_thb += h_val
                else:
                    cash_thb_only += h_val
            weight_pct = round((h_val / total_val * 100.0), 2) if total_val > 0 else None
            if sym.upper() == "CASH_USD":
                currency = "USD"
            elif sym.upper() == "CASH_THB":
                currency = "THB"
            elif getattr(h, "avg_cost_usd", None) is not None:
                currency = "USD"
            elif getattr(h, "avg_cost_thb", None) is not None:
                currency = "THB"
            elif getattr(h, "current_price_usd", None) is not None:
                currency = "USD"
            else:
                currency = "THB"
            holdings.append(_floatify({
                "symbol": sym,
                "company_name": getattr(h, "company_name", None),
                "asset_type": asset_type or None,
                "currency": currency,
                "units": getattr(h, "units", 0),
                "avg_cost": getattr(h, "avg_cost_usd", None) or getattr(h, "avg_cost_thb", None) or getattr(h, "avg_cost", None),
                "current_price_thb": getattr(h, "current_price_thb", None),
                "current_price_usd": getattr(h, "current_price_usd", None),
                "fx_rate": getattr(h, "fx_rate", None),
                "market_value_thb": h_val,
                "current_weight_pct": weight_pct,
                "unrealized_pnl_percent": getattr(h, "unrealized_pnl_percent", None),
                "accumulated_dividend_thb": getattr(h, "accumulated_dividend_thb", None),
                "accumulated_dividend_native": getattr(h, "accumulated_dividend_native", None),
                "upcoming_dividend_thb": getattr(h, "upcoming_dividend_thb", None),
                "upcoming_dividend_native": getattr(h, "upcoming_dividend_native", None),
                "dividend_rounds": [
                    r.model_dump() if hasattr(r, "model_dump") else r
                    for r in (getattr(h, "dividend_rounds", None) or [])
                ],
                "dividend_source": getattr(h, "dividend_source", None),
                "pe_ratio": getattr(h, "pe_ratio", None),
                "eps": getattr(h, "eps", None),
                "payout_ratio": getattr(h, "payout_ratio", None),
                "market_cap_value": getattr(h, "market_cap_value", None),
                "dividend_per_share": getattr(h, "dividend_per_share", None),
                "dividend_yield": getattr(h, "dividend_yield", None),
                "bucket_id": getattr(h, "bucket_id", None),
            }))

        if cash_thb <= 0.0 and computed_cash_from_holdings > 0.0:
            cash_thb = computed_cash_from_holdings
        holdings.sort(key=lambda item: float(item.get("market_value_thb") or 0.0), reverse=True)
        cash_pct = round((cash_thb / total_val * 100.0), 2) if total_val > 0 else None

        alloc_targets = [
            {
                "bucket_id": getattr(t, "bucket_id", ""),
                "name": getattr(t, "name", ""),
                "target_percent": float(getattr(t, "target_percent", 0.0) or 0.0),
            }
            for t in (getattr(state, "allocation_targets", ()) or ())
        ]
        stock_cap = resolve_stock_cap(_confirmed_axis_reader(portfolio_id))
        lt_summary = _compute_offline_look_through_summary(state, portfolio_id, total_val, stock_cap)

        out: Dict[str, Any] = {
            "total_value_thb": total_val,
            "total_cost_basis_thb": total_cost,
            "total_unrealized_profit_thb": total_unrealized,
            "cash_thb": round(cash_thb, 2),
            "cash_thb_only": round(cash_thb_only, 2),
            "cash_usd_val_thb": round(cash_usd_val_thb, 2),
            "cash_pct": cash_pct,
            "fx_usd_thb": fx_usd_thb if fx_usd_thb > 0 else None,
            "holdings": holdings,
            "allocation_targets": alloc_targets,
            "watchlist_items": _read_watchlist_items(portfolio_id),
            "goals_progress": _goals_reader(portfolio_id),
            "single_stock_cap_pct": float(stock_cap.pct),
            "single_stock_cap_is_investors_own": stock_cap.is_investors_own,
        }
        if lt_summary:
            out["look_through_summary"] = lt_summary
        return out
    except Exception:
        return None


def _confirmed_axis_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    try:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        return ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory()).get_confirmed_investment_axis(
            portfolio_id
        )
    except Exception:
        return None


def _financial_context_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    try:
        fc = get_financial_context_service().get_financial_context(portfolio_id)
        return dataclasses.asdict(fc) if fc is not None else None
    except Exception:
        return None


def _bucket_policy_reader(portfolio_id: str = "default") -> Optional[List[Dict[str, Any]]]:
    try:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        uow_factory = SqliteInvestorRuntimeUowFactory()
        scope = f"portfolio:{portfolio_id}"
        with uow_factory.open() as uow:
            snap = uow.planning.get_confirmed_snapshot(scope, "bucket_policy")
            if snap:
                b = snap.get("buckets") or snap.get("purpose_buckets")
                if b:
                    return b
    except Exception:
        pass
    try:
        p_state = get_portfolio_service().get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=False
        )
        if p_state:
            snap = getattr(p_state, "accepted_policy_snapshot", None)
            if isinstance(snap, dict):
                b = snap.get("purpose_buckets") or snap.get("buckets")
                if b:
                    return b
            pol = getattr(p_state, "allocation_policy", None)
            if isinstance(pol, dict):
                b = pol.get("purpose_buckets") or pol.get("buckets")
                if b:
                    return b
            targets = getattr(p_state, "allocation_targets", None)
            if targets:
                return [
                    {
                        "id": getattr(t, "bucket_id", ""),
                        "name": getattr(t, "name", ""),
                        "target_pct": float(getattr(t, "target_percent", 0.0) or 0.0),
                    }
                    for t in targets
                ]
    except Exception:
        pass
    return None


def _investor_essence_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    try:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        uow_factory = SqliteInvestorRuntimeUowFactory()
        with uow_factory.open() as uow:
            snap = uow.planning.get_confirmed_snapshot("workspace", "investor_essence")
        if not isinstance(snap, dict):
            return None
        claims = []
        for c in (snap.get("accepted_claims") or []):
            if isinstance(c, dict):
                txt = str(c.get("effective_text") or c.get("final_text") or c.get("text") or "").strip()
                if txt:
                    claims.append({
                        "text": txt,
                        "source_kind": c.get("source_kind"),
                        "fit_rating": c.get("fit_rating"),
                    })
        return {
            "statement": snap.get("statement") or "",
            "accepted_claims": claims,
            "unresolved_topics": list(snap.get("unresolved_topics") or []),
            "confirmed_at_iso": snap.get("confirmed_at_iso"),
            "content_hash": snap.get("content_hash") or "",
        }
    except Exception:
        return None


def _resolve_candidate_symbols(ticker: str, market: str = "US") -> tuple[str, List[str]]:
    """Resolve canonical ticker + provider symbol aliases (.BK for TH) offline."""
    clean_ticker = ticker.strip().upper()
    clean_mkt = (market or "US").strip().upper()
    symbols_to_try: List[str] = [clean_ticker]
    try:
        resolved = get_asset_resolver().resolve(clean_ticker)
        if resolved and getattr(resolved, "provider_symbol", None):
            psym = str(resolved.provider_symbol).strip().upper()
            if psym and psym not in symbols_to_try:
                symbols_to_try.insert(0, psym)
        if resolved and getattr(resolved, "market", None) and not market:
            clean_mkt = str(resolved.market).strip().upper()
    except Exception:
        pass
    if clean_mkt == "TH" and not is_thai_listing_symbol(clean_ticker):
        bk = with_thai_suffix(clean_ticker)
        if bk not in symbols_to_try:
            symbols_to_try.append(bk)
    return clean_mkt, symbols_to_try


def _read_offline_cached_financials(ticker: str, market: str = "US") -> Optional[Dict[str, Any]]:
    """Shared offline reader for SQLite FinancialStatementsDTO v6 cache (zero HTTP calls)."""
    try:
        from api.config import get_state_db_path
        from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
        from tools.market.terminal_v2.application.cache import serialize_cache_object

        clean_mkt, symbols_to_try = _resolve_candidate_symbols(ticker, market)

        env_db = os.getenv("WEBUI_STATE_DB_PATH")
        raw_dbs = [Path(env_db)] if env_db else [Path(get_state_db_path()), Path("data/webui_state.db")]

        read_errors: List[str] = []
        seen_dbs: set[str] = set()
        for db_path in raw_dbs:
            key = str(db_path.resolve()) if db_path.exists() else str(db_path)
            if key in seen_dbs or not db_path.is_file():
                continue
            seen_dbs.add(key)
            adapter = SQLiteCacheAdapter(db_path=str(db_path))
            for sym in symbols_to_try:
                try:
                    entry = adapter.get_read_only(clean_mkt, sym)
                    if entry is not None and getattr(entry, "statements", None) is not None:
                        return serialize_cache_object(entry.statements)
                except Exception as exc:
                    read_errors.append(f"{db_path.name}: {exc}")
        if read_errors:
            raise ValueError("Failed to read retained financials: " + "; ".join(read_errors))
    except Exception as exc:
        raise RuntimeError(f"Failed to read retained financials for {ticker}: {exc}") from exc
    return None


def _read_cached_ohlcv_snapshot(ticker: str, market: str = "US") -> Optional[Dict[str, Any]]:
    """Shared offline reader for cached OHLCVResponseDTO telemetry (zero HTTP calls)."""
    try:
        from datetime import datetime, timezone

        cache_lock = getattr(_OHLCV_SERVICE, "_cache_lock", None)
        cache_store = getattr(_OHLCV_SERVICE, "_cache", None)
        if cache_lock is None or not isinstance(cache_store, dict):
            return None

        _, symbols_to_try = _resolve_candidate_symbols(ticker, market)
        best_entry = None
        best_ts = -1.0
        with cache_lock:
            for sym in symbols_to_try:
                prefix = f"{sym}:"
                for k, val in cache_store.items():
                    if not isinstance(k, str) or not k.upper().startswith(prefix):
                        continue
                    if isinstance(val, tuple) and len(val) == 2:
                        cached_at, dto = val
                        if isinstance(cached_at, (int, float)) and cached_at >= best_ts and dto is not None:
                            best_ts = float(cached_at)
                            best_entry = dto

        if best_entry is None:
            return None

        candles = getattr(best_entry, "candles", None) or []
        latest_candle = candles[-1] if candles else None
        latest_date = None
        if latest_candle is not None and getattr(latest_candle, "timestamp", None) is not None:
            latest_date = datetime.fromtimestamp(
                int(latest_candle.timestamp) / 1000, tz=timezone.utc
            ).strftime("%Y-%m-%d")
        price_as_of = getattr(best_entry, "price_as_of", None) or latest_date
        cur_price = getattr(best_entry, "current_price", None)
        if cur_price is None and latest_candle is not None:
            cur_price = getattr(latest_candle, "close", None)
        pivots = getattr(best_entry, "pivot_levels", None)
        if pivots is not None and hasattr(pivots, "model_dump"):
            pivots = pivots.model_dump()
        latest_candle_dict = (
            latest_candle.model_dump()
            if latest_candle is not None and hasattr(latest_candle, "model_dump")
            else None
        )
        return {
            "analysis_price": cur_price,
            "current_price": cur_price,
            "analysis_price_as_of": price_as_of,
            "price_source": f"ohlcv_cache:{getattr(best_entry, 'provider_name', 'yfinance')}",
            "latest_ohlcv_date": latest_date or price_as_of,
            "price_change": getattr(best_entry, "price_change", None),
            "price_change_pct": getattr(best_entry, "price_change_pct", None),
            "week52_high": getattr(best_entry, "week52_high", None),
            "week52_low": getattr(best_entry, "week52_low", None),
            "week52_coverage_calendar_days": getattr(best_entry, "week52_coverage_calendar_days", 0),
            "currency": getattr(best_entry, "currency", None),
            "requested_range": getattr(best_entry, "requested_range", None),
            "interval": getattr(best_entry, "interval", None),
            "bar_count": len(candles),
            "pivot_levels": pivots,
            "pivot_period": getattr(best_entry, "pivot_period", None),
            "pivot_as_of": getattr(best_entry, "pivot_as_of", None),
            "latest_candle": latest_candle_dict,
            "price_sync_status": "cached_offline",
        }
    except Exception:
        return None


def _read_portfolio_overview_for_export(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Combine offline portfolio state and risk/cash advisory summary for export parity."""
    state = _portfolio_state_reader(portfolio_id=portfolio_id)
    adv = _read_offline_portfolio_advisory(portfolio_id=portfolio_id)
    if state is None and adv is None:
        return None
    out: Dict[str, Any] = dict(state or {})
    if isinstance(adv, dict):
        out["advisory_summary"] = {
            "evaluated_at": adv.get("evaluated_at"),
            "data_mode": adv.get("data_mode"),
            "total_nav_thb": adv.get("total_nav_thb"),
            "risk_radar": adv.get("risk_radar"),
            "cash_plan": adv.get("cash_plan"),
            "anomaly_warnings": adv.get("anomaly_warnings") or [],
        }
    return out


def _read_investor_essence_bundle(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Combine confirmed @Essence statement, 8-section axis, financial context, and bucket policy."""
    essence = _investor_essence_reader(portfolio_id)
    confirmed_axis = _confirmed_axis_reader(portfolio_id)
    financial_context = _financial_context_reader(portfolio_id)
    bucket_policy = _bucket_policy_reader(portfolio_id)
    if not any((essence, confirmed_axis, financial_context, bucket_policy)):
        return None
    return {
        "investor_essence": essence,
        "confirmed_axis": confirmed_axis,
        "financial_context": financial_context,
        "bucket_policy": bucket_policy,
    }


def _warm_macro_observables_cache(*, force: bool = False) -> None:
    """Populate Terminal V2/V1 shared market cache with live macro feeds before NotebookLM export.

    Runs all independent keyless institutional feeds concurrently with a bounded wall-clock
    budget so NotebookLM bundles contain live US, Thailand, EU/Global BIS, Commodity, and
    Crypto Liquidity observables instead of empty `status: missing` placeholders.
    Skips automatically under pytest unless `force=True` so offline unit tests never hit the network.
    """
    if not force and os.getenv("PYTEST_CURRENT_TEST"):
        return

    from concurrent.futures import ThreadPoolExecutor, wait as cf_wait
    from tools.market.terminal_v2.bootstrap import get_shared_market_cache

    try:
        v2 = get_terminal_data_service()
    except Exception:
        v2 = None
    try:
        v1 = get_terminal_service()
    except Exception:
        v1 = None
    cache = get_shared_market_cache()

    def _warm_crypto_liquidity() -> None:
        if v2 is None:
            return
        snap = v2.get_crypto_macro_liquidity()
        if snap is not None:
            cache.set("macro:crypto_liquidity", snap, ttl_seconds=900.0)

    tasks: List[Callable[[], Any]] = []
    if v2 is not None:
        tasks.extend([
            v2.get_treasury_yield_curve,
            v2.get_financial_stress,
            lambda: v2.get_metals_cot(commodity="gold"),
            lambda: v2.get_metals_cot(commodity="silver"),
            v2.get_reference_rates,
            v2.get_global_policy_rates,
            v2.get_all_commodity_volatilities,
            lambda: v2.get_auction_demand_summary(security_type="Note", security_term="10-Year"),
            lambda: v2.get_auction_demand_summary(security_type="Bill", security_term="13-Week"),
            lambda: v2.get_treasury_auctions(limit=10),
            lambda: v2.get_treasury_debt(limit=5),
            v2.get_thai_yield_curve,
            v2.get_thai_public_debt,
            v2.get_thai_fund_asset_allocation,
            v2.get_thai_bond_market_stats,
            v2.get_thai_corporate_bond_issuance,
            _warm_crypto_liquidity,
            lambda: v2.get_spot_etf_flows(asset="ETH"),
            lambda: v2.get_prediction_markets(limit=30),
        ])
    if v1 is not None:
        tasks.extend([
            v1.get_retail_gold,
            lambda: v1.get_investor_flow(market="SET"),
            lambda: v1.get_market_valuation(market="SET"),
            lambda: v1.get_market_breadth(market="SET"),
        ])
    if not tasks:
        return

    pool = ThreadPoolExecutor(max_workers=14, thread_name_prefix="nlm-macro-warm")
    try:
        futures = [pool.submit(fn) for fn in tasks]
        done, _ = cf_wait(futures, timeout=12.0)
        for fut in done:
            try:
                fut.result(timeout=0)
            except Exception:
                continue
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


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

    vault_root = _get_vault_path()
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
            return get_thai_hard_data_service().get_snapshot()
        except Exception:
            return None

    return MacroNotebookLMExportService(
        corpus_reader=MacroCorpusAdapter(
            vault_path=vault_root,
            sector_dir=sector_dir_arg,
            digest_provider=_read_daily_digest_snapshot,
            weekly_digest_provider=_read_weekly_digest_snapshot,
            cache_warmer=_warm_macro_observables_cache,
            hard_data_provider=_read_evaluated_thailand_hard_data,
        ),
        bundle_builder=MacroExportBundleBuilder(),
        repo=SqliteMacroExportRepositoryAdapter(),
        dispatcher=_JobQueueDispatchAdapter(queue),
        pipeline=NotebookLMResearchExportPipelineAdapter(),
    )


def get_equity_notebooklm_export_service(
    request: Request,
) -> "EquityNotebookLMExportService":
    """Dependency provider for EquityNotebookLMExportService."""
    queue = getattr(request.app.state, "notebooklm_job_queue", None)
    return build_equity_notebooklm_export_service(queue=queue)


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

    def _get_portfolio_holding(sym: str):
        try:
            svc = get_portfolio_service()
            state = svc.get_structured_portfolio_state(refresh_prices=False)
            if not state or not getattr(state, "holdings", None):
                return None

            target_holding = None
            for h in state.holdings:
                if _match_ticker_symbol(str(getattr(h, "symbol", "")), sym):
                    target_holding = h
                    break

            if not target_holding or getattr(target_holding, "units", 0) <= 0:
                return _floatify({
                    "is_held": False,
                    "units": 0.0,
                    "avg_cost": None,
                    "current_price_thb": getattr(target_holding, "current_price_thb", None) if target_holding else None,
                    "current_price_usd": getattr(target_holding, "current_price_usd", None) if target_holding else None,
                    "unrealized_pnl_pct": None,
                    "current_weight_pct": 0.0,
                    "bucket_id": getattr(target_holding, "bucket_id", None) if target_holding else None,
                    "company_name": getattr(target_holding, "company_name", None) if target_holding else None,
                    "market_value_thb": 0.0,
                    "position_action_hint": getattr(target_holding, "position_action_hint", None) if target_holding else None,
                })

            total_val = float(getattr(state.summary, "total_value_thb", 0.0) or 0.0) if state.summary else 0.0
            market_val = float(getattr(target_holding, "market_value_thb", 0.0) or 0.0)
            weight_pct = round((market_val / total_val * 100.0), 2) if total_val > 0 else 0.0
            avg_cost = getattr(target_holding, "avg_cost_usd", None) or getattr(target_holding, "avg_cost_thb", None)
            pnl_pct = getattr(target_holding, "unrealized_pnl_percent", None)

            return _floatify({
                "is_held": True,
                "units": float(getattr(target_holding, "units", 0.0)),
                "avg_cost": float(avg_cost) if avg_cost is not None else None,
                "current_price_thb": getattr(target_holding, "current_price_thb", None),
                "current_price_usd": getattr(target_holding, "current_price_usd", None),
                "fx_rate": getattr(target_holding, "fx_rate", None),
                "unrealized_pnl_pct": float(pnl_pct) if pnl_pct is not None else None,
                "current_weight_pct": float(weight_pct),
                "bucket_id": getattr(target_holding, "bucket_id", None),
                "company_name": getattr(target_holding, "company_name", None),
                "market_value_thb": float(market_val or 0.0),
                "accumulated_dividend_thb": getattr(target_holding, "accumulated_dividend_thb", None),
                "accumulated_dividend_native": getattr(target_holding, "accumulated_dividend_native", None),
                "upcoming_dividend_thb": getattr(target_holding, "upcoming_dividend_thb", None),
                "upcoming_dividend_native": getattr(target_holding, "upcoming_dividend_native", None),
                "dividend_rounds": [
                    r.model_dump() if hasattr(r, "model_dump") else r
                    for r in (getattr(target_holding, "dividend_rounds", None) or [])
                ],
                "dividend_source": getattr(target_holding, "dividend_source", None),
                "pe_ratio": getattr(target_holding, "pe_ratio", None),
                "eps": getattr(target_holding, "eps", None),
                "payout_ratio": getattr(target_holding, "payout_ratio", None),
                "market_cap_value": getattr(target_holding, "market_cap_value", None),
                "dividend_per_share": getattr(target_holding, "dividend_per_share", None),
                "dividend_yield": getattr(target_holding, "dividend_yield", None),
                "position_action_hint": getattr(target_holding, "position_action_hint", None),
            })
        except Exception as exc:
            logger.debug("Portfolio holding lookup failed for %s: %s", sym, exc)
            return None

    def _to_export_dict(val: Any) -> Any:
        from enum import Enum
        if isinstance(val, Enum):
            return val.value
        if dataclasses.is_dataclass(val):
            return {k: _to_export_dict(v) for k, v in dataclasses.asdict(val).items()}
        if isinstance(val, dict):
            return {str(k): _to_export_dict(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_to_export_dict(v) for v in val]
        return val

    def _parse_json_field(raw: Any) -> Any:
        if isinstance(raw, (dict, list)):
            return raw
        if isinstance(raw, str) and raw.strip():
            try:
                return json.loads(raw)
            except Exception:
                return raw
        return raw

    def _extract_payload(item: Dict[str, Any]) -> Any:
        if item.get("payload") is not None:
            return item["payload"]
        if "payload_json" in item:
            return _parse_json_field(item.get("payload_json"))
        return item.get("payload")

    def _read_thesis_history_snapshot(sym: str) -> List[Dict[str, Any]]:
        try:
            from tools.thesis.thesis_file_store import ThesisFileStore
            store = ThesisFileStore()
            out: List[Dict[str, Any]] = []
            seen_keys: set[tuple[str, Any]] = set()
            for cand in _equity_ticker_candidates(sym):
                if not store._get_ticker_json_path(cand).is_file():
                    continue
                claims = store.load_claims(cand) or []
                for c in claims:
                    d = _to_export_dict(c)
                    k = (str(d.get("claim_id") or ""), d.get("version"))
                    if k in seen_keys:
                        continue
                    seen_keys.add(k)
                    out.append(d)
            return out
        except Exception as exc:
            logger.debug("Thesis history lookup failed for %s: %s", sym, exc)
            return []

    def _read_pit_ledger_snapshot(sym: str) -> Any:
        try:
            from tools.market.pit_fundamentals_ledger import get_default_pit_dir
            pit_dir = get_default_pit_dir()
            for cand in _equity_ticker_candidates(sym):
                p = pit_dir / f"{cand}.json"
                if p.is_file():
                    return json.loads(p.read_text(encoding="utf-8"))
            return None
        except Exception as exc:
            logger.debug("PIT ledger lookup failed for %s: %s", sym, exc)
            return None

    def _read_dcf_evaluations_snapshot(sym: str) -> List[Dict[str, Any]]:
        try:
            from contextlib import closing
            from api.db.connection import get_connection
            from api.db.repositories.dcf_repository import list_dcf_evaluations_by_ticker
            cands = _equity_ticker_candidates(sym)
            out: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()
            with closing(get_connection()) as conn:
                for cand in cands:
                    rows = list_dcf_evaluations_by_ticker(conn, cand, limit=None)
                    for r in rows:
                        d = dict(r)
                        eid = str(d.get("evaluation_id") or "")
                        if eid and eid in seen_ids:
                            continue
                        if eid:
                            seen_ids.add(eid)
                        d["scenarios"] = _parse_json_field(d.get("scenarios_json"))
                        d["corporate_action_evidence"] = _parse_json_field(d.get("corporate_action_evidence_json"))
                        d["input_snapshot"] = _parse_json_field(d.get("input_snapshot_json"))
                        out.append(d)
            out.sort(key=lambda x: (str(x.get("evaluated_at") or ""), float(x.get("created_at") or 0.0)), reverse=True)
            return out
        except Exception as exc:
            logger.debug("DCF evaluations lookup failed for %s: %s", sym, exc)
            return []

    def _read_estimate_records_snapshot(sym: str) -> List[Dict[str, Any]]:
        try:
            from contextlib import closing
            from api.db.connection import get_connection
            from api.db.repositories.institutional_ledger_repository import list_estimate_records
            with closing(get_connection()) as conn:
                rows = list_estimate_records(conn)
            out: List[Dict[str, Any]] = []
            for r in rows:
                row_tick = str(r.get("ticker") or "").strip().upper()
                if not row_tick or not _match_ticker_symbol(row_tick, sym):
                    continue
                item = dict(r)
                item["payload"] = _extract_payload(item)
                out.append(item)
            return out
        except Exception as exc:
            logger.debug("Estimate records lookup failed for %s: %s", sym, exc)
            return []

    def _read_catalyst_ledger_snapshot(sym: str) -> Optional[Dict[str, Any]]:
        try:
            from contextlib import closing
            from api.db.connection import get_connection
            from api.db.repositories.institutional_ledger_repository import (
                list_catalyst_revisions,
                list_catalyst_assessments,
            )
            cands = _equity_ticker_candidates(sym)
            with closing(get_connection()) as conn:
                catalysts = list_catalyst_revisions(conn)
                assessments = list_catalyst_assessments(conn)
            matched_ids: set[str] = set()
            for c in catalysts:
                eid = str(c.get("entity_id") or "").strip().upper()
                ctick = str(c.get("ticker") or "").strip().upper()
                lclaim = str(c.get("linked_claim_id") or "").strip().upper()
                if (
                    (eid and _match_ticker_symbol(eid, sym))
                    or (ctick and _match_ticker_symbol(ctick, sym))
                    or any(f"-{cand}-" in lclaim for cand in cands)
                ):
                    if c.get("catalyst_id"):
                        matched_ids.add(str(c["catalyst_id"]))
            # A catalyst remains one event even if ticker/link metadata changes
            # in later revisions. Retain its entire history once any version matches.
            matched_catalysts: List[Dict[str, Any]] = []
            for catalyst in catalysts:
                if str(catalyst.get("catalyst_id") or "") in matched_ids:
                    item = dict(catalyst)
                    item["payload"] = _extract_payload(item)
                    matched_catalysts.append(item)
            matched_assessments: List[Dict[str, Any]] = []
            for a in assessments:
                if str(a.get("catalyst_id") or "") in matched_ids:
                    item = dict(a)
                    item["payload"] = _extract_payload(item)
                    matched_assessments.append(item)
            if not matched_catalysts and not matched_assessments:
                return None
            return {
                "catalysts": matched_catalysts,
                "assessments": matched_assessments,
            }
        except Exception as exc:
            raise RuntimeError(f"Failed to read retained catalyst ledger for {sym}: {exc}") from exc

    def _read_roundtable_sessions_snapshot(sym: str) -> List[Dict[str, Any]]:
        try:
            from contextlib import closing
            from api.db.connection import get_connection
            from api.db.repositories.roundtable_repository import (
                list_roundtable_sessions_by_ticker,
                get_roundtable_turns,
            )
            clean = sym.strip().upper()
            out: List[Dict[str, Any]] = []
            with closing(get_connection()) as conn:
                sessions = list_roundtable_sessions_by_ticker(conn, clean, limit=None)
                for s in sessions:
                    s_dict = _to_export_dict(s)
                    s_dict["decision_playbook"] = _parse_json_field(s_dict.get("decision_playbook_json"))
                    s_dict["frozen_packet"] = _parse_json_field(s_dict.get("frozen_packet_json"))
                    s_dict.pop("frozen_packet_json", None)
                    turns = get_roundtable_turns(conn, s.session_id)
                    s_dict["turns"] = [_to_export_dict(t) for t in turns]
                    out.append(s_dict)
            return out
        except Exception as exc:
            logger.debug("Roundtable sessions lookup failed for %s: %s", sym, exc)
            return []

    def _read_earnings_call_runs_snapshot(sym: str) -> List[Dict[str, Any]]:
        try:
            from contextlib import closing
            from api.db.connection import get_connection
            from api.db.repositories.earnings_call_repository import list_runs_by_ticker
            cands = _equity_ticker_candidates(sym)
            out: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()
            with closing(get_connection()) as conn:
                for cand in cands:
                    runs = list_runs_by_ticker(conn, cand, limit=None)
                    for r in runs:
                        d = _to_export_dict(r)
                        rid = str(d.get("run_id") or "")
                        if rid and rid in seen_ids:
                            continue
                        if rid:
                            seen_ids.add(rid)
                        out.append(d)
            out.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
            return out
        except Exception as exc:
            logger.debug("Earnings call runs lookup failed for %s: %s", sym, exc)
            return []

    class _ScopedExportCorpusReader:
        """Scope a per-capture memo cache around capture_snapshot without cross-request staleness."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def capture_snapshot(self, ticker: str, market: str = "US") -> Any:
            token = _EXPORT_READ_CACHE.set({})
            try:
                return self._inner.capture_snapshot(ticker, market=market)
            finally:
                _EXPORT_READ_CACHE.reset(token)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    return EquityNotebookLMExportService(
        corpus_reader=_ScopedExportCorpusReader(EquityCorpusAdapter(
            portfolio_provider=_get_portfolio_holding,
            holding_advisory_provider=_read_holding_advisory_for_ticker,
            watchlist_provider=_read_watchlist_item_for_ticker,
            active_thesis_provider=_read_active_thesis_snapshot,
            thesis_exceptions_provider=lambda sym: _read_thesis_pending_exceptions(sym) or [],
            position_review_provider=_read_equity_position_review,
            promise_scores_provider=_read_promise_scores_snapshot,
            analyst_context_provider=_read_analyst_context_snapshot,
            insider_db_provider=_read_insider_db_summary_snapshot,
            financials_provider=_read_offline_cached_financials,
            portfolio_overview_provider=_read_portfolio_overview_for_export,
            essence_provider=_read_investor_essence_bundle,
            macro_context_provider=_read_macro_dashboard_snapshot,
            digest_provider=_read_daily_digest_snapshot,
            weekly_digest_provider=_read_weekly_digest_snapshot,
            ohlcv_provider=_read_cached_ohlcv_snapshot,
            thesis_history_provider=_read_thesis_history_snapshot,
            pit_ledger_provider=_read_pit_ledger_snapshot,
            dcf_evaluations_provider=_read_dcf_evaluations_snapshot,
            estimate_records_provider=_read_estimate_records_snapshot,
            catalyst_ledger_provider=_read_catalyst_ledger_snapshot,
            roundtable_sessions_provider=_read_roundtable_sessions_snapshot,
            earnings_call_runs_provider=_read_earnings_call_runs_snapshot,
        )),
        bundle_builder=EquityExportBundleBuilder(),
        repo=SqliteEquityExportRepositoryAdapter(),
        dispatcher=_JobQueueDispatchAdapter(queue),
        pipeline=NotebookLMEquityExportPipelineAdapter(),
    )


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

    vault_path = _get_vault_path()
    return PvdNotebookLMExportService(
        corpus_reader=PvdCorpusReaderAdapter(
            pvd_service=get_pvd_allocation_service(),
            sidecar_port=_build_pvd_sidecar_cache_adapter(vault_path),
            intel_reader=PvdResearchIntelAdapter(vault_path=vault_path),
        ),
        bundle_builder=PvdExportBundleBuilder(),
        repo=JsonPvdExportRepositoryAdapter(),
        dispatcher=_JobQueueDispatchAdapter(queue),
        pipeline=NotebookLMPvdExportPipelineAdapter(),
    )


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
    )


def get_thesis_synthesis_service():
    """Dependency provider for ThesisSynthesisApplicationService."""
    from application.thesis.thesis_synthesis_service import ThesisSynthesisApplicationService
    from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    from typing import Any, Dict, Optional

    vault_path = _get_vault_path()
    sidecar_adapter = EquitySidecarAdapter(vault_path=vault_path)

    def _sidecar_reader(ticker: str) -> Optional[Dict[str, Any]]:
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
    import json
    from api.db.adapters import SqliteAdvisorSessionRepositoryAdapter
    from application.manager.manager_chat_service import ManagerChatService
    from tools.hermes_bridge.gemini_stream_engine import (
        GeminiStreamEngine,
        run_readonly_subagents_sync,
    )
    from tools.hermes_bridge.trinity_mcp_server import (
        set_advisory_provider,
        set_calendar_provider,
        set_digest_provider,
        set_equity_promises_provider,
        set_equity_report_provider,
        set_essence_buckets_provider,
        set_fund_compare_provider,
        set_fund_performance_provider,
        set_kanban_routine_provider,
        set_look_through_provider,
        set_macro_provider,
        set_opportunity_provider,
        set_portfolio_provider,
        set_research_job_dispatcher,
        set_sandbox_adapter,
        set_save_vault_provider,
        set_screener_provider,
        set_search_vault_provider,
        set_session_search_provider,
        set_morning_pm_review_provider,
        set_stock_theses_provider,
        set_subagent_runner_provider,
        set_thesis_synthesizer_provider,
        set_batch_thesis_synthesizer_provider,
    )

    from tools.market.ticker_resolver import resolve_equity_ticker

    def _resolve_known_ticker(raw: str) -> str:
        clean = (raw or "").strip()
        if not clean:
            return ""
        known = None
        try:
            known = get_equity_query_service().list_latest()
        except Exception:
            known = None
        return resolve_equity_ticker(clean, known_records=known)

    def _dispatch_research(ticker: str, research_type: str) -> str:
        clean_ticker = _resolve_known_ticker(ticker)
        r_type = (research_type or "").strip().lower()
        flow_map = {
            "news_youtube": "news_youtube",
            "news_funnel": "news_funnel",
            "notebooklm": "notebooklm",
        }
        flow = flow_map.get(r_type, "manager")
        if clean_ticker:
            instruction = f"วิเคราะห์หุ้น {clean_ticker} แบบละเอียด"
        elif flow == "news_youtube":
            instruction = "ดึงและสรุปข่าวเศรษฐกิจ/YouTube ล่าสุด"
        elif flow == "news_funnel":
            instruction = "คัดกรองข่าวสำคัญเข้า News Funnel"
        elif flow == "notebooklm":
            instruction = "สร้าง Podcast สรุปภาพรวมการลงทุนด้วย NotebookLM"
        else:
            instruction = "วิเคราะห์ภาพรวมเศรษฐกิจมหภาค"

        card_id = None
        kanban_svc = None
        try:
            kanban_svc = get_kanban_service()
            card, _ = kanban_svc.create_card(
                title=instruction,
                flow=flow,
                prompt=instruction,
                scope="both",
            )
            card_id = getattr(card, "card_id", None)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Failed to create kanban card during research dispatch: %s", exc)
            card_id = None

        active_queue = None
        if request is not None and hasattr(request.app.state, "job_queue") and request.app.state.job_queue:
            active_queue = request.app.state.job_queue
        elif _GLOBAL_APP_JOB_QUEUE is not None:
            active_queue = _GLOBAL_APP_JOB_QUEUE

        approval_meta = {
            "title": instruction,
            "ticker": clean_ticker or None,
            "research_type": r_type or flow,
        }

        if active_queue is not None:
            job_id = active_queue.dispatch(
                instruction=instruction,
                card_id=card_id,
                flow=flow,
                scope="both",
                require_approval=True,
                approval_metadata=approval_meta,
            )
        else:
            from api.jobs import JobQueue, default_run_fn
            q = JobQueue(run_fn=default_run_fn)
            job_id = q.dispatch(
                instruction=instruction,
                card_id=card_id,
                flow=flow,
                scope="both",
                require_approval=True,
                approval_metadata=approval_meta,
            )

        if card_id and kanban_svc:
            try:
                kanban_svc.move_card(card_id, "approval", job_id=job_id)
            except Exception as exc:
                import logging
                logging.getLogger(__name__).warning("Failed to move card %s to approval: %s", card_id, exc)

        return job_id

    # The data functions below let failures reach their tool, which logs them and answers "Error: ...".
    # A failure must never read as "no risk found" or as an answer made up in its place.
    def _get_macro_data() -> str:
        dash = get_macro_service().dashboard()
        if not dash:
            return "ยังไม่มีบทวิเคราะห์ภาพรวมเศรษฐกิจในระบบ"
        return json.dumps(dash, ensure_ascii=False, indent=2, default=str)

    def _get_portfolio_data() -> str:
        svc = get_portfolio_service()
        state = svc.get_structured_portfolio_state(refresh_prices=False)
        summary = state.summary
        holdings_summary = []
        for h in state.holdings[:12]:
            holdings_summary.append({
                "symbol": h.symbol,
                "asset_type": getattr(h, "asset_type", "equity"),
                "units": float(getattr(h, "units", 0) or 0),
                "current_price_thb": float(getattr(h, "current_price_thb", 0) or 0),
                "current_price_usd": float(getattr(h, "current_price_usd", 0) or 0) if getattr(h, "current_price_usd", None) is not None else None,
                "market_value_thb": float(getattr(h, "market_value_thb", 0) or 0),
                "unrealized_pnl_pct": float(getattr(h, "unrealized_pnl_percent", 0) or 0) if getattr(h, "unrealized_pnl_percent", None) is not None else None,
                "bucket_id": getattr(h, "bucket_id", None),
            })
        return json.dumps({
            "currency": "THB",
            "total_value_thb": float(summary.total_value_thb) if summary else 0.0,
            "total_cost_basis_thb": float(summary.total_cost_basis_thb) if summary else 0.0,
            "unrealized_profit_thb": float(summary.total_unrealized_profit) if summary else 0.0,
            "realized_profit_ytd_thb": float(summary.total_realized_profit_ytd) if summary else 0.0,
            "top_holdings": holdings_summary,
            "holdings_count": len(state.holdings),
        }, ensure_ascii=False, indent=2)

    def _fund_data_gaps() -> list[str]:
        """What is not known about the stocks inside the funds, in words Hermes can pass on."""
        try:
            coverage = get_fund_look_through_service().get_portfolio_look_through(portfolio_id="default").coverage
            if coverage is None:
                raise RuntimeError("no coverage")
        except Exception as exc:
            logger.warning("Could not look through the funds: %s", exc)
            return ["อ่านหุ้นในกองทุนไม่สำเร็จ จึงยังบอกไม่ได้ว่าหุ้นหรือ sector ใดกระจุกตัวเมื่อรวมกองทุน"]
        if coverage.total_fund_value_thb <= 0:
            return []
        gaps = []
        if coverage.fund_fetch_coverage < 100:
            gaps.append(f"อ่านข้อมูลกองทุนได้ {coverage.fund_fetch_coverage:.0f}% ของเงินในกองทุน ความเสี่ยงกระจุกตัวอาจสูงกว่าที่เห็น")
        if coverage.security_look_through_coverage < 100:
            gaps.append(f"กองทุนเปิดเผยหุ้นที่ถือราว {coverage.security_look_through_coverage:.0f}% ของเงินในกองทุน ยอดจริงของหุ้นแต่ละตัวอาจสูงกว่านี้")
        return gaps

    def _get_advisory_data() -> str:
        adv_dto = get_portfolio_advisory_service().get_portfolio_advisory(portfolio_id="default")
        if not adv_dto:
            raise RuntimeError("portfolio advisory returned no result")
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        # The advisory goes on without data it cannot read, so what was missing is added here.
        data_gaps = _fund_data_gaps()
        try:
            axis = ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory()).read_investment_axis("default")
        except Exception as exc:
            logger.warning("Could not read the investor's rules for the advisory answer: %s", exc)
            axis = None
            data_gaps.append("อ่านหลักลงทุนของผู้ใช้ไม่สำเร็จ แผนนี้จึงใช้เพดานหุ้นเดียวค่าเริ่มต้นของระบบ")
        stock_cap = resolve_stock_cap(axis)
        return json.dumps({
            "advisory_status": "active",
            "portfolio_id": "default",
            "evaluated_at": adv_dto.evaluated_at,
            "total_nav_thb": adv_dto.total_nav_thb,
            "cash_plan": adv_dto.cash_plan.model_dump() if adv_dto.cash_plan else None,
            "risk_radar": adv_dto.risk_radar.model_dump() if adv_dto.risk_radar else None,
            "holdings_count": len(adv_dto.holdings_advisory),
            "single_stock_cap_pct": stock_cap.pct,
            "cap_is_investors_own": stock_cap.is_investors_own,
            "anomalies_count": len(adv_dto.anomaly_warnings),
            "anomalies": [f"{w.ticker}: {w.message}" for w in adv_dto.anomaly_warnings],
            "holdings_left_out": [f"{q.symbol}: {q.reason}" for q in adv_dto.quarantined_holdings],
            "data_gaps": data_gaps,
        }, ensure_ascii=False, indent=2, default=str)

    def _get_opportunity_data() -> str:
        found = get_portfolio_opportunity_service().get_opportunities(portfolio_id="default")
        gaps = [*found.missing_requirements, *found.warnings]
        if not found.candidates and found.snapshot_meta.get("look_through_coverage_pct", 0) < 100:
            return f"Error: ยังหาหุ้นไม่ได้ เพราะข้อมูลไม่ครบ ({'; '.join(gaps)})"
        if not found.candidates:
            return "ไม่มีหุ้นในกองทุนของพอร์ต และยังไม่มีหุ้นที่เคยวิเคราะห์"
        answer = {
            "stocks": [
                {
                    "symbol": c.candidate.symbol,
                    "company_name": c.candidate.company_name,
                    "composite_score": c.composite_score,
                    "valuation_upside_pct": c.valuation_upside_pct,
                    "valuation_method": c.target_price_basis,
                    "is_actionable": c.is_actionable,
                }
                for c in found.candidates[:5]
            ],
            "total_found": len(found.candidates),
            "warnings": gaps,
        }
        return json.dumps(answer, ensure_ascii=False, indent=2, default=str)

    def _get_calendar_data() -> str:
        stocks = get_portfolio_calendar_service().get_calendar(portfolio_id="default")
        economy = get_economic_calendar_service().get_calendar()
        return json.dumps(
            {
                "economic_events_next_60_days": [e for e in economy["events"] if 0 <= e["days_until"] <= 60],
                "economic_sources_not_up_to_date": [s for s in economy["sources"] if s["status"] != "current"],
                "stock_events": [e for e in stocks["events"] if e["days_until"] >= 0],
                "stocks_not_read": stocks["tickers_failed"],
            },
            ensure_ascii=False, indent=2, default=str,
        )

    def _get_digest_data() -> str:
        res = get_digest_service().get_daily_digest()
        if res.get("has_digest") and res.get("digest"):
            return json.dumps(res["digest"], ensure_ascii=False, indent=2, default=str)
        return "ยังไม่มีสรุป Daily Digest สำหรับวันนี้"

    def _get_equity_report_data(ticker: str) -> str:
        resolved = _resolve_known_ticker(ticker)
        candidates = [resolved] if resolved else []
        raw_upper = (ticker or "").strip().upper()
        if raw_upper and raw_upper not in candidates:
            candidates.append(raw_upper)

        eq_svc = get_equity_query_service()
        for cand in candidates:
            detail = eq_svc.get_detail(cand)
            if detail and isinstance(detail, dict):
                quant = detail.get("quant_signals")
                quant_summary = None
                if isinstance(quant, dict):
                    ams = quant.get("atomic_market_snapshot") if isinstance(quant.get("atomic_market_snapshot"), dict) else {}
                    dcf = quant.get("dcf_result") if isinstance(quant.get("dcf_result"), dict) else {}
                    dcf_base = ((dcf.get("scenarios") or {}).get("base") or {}) if isinstance(dcf.get("scenarios"), dict) else {}
                    rdcf = quant.get("reverse_dcf_result") if isinstance(quant.get("reverse_dcf_result"), dict) else {}
                    scorecard = quant.get("deterministic_scorecard") if isinstance(quant.get("deterministic_scorecard"), dict) else {}
                    piotroski = quant.get("piotroski_breakdown") if isinstance(quant.get("piotroski_breakdown"), dict) else {}
                    dupont = quant.get("dupont_breakdown") if isinstance(quant.get("dupont_breakdown"), dict) else {}
                    gaap_om = quant.get("gaap_operating_margin")
                    gaap_om_val = gaap_om.get("value_pct") if isinstance(gaap_om, dict) else gaap_om
                    candidate_summary = {
                        "current_price": quant.get("current_price") if quant.get("current_price") is not None else (ams.get("current_price") if ams.get("current_price") is not None else quant.get("raw_analysis_price")),
                        "market_cap": quant.get("market_cap") if quant.get("market_cap") is not None else ams.get("market_cap"),
                        "pe_ratio": quant.get("pe_ratio"),
                        "forward_pe": quant.get("forward_pe"),
                        "pb_ratio": quant.get("pb_ratio"),
                        "ev_ebitda": quant.get("ev_ebitda"),
                        "roe_pct": quant.get("roe_pct") if quant.get("roe_pct") is not None else dupont.get("roe_pct"),
                        "roic_pct": quant.get("roic_pct"),
                        "revenue_growth_yoy_pct": quant.get("revenue_growth_yoy_pct") if quant.get("revenue_growth_yoy_pct") is not None else quant.get("revenue_growth_yoy"),
                        "net_income_growth_yoy_pct": quant.get("net_income_growth_yoy_pct"),
                        "gaap_operating_margin_pct": gaap_om_val if gaap_om_val is not None else quant.get("operating_margin"),
                        "fcf_yield_pct": quant.get("fcf_yield_pct"),
                        "fcf_margin_pct": quant.get("fcf_margin_pct"),
                        "fcf_cagr_3y": quant.get("fcf_cagr_3y"),
                        "ocf_to_net_income": quant.get("ocf_to_net_income"),
                        "net_debt_ebitda": quant.get("net_debt_ebitda"),
                        "de_ratio_pct": quant.get("de_ratio_pct"),
                        "current_ratio": quant.get("current_ratio"),
                        "dividend_yield_pct": quant.get("dividend_yield_pct"),
                        "net_shareholder_yield_pct": quant.get("net_shareholder_yield_pct"),
                        "piotroski_f_score": piotroski.get("f_score"),
                        "dcf_fair_value": quant.get("dcf_fair_value") if quant.get("dcf_fair_value") is not None else dcf_base.get("target_price"),
                        "rdcf_intrinsic_value_today": rdcf.get("intrinsic_value_today"),
                        "rdcf_target_price_12m": rdcf.get("target_price_12m"),
                        "rdcf_upside_12m_pct": rdcf.get("upside_12m_pct"),
                        "rdcf_mos_entry_price_today": rdcf.get("mos_entry_price_today"),
                        "margin_of_safety_pct": quant.get("margin_of_safety_pct") if quant.get("margin_of_safety_pct") is not None else (rdcf.get("current_margin_of_safety_pct") if rdcf.get("current_margin_of_safety_pct") is not None else dcf_base.get("margin_of_safety_pct")),
                        "market_implied_growth_pct": rdcf.get("market_implied_growth_pct"),
                        "action_stance": scorecard.get("action_stance") or quant.get("recommendation"),
                        "core_conviction_score": scorecard.get("core_conviction_score"),
                        "verdict": quant.get("verdict") or rdcf.get("valuation_verdict") or dcf.get("valuation_verdict"),
                    }
                    for legacy_k in ("revenue_growth_yoy", "operating_margin", "free_cash_flow", "recommendation"):
                        if legacy_k in quant and quant[legacy_k] is not None:
                            candidate_summary[legacy_k] = quant[legacy_k]
                    quant_summary = {k: v for k, v in candidate_summary.items() if v is not None}
                payload: dict[str, Any] = {
                    "ticker": detail.get("ticker", cand),
                    "company_name": detail.get("company_name", cand),
                    "analysis_date": detail.get("analysis_date"),
                    "evaluated_at": detail.get("evaluated_at"),
                    "composite_score": detail.get("composite_score"),
                    "market_sentiment": detail.get("market_sentiment"),
                    "base_case_summary": detail.get("base_case_summary"),
                    "narrative_analysis": detail.get("narrative_analysis"),
                    "thesis_delta": detail.get("thesis_delta"),
                }
                if quant_summary:
                    payload["quant_signals_summary"] = quant_summary
                payload["quant_signals"] = quant
                return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        target_label = resolved or raw_upper or ticker
        return f"ไม่พบบทวิเคราะห์ของหุ้น {target_label} ในฐานข้อมูล"

    def _get_equity_promises_data(ticker: str) -> str:
        import dataclasses

        def read_promises() -> Any:
            ledger = get_promise_service().get_ledger(resolved)
            return ledger.model_dump() if ledger else None

        def read_review() -> Any:
            review = get_position_review_service().run_position_review(resolved)
            return dataclasses.asdict(review) if review else None

        resolved = _resolve_known_ticker(ticker) or ticker.strip().upper()
        found: dict[str, Any] = {}
        failed: dict[str, str] = {}
        for part, read in (("promise_scores", read_promises), ("position_review", read_review)):
            try:
                if (value := read()) is not None:
                    found[part] = value
            except Exception as exc:
                logger.warning("Could not read %s of %s: %s", part, resolved, exc)
                failed[part] = str(exc)
        if not found and failed:
            raise RuntimeError("; ".join(f"{part}: {reason}" for part, reason in failed.items()))
        if not found:
            return f"ไม่พบข้อมูลคำสัญญาของผู้บริหารหรือ Thesis ของหุ้น {resolved} ในระบบ จึงยังบอกไม่ได้ว่ามีสัญญาณผิดสัญญาหรือไม่"
        answer = {"ticker": resolved, **found}
        if failed:
            answer["could_not_read"] = failed
        return json.dumps(answer, ensure_ascii=False, indent=2, default=str)

    def _get_look_through_data() -> str:
        dto = get_fund_look_through_service().get_portfolio_look_through_dto(portfolio_id="default")
        if not dto:
            raise RuntimeError("fund look-through returned no result")
        return json.dumps({**dto.model_dump(), "data_gaps": _fund_data_gaps()}, ensure_ascii=False, indent=2, default=str)

    def _get_fund_performance_data(symbol: str, timeframe: str = "3Y") -> str:
        from application.portfolio.fund_performance_ports import (
            FundDataUnavailableError,
            FundNotFoundError,
        )
        tf = str(timeframe or "3Y").upper()
        if tf not in ("3M", "6M", "YTD", "1Y", "3Y", "5Y", "MAX"):
            tf = "3Y"
        try:
            perf_svc = get_fund_performance_service()
            dto = perf_svc.get_fund_performance_dto(
                symbol=symbol,
                timeframe=tf,  # type: ignore[arg-type]
                portfolio_id="default",
            )
            payload = dto.model_dump(exclude={"nav_series"})
            return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        except (FundNotFoundError, FundDataUnavailableError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            return f"Error: ไม่สามารถดึงผลตอบแทนกองทุน '{symbol}' ได้ ({exc})"

    def _compare_mutual_funds_data(symbols: list[str], timeframe: str = "3Y") -> str:
        from application.portfolio.fund_performance_ports import (
            FundCompareValidationError,
            FundDataUnavailableError,
            FundNotFoundError,
        )
        tf = str(timeframe or "3Y").upper()
        if tf not in ("3M", "6M", "YTD", "1Y", "3Y", "5Y", "MAX"):
            tf = "3Y"
        try:
            perf_svc = get_fund_performance_service()
            dto = perf_svc.compare_funds_dto(
                symbols=symbols,
                timeframe=tf,  # type: ignore[arg-type]
                portfolio_id="default",
            )
            payload = dto.model_dump(exclude={"normalized_series"})
            return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        except (FundCompareValidationError, FundNotFoundError, FundDataUnavailableError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            return f"Error: ไม่สามารถเปรียบเทียบกองทุนได้ ({exc})"

    def _get_essence_buckets_data() -> str:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        policy = ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory())
        axis = policy.read_investment_axis("default")
        buckets = policy.read_bucket_policy("default")
        bucket_alloc, _ = get_portfolio_service().get_structured_bucket_allocation(portfolio_id="default")
        answer = {
            "confirmed_axis": axis,
            "bucket_policy": buckets,
            "current_bucket_allocation": bucket_alloc,
        }
        if not axis:
            answer["note"] = "ผู้ใช้ยังไม่ได้ยืนยันหลักลงทุน"
        return json.dumps(answer, ensure_ascii=False, indent=2, default=str)

    def _get_screener_data(tickers: list[str]) -> str:
        eq_svc = get_equity_query_service()
        resolved_tickers = [_resolve_known_ticker(t) or t for t in tickers[:8]]
        results = []
        missing = []
        for t in resolved_tickers:
            det = eq_svc.get_detail(t)
            if not isinstance(det, dict) or not det:
                missing.append(t)
                continue
            results.append({
                "ticker": det.get("ticker", t),
                "company_name": det.get("company_name", t),
                "composite_score": det.get("composite_score"),
                "market_sentiment": det.get("market_sentiment"),
                "quant_signals": det.get("quant_signals"),
            })
        if not results:
            return f"ยังเปรียบเทียบไม่ได้ เพราะไม่มีบทวิเคราะห์ของ {', '.join(missing)} ในระบบ"
        return json.dumps({"stocks": results, "not_analyzed": missing}, ensure_ascii=False, indent=2, default=str)

    def _search_vault_data(query: str) -> str:
        from tools.archivist.search import search_all_memories

        return str(search_all_memories.invoke({"keyword": query}))

    def _save_vault_data(title: str, content: str) -> str:
        try:
            from tools.archivist.writer import save_memory
            res = save_memory.invoke({
                "title": title,
                "content": content,
                "folder_path": "30_Knowledge_Base/Advisor_Notes",
                "tags": ["advisor", "insight"],
                "entity_type": "advisor_note",
            })
            return f"บันทึกลงใน Vault เรียบร้อยแล้ว: {res}"
        except Exception as exc:
            return f"ไม่สามารถบันทึกลง Vault ได้: {exc}"

    set_research_job_dispatcher(_dispatch_research)
    set_macro_provider(_get_macro_data)
    set_portfolio_provider(_get_portfolio_data)
    set_advisory_provider(_get_advisory_data)
    set_opportunity_provider(_get_opportunity_data)
    set_calendar_provider(_get_calendar_data)
    set_digest_provider(_get_digest_data)
    set_equity_report_provider(_get_equity_report_data)
    set_equity_promises_provider(_get_equity_promises_data)
    set_look_through_provider(_get_look_through_data)
    set_fund_performance_provider(_get_fund_performance_data)
    set_fund_compare_provider(_compare_mutual_funds_data)
    set_essence_buckets_provider(_get_essence_buckets_data)
    set_screener_provider(_get_screener_data)
    set_search_vault_provider(_search_vault_data)
    set_save_vault_provider(_save_vault_data)

    def _get_morning_delta_data() -> str:
        try:
            svc = get_pm_review_service()
            packet = svc.build_morning_packet()
            return json.dumps(packet.to_dict(), ensure_ascii=False, indent=2, default=str)
        except Exception as exc:
            return f"ไม่สามารถดึงข้อมูล Morning Delta ได้: {exc}"

    def _get_stock_theses_data(ticker: str = "") -> str:
        try:
            svc = get_thesis_service()
            clean = _resolve_known_ticker(ticker) if ticker.strip() else ""
            if clean:
                t = svc.get_active_thesis(clean)
                if t:
                    return json.dumps(t.to_dict(), ensure_ascii=False, indent=2, default=str)
                return f"ไม่พบ Thesis สำหรับหุ้น {clean}"
            theses = svc.list_active_theses()
            return json.dumps([t.to_dict() for t in theses], ensure_ascii=False, indent=2, default=str)
        except Exception as exc:
            return f"ไม่สามารถดึงข้อมูล Theses ได้: {exc}"

    def _synthesize_thesis_data(ticker: str, dry_run: bool = False) -> str:
        try:
            synth = get_thesis_synthesis_service()
            res = synth.synthesize_thesis_for_ticker(ticker=ticker, dry_run=dry_run)
            return json.dumps(res, ensure_ascii=False, indent=2, default=str)
        except Exception as exc:
            return f"ไม่สามารถสังเคราะห์ Thesis ได้: {exc}"

    def _batch_synthesize_theses_data(portfolio_id: str = "default", dry_run: bool = False) -> str:
        try:
            synth = get_thesis_synthesis_service()
            res = synth.batch_synthesize_portfolio_theses(portfolio_id=portfolio_id, dry_run=dry_run)
            return json.dumps(res, ensure_ascii=False, indent=2, default=str)
        except Exception as exc:
            return f"ไม่สามารถรัน Batch สังเคราะห์ Theses ได้: {exc}"

    repo = SqliteAdvisorSessionRepositoryAdapter()
    sandbox = _get_shared_sandbox_adapter()
    set_sandbox_adapter(sandbox)

    def _search_advisor_sessions_data(
        query: str, limit: int = 6, exclude_session_id: Optional[str] = None
    ) -> str:
        try:
            hits = repo.search_messages(
                query=query, limit=limit, exclude_session_id=exclude_session_id
            )
            if not hits:
                return f"ไม่พบบทสนทนาในอดีตที่เกี่ยวข้องกับ '{query}'"
            return json.dumps(hits, ensure_ascii=False, indent=2, default=str)
        except Exception as exc:
            return f"ไม่สามารถค้นหาประวัติการสนทนาได้: {exc}"

    def _get_kanban_routine_data(filter_mode: str = "all") -> str:
        mode = (filter_mode or "all").strip().lower()
        payload: dict[str, Any] = {}
        try:
            if mode in ("all", "kanban"):
                cards = get_kanban_service().list_cards()
                payload["kanban_cards"] = [
                    {
                        "id": c.card_id,
                        "title": c.title,
                        "column": getattr(c, "column_name", getattr(c, "column", "")),
                        "ticker": getattr(c, "ticker", ""),
                        "job_type": getattr(c, "job_type", ""),
                        "updated_at": str(getattr(c, "updated_at", "")),
                    }
                    for c in cards[:30]
                ]
            if mode in ("all", "routines"):
                routines = get_routine_monitor_service().list_all_routine_records()
                payload["routines"] = [
                    r.to_dict() if hasattr(r, "to_dict") else vars(r)
                    for r in routines[:25]
                ]
            if mode in ("all", "catalysts"):
                exceptions = get_catalyst_service().scan_exceptions()
                payload["catalyst_exceptions"] = [
                    e.to_dict() if hasattr(e, "to_dict") else vars(e)
                    for e in exceptions[:20]
                ]
            return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        except Exception as exc:
            return f"ไม่สามารถดึงข้อมูล Kanban/Routines ได้: {exc}"

    def _run_subagents_data(tasks: list[dict[str, str]], read_only_tools: list[Any]) -> str:
        aux_model = sandbox.get_config().default_model
        return run_readonly_subagents_sync(tasks, read_only_tools, model_name=aux_model)

    set_morning_pm_review_provider(_get_morning_delta_data)
    set_stock_theses_provider(_get_stock_theses_data)
    set_thesis_synthesizer_provider(_synthesize_thesis_data)
    set_batch_thesis_synthesizer_provider(_batch_synthesize_theses_data)
    set_session_search_provider(_search_advisor_sessions_data)
    set_kanban_routine_provider(_get_kanban_routine_data)
    set_subagent_runner_provider(_run_subagents_data)

    stream_engine = GeminiStreamEngine(sandbox_adapter=sandbox)
    return ManagerChatService(
        session_repo=repo,
        sandbox_adapter=sandbox,
        stream_engine=stream_engine,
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
