"""What is stored about one stock and about the day: digests, watchlist, theses, promises, analysts."""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, List, Optional

from api.composition.entrance import wiring
from core.logger import get_logger
from core.portfolio.security_identity import is_thai_listing_symbol, same_security, symbol_lookup_variants, with_thai_suffix

logger = get_logger(__name__)


def _unwrap_digest_response(res: Any) -> Optional[Dict[str, Any]]:
    if isinstance(res, dict) and res.get("has_digest") and res.get("digest"):
        return res["digest"]
    if isinstance(res, dict) and res.get("digest"):
        return res["digest"]
    return res if isinstance(res, dict) and res else None


def _read_daily_digest_snapshot() -> Optional[Dict[str, Any]]:
    """Shared read-only loader for the latest @Digest snapshot."""
    try:
        res = wiring().get_digest_service().get_daily_digest()
        return wiring()._unwrap_digest_response(res)
    except Exception:
        return None


def _read_weekly_digest_snapshot() -> Optional[Dict[str, Any]]:
    """Shared read-only loader for the latest weekly @Digest snapshot."""
    try:
        res = wiring().get_digest_service().get_weekly_digest()
        return wiring()._unwrap_digest_response(res)
    except Exception:
        return None


def _read_macro_dashboard_snapshot() -> Optional[Dict[str, Any]]:
    """Shared read-only loader for @Macro dashboard state."""
    try:
        return wiring().get_macro_service().dashboard()
    except Exception:
        return None


def _resolve_candidate_symbols(ticker: str, market: str = "US") -> tuple[str, List[str]]:
    """Resolve canonical ticker + provider symbol aliases (.BK for TH) offline."""
    clean_ticker = ticker.strip().upper()
    clean_mkt = (market or "US").strip().upper()
    symbols_to_try: List[str] = [clean_ticker]
    try:
        resolved = wiring().get_asset_resolver().resolve(clean_ticker)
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


def _equity_ticker_candidates(ticker: str, market: str = "") -> List[str]:
    """Return ordered unique symbol candidates (canonical, provider alias, bare, .BK)."""
    clean = (ticker or "").strip().upper()
    if not clean:
        return []
    clean_mkt, resolved = wiring()._resolve_candidate_symbols(clean, market=market or "")
    out: List[str] = []
    for cand in [*resolved, *symbol_lookup_variants(clean, clean_mkt)]:
        norm = str(cand or "").strip().upper()
        if norm and norm not in out:
            out.append(norm)
    return out


def _match_ticker_symbol(candidate: str, target: str) -> bool:
    return same_security(candidate, target) or candidate.strip().upper() == target.strip().upper()


def _read_equity_position_review(ticker: str, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Shared read-only loader for structured single-stock PositionReviewReport."""
    svc = wiring().get_position_review_service()
    for cand in wiring()._equity_ticker_candidates(ticker):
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
        wl_state = wiring().get_portfolio_service().get_structured_watchlist(portfolio_id=portfolio_id)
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


def _read_watchlist_item_for_ticker(sym: str) -> Optional[Dict[str, Any]]:
    for item in wiring()._read_watchlist_items(portfolio_id="default"):
        if wiring()._match_ticker_symbol(str(item.get("symbol", "")), sym):
            return item
    return None


def _read_active_thesis_snapshot(ticker: str) -> Optional[Dict[str, Any]]:
    """Shared read-only loader for active structured thesis claim and falsifiers."""
    svc = wiring().get_thesis_service()
    for cand in wiring()._equity_ticker_candidates(ticker):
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
        for cand in wiring()._equity_ticker_candidates(ticker):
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
        svc = wiring().get_promise_service()
        sync_fn = getattr(svc, "get_sync_response", None)
        for cand in wiring()._equity_ticker_candidates(ticker):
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

        cands = wiring()._equity_ticker_candidates(ticker)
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
