"""Accounts and prices that were fetched before."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from api.composition.entrance import wiring


def _read_offline_cached_financials(ticker: str, market: str = "US") -> Optional[Dict[str, Any]]:
    """Shared offline reader for SQLite FinancialStatementsDTO v6 cache (zero HTTP calls)."""
    try:
        from api.config import get_state_db_path
        from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
        from tools.market.terminal_v2.application.cache import serialize_cache_object

        clean_mkt, symbols_to_try = wiring()._resolve_candidate_symbols(ticker, market)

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

        cache_lock = getattr(wiring()._OHLCV_SERVICE, "_cache_lock", None)
        cache_store = getattr(wiring()._OHLCV_SERVICE, "_cache", None)
        if cache_lock is None or not isinstance(cache_store, dict):
            return None

        _, symbols_to_try = wiring()._resolve_candidate_symbols(ticker, market)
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
