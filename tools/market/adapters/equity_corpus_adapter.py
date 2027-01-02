"""Equity Corpus Adapter — Reader for all retained Equity knowledge and stored market data.

Hexagonal Architecture Invariant:
Implements EquityCorpusReaderPort. Operates as a driven adapter in tools/ reading
from the Obsidian Vault, sqlite note catalog, in-memory/disk terminal cache, and portfolio state.
Does NOT invoke upstream live network providers or trigger background jobs.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from application.equity.notebooklm_export_ports import (
    EquityCorpusReaderPort,
    EquityCorpusSnapshot,
)
from schemas.analysis_fields import Fields, fields_of_detail
from tools._sqlite import state_db_path
from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
from tools.market.notebooklm_history import analysis_fingerprint
from tools.market.terminal_v2.application.cache import serialize_cache_object
from core.portfolio.security_identity import bare_symbol, is_thai_listing_symbol, symbol_lookup_variants, with_thai_suffix

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_serialize_cache_object = serialize_cache_object


def _derive_from_options(clean_ticker: str, analysis: Fields, options_chain: Any, max_pain: Any) -> Tuple[Any, Any]:
    """Max pain and put/call ratios from the contracts, when no cache holds them."""
    put_call_ratios = None
    if options_chain and (max_pain is None or put_call_ratios is None):
        try:
            from tools.market.terminal_v2.domain.calculations import (
                calculate_max_pain,
                calculate_put_call_ratios,
            )
            from tools.market.terminal_v2.domain.models import OptionContract

            raw_contracts = options_chain.get("contracts") if isinstance(options_chain, dict) else None
            if isinstance(raw_contracts, list) and raw_contracts:
                contracts: List[OptionContract] = []
                for rc in raw_contracts:
                    if isinstance(rc, OptionContract):
                        contracts.append(rc)
                    elif (
                        isinstance(rc, dict)
                        and rc.get("expiry")
                        and rc.get("strike") is not None
                        and rc.get("side")
                    ):
                        contracts.append(
                            OptionContract(
                                occ_symbol=str(rc.get("occ_symbol") or ""),
                                underlying=str(rc.get("underlying") or clean_ticker),
                                expiry=str(rc.get("expiry")),
                                strike=float(rc.get("strike")),
                                side=str(rc.get("side")),
                                open_interest=int(rc.get("open_interest") or 0),
                                volume=int(rc.get("volume") or 0),
                                bid=rc.get("bid"),
                                ask=rc.get("ask"),
                                last_price=rc.get("last_price"),
                                implied_volatility=rc.get("implied_volatility"),
                                delta=rc.get("delta"),
                                gamma=rc.get("gamma"),
                                vega=rc.get("vega"),
                                theta=rc.get("theta"),
                                rho=rc.get("rho"),
                                multiplier=int(rc.get("multiplier") or 100),
                                is_standard=bool(rc.get("is_standard", True)),
                            )
                        )
                if contracts:
                    standard_contracts = [c for c in contracts if getattr(c, "is_standard", True)]
                    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                    active_contracts = [
                        c for c in standard_contracts
                        if str(getattr(c, "expiry", "") or "") >= today_iso
                    ] or standard_contracts
                    oi_contracts = [
                        c for c in active_contracts
                        if int(getattr(c, "open_interest", 0) or 0) > 0
                    ] or active_contracts
                    expiries = sorted({c.expiry for c in oi_contracts if c.expiry})
                else:
                    oi_contracts = []
                    expiries = []
                if oi_contracts and expiries:
                    nearest_expiry = expiries[0]
                    spot_px = options_chain.get("underlying_price")
                    if spot_px is None:
                        spot_px = analysis.get("raw_analysis_price")
                    spot_float = float(spot_px) if spot_px is not None else None
                    if max_pain is None:
                        max_pain = _serialize_cache_object(
                            calculate_max_pain(
                                oi_contracts,
                                clean_ticker,
                                nearest_expiry,
                                spot_price=spot_float,
                            )
                        )
                        if isinstance(max_pain, dict) and len(expiries) > 1:
                            max_pain["by_expiry"] = [
                                _serialize_cache_object(
                                    calculate_max_pain(
                                        oi_contracts,
                                        clean_ticker,
                                        exp,
                                        spot_price=spot_float,
                                    )
                                )
                                for exp in expiries
                            ]
                    if put_call_ratios is None:
                        put_call_ratios = _serialize_cache_object(
                            calculate_put_call_ratios(oi_contracts, clean_ticker, nearest_expiry)
                        )
                        if isinstance(put_call_ratios, dict) and len(expiries) > 1:
                            put_call_ratios["by_expiry"] = [
                                _serialize_cache_object(
                                    calculate_put_call_ratios(oi_contracts, clean_ticker, exp)
                                )
                                for exp in expiries
                            ]
        except Exception as exc:
            logger.debug("[EquityCorpusAdapter] Options derivation failed for %s: %s", clean_ticker, exc)
    return max_pain, put_call_ratios


def _fill_consensus(analyst_context: Any, consensus: Optional[Dict[str, Any]]) -> Any:
    """Merge/backfill NASQ consensus fields from analyst_context when cache lacks target prices."""
    if isinstance(analyst_context, dict):
        if not isinstance(consensus, dict) or not consensus:
            consensus = {
                "target_mean": analyst_context.get("target_mean"),
                "target_low": analyst_context.get("target_low"),
                "target_high": analyst_context.get("target_high"),
                "num_analysts": analyst_context.get("num_analysts"),
                "source_as_of": analyst_context.get("source_as_of"),
            }
        else:
            consensus = dict(consensus)
            for cons_k in ("target_mean", "target_low", "target_high", "num_analysts", "source_as_of"):
                if consensus.get(cons_k) is None and analyst_context.get(cons_k) is not None:
                    consensus[cons_k] = analyst_context.get(cons_k)
    return consensus


def _valuation_targets(
    latest_analysis: Any, analysis: Fields, consensus: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Extract valuation_targets cleanly when latest_analysis provides reverse/forward targets."""
    valuation_targets: Optional[Dict[str, Any]] = None
    if isinstance(latest_analysis, dict):
        rev_dcf = analysis.section("reverse_dcf_result")
        fwd_dcf = analysis.section("dcf_result")
        fwd_base = fwd_dcf.get("scenarios", {}).get("base") or {}
        if rev_dcf or fwd_dcf or consensus:
            cons_mean = (
                (consensus.get("target_mean") or consensus.get("target_price"))
                if isinstance(consensus, dict)
                else None
            )
            valuation_targets = {
                "mos_entry_price_today": rev_dcf.get("mos_entry_price_today"),
                "intrinsic_value_today": rev_dcf.get("intrinsic_value_today"),
                "target_price_12m": rev_dcf.get("target_price_12m"),
                "target_price_exit_multiple_12m": rev_dcf.get("target_price_exit_multiple_12m"),
                "forward_dcf_base": fwd_base.get("target_price"),
                "consensus_target_mean": cons_mean,
            }
    return valuation_targets


def _read_raw_transcripts(clean_ticker: str, warnings: List[str]) -> Dict[str, Any]:
    raw_transcripts: Dict[str, Any] = {}
    try:
        from tools.market.adapters import transcript_vault_adapter as tv_adapter
        base_dir = getattr(tv_adapter, "DEFAULT_TRANSCRIPT_CACHE_DIR", None)
        if base_dir is not None and Path(base_dir).is_dir():
            tx_candidates = symbol_lookup_variants(clean_ticker, "TH")
            for tx_sym in tx_candidates:
                cached_quarters = tv_adapter.list_cached_transcripts(tx_sym, base_dir=Path(base_dir)) or []
                for qtr in cached_quarters:
                    if qtr in raw_transcripts:
                        continue
                    txt = tv_adapter.load_transcript_text(tx_sym, qtr, base_dir=Path(base_dir))
                    if txt:
                        raw_transcripts[qtr] = {
                            "quarter": qtr,
                            "word_count": len(txt.split()),
                            "text": txt,
                        }
    except Exception as exc:
        logger.debug("[EquityCorpusAdapter] Raw transcript cache scan skipped for %s: %s", clean_ticker, exc)
        warnings.append(f"Failed to scan raw transcripts for {clean_ticker}: {exc}")
    return raw_transcripts


def _corpus_metadata(
    snapshot: EquityCorpusSnapshot,
    analysis: Fields,
    warnings: List[str],
    financials_has_sec: bool,
    insider_db_has_form4: bool,
) -> Dict[str, Any]:
    """How much was found, and what is missing."""
    has_quant = bool(analysis)
    has_insider_db = bool(
        isinstance(snapshot.insider_db, dict)
        and (
            (snapshot.insider_db.get("open_market_buy_count") or 0) > 0
            or (snapshot.insider_db.get("open_market_sale_count") or 0) > 0
            or (snapshot.insider_db.get("paired_exercise_sale_count") or 0) > 0
            or (snapshot.insider_db.get("recent_notable") or [])
            or (snapshot.insider_db.get("transactions") or [])
        )
    )
    return {
        "counts": {
            "historical_analyses": len(snapshot.historical_analyses),
            "earnings_calls": len(snapshot.earnings_calls),
            "news_items": len(snapshot.news),
            "youtube_mentions": len(snapshot.youtube_mentions),
            "user_notes": len(snapshot.notes),
            "thesis_pending_exceptions": len(snapshot.thesis_pending_exceptions or []),
            "thesis_history": len(snapshot.thesis_history),
            "dcf_evaluations": len(snapshot.dcf_evaluations),
            "estimate_records": len(snapshot.estimate_records),
            "roundtable_sessions": len(snapshot.roundtable_sessions),
            "earnings_call_runs": len(snapshot.earnings_call_runs),
            "raw_transcripts": len(snapshot.raw_transcripts),
        },
        "warnings": warnings,
        "has_latest_analysis": bool(snapshot.latest_analysis),
        "has_financials": bool(snapshot.financials or snapshot.sec_financials or has_quant or snapshot.pit_ledger),
        "has_sec_filings": bool(snapshot.sec_financials or financials_has_sec),
        "has_insider_trades": bool(
            snapshot.sec_insider_trades
            or has_insider_db
            or analysis.section("insider_conviction")
        ),
        "has_sec_data": bool(
            snapshot.sec_financials or financials_has_sec or snapshot.sec_insider_trades or insider_db_has_form4
        ),
        "has_options_data": bool(snapshot.options_chain or snapshot.max_pain or snapshot.put_call_ratios),
        "has_put_call_ratios": bool(snapshot.put_call_ratios),
        "has_consensus": bool(snapshot.consensus),
        "has_portfolio_holding": bool(snapshot.portfolio_holding and snapshot.portfolio_holding.get("is_held")),
        "has_portfolio_overview": bool(snapshot.portfolio_overview),
        "has_investor_essence": bool(snapshot.investor_essence_context),
        "has_macro_context": bool(snapshot.macro_context),
        "has_daily_digest": bool(snapshot.daily_digest),
        "has_weekly_digest": bool(snapshot.weekly_digest),
        "has_active_thesis": bool(snapshot.active_thesis),
        "has_position_review": bool(snapshot.position_review),
        "has_promise_scores": bool(snapshot.promise_scores),
        "has_pit_ledger": bool(snapshot.pit_ledger),
        "has_roundtable_sessions": bool(snapshot.roundtable_sessions),
        "has_finra_shortvol": bool(snapshot.finra_shortvol),
        "has_raw_transcripts": bool(snapshot.raw_transcripts),
        "has_catalyst_ledger": bool(snapshot.catalyst_ledger),
        "has_thesis_history": bool(snapshot.thesis_history),
        "has_dcf_evaluations": bool(snapshot.dcf_evaluations),
        "has_estimate_records": bool(snapshot.estimate_records),
        "has_earnings_call_runs": bool(snapshot.earnings_call_runs),
        "has_analyst_context": bool(snapshot.analyst_context),
        "has_holding_advisory": bool(snapshot.holding_advisory),
        "has_watchlist_item": bool(snapshot.watchlist_item),
    }


class EquityCorpusAdapter(EquityCorpusReaderPort):
    """Gathers the comprehensive Equity dataset from vault, caches, and stored state."""

    def __init__(
        self,
        vault_path: Optional[Path] = None,
        query_adapter: Optional[EquityVaultQueryAdapter] = None,
        portfolio_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        holding_advisory_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        watchlist_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        active_thesis_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        thesis_exceptions_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        position_review_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        promise_scores_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        analyst_context_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        insider_db_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        financials_provider: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        portfolio_overview_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        essence_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        macro_context_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        digest_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        weekly_digest_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        ohlcv_provider: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
        thesis_history_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        pit_ledger_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        dcf_evaluations_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        estimate_records_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        catalyst_ledger_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        roundtable_sessions_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        earnings_call_runs_provider: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        cyclical_business_provider: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        self._vault_adapter = query_adapter or EquityVaultQueryAdapter(vault_path=vault_path, v2_only=True)
        self._vault_path = self._vault_adapter.vault_path
        self._portfolio_provider = portfolio_provider
        self._holding_advisory_provider = holding_advisory_provider
        self._watchlist_provider = watchlist_provider
        self._active_thesis_provider = active_thesis_provider
        self._thesis_exceptions_provider = thesis_exceptions_provider
        self._position_review_provider = position_review_provider
        self._promise_scores_provider = promise_scores_provider
        self._cyclical_business_provider = cyclical_business_provider
        self._analyst_context_provider = analyst_context_provider
        self._insider_db_provider = insider_db_provider
        self._financials_provider = financials_provider
        self._portfolio_overview_provider = portfolio_overview_provider
        self._essence_provider = essence_provider
        self._macro_context_provider = macro_context_provider
        self._digest_provider = digest_provider
        self._weekly_digest_provider = weekly_digest_provider
        self._ohlcv_provider = ohlcv_provider
        self._thesis_history_provider = thesis_history_provider
        self._pit_ledger_provider = pit_ledger_provider
        self._dcf_evaluations_provider = dcf_evaluations_provider
        self._estimate_records_provider = estimate_records_provider
        self._catalyst_ledger_provider = catalyst_ledger_provider
        self._roundtable_sessions_provider = roundtable_sessions_provider
        self._earnings_call_runs_provider = earnings_call_runs_provider

    @staticmethod
    def _call_zero_arg_provider(
        provider: Optional[Callable[[], Any]],
        warnings: List[str],
        label: str,
        default: Any = None,
    ) -> Any:
        """Safely invoke an optional zero-argument provider, failing open on errors."""
        if provider is None:
            return default
        try:
            result = provider()
            return default if result is None else result
        except Exception as exc:
            logger.debug("Optional provider %s failed: %s", label, exc)
            warnings.append(f"Failed to read {label}: {exc}")
            return default

    @staticmethod
    def _cache_lookup(cache: Any, key: str) -> Any:
        """Read from Terminal V2 cache preserving expired offline entries via peek_data/peek."""
        if cache is None:
            return None
        try:
            if hasattr(cache, "peek_data"):
                val = cache.peek_data(key)
                if val is not None:
                    return val
            if hasattr(cache, "peek"):
                entry = cache.peek(key)
                if isinstance(entry, dict) and entry.get("data") is not None:
                    return entry["data"]
                if entry is not None and not isinstance(entry, dict):
                    return entry
            return cache.get(key)
        except Exception:
            return None

    @staticmethod
    def _cache_lookup_prefix(
        cache: Any,
        prefix: str,
        ticker_match: Optional[str] = None,
    ) -> Any:
        """Find first matching cache entry starting with prefix (optionally matching symbol)."""
        if cache is None:
            return None
        try:
            if hasattr(cache, "snapshot_entries"):
                entries = cache.snapshot_entries() or {}
                for k, val in entries.items():
                    if not str(k).startswith(prefix) or val is None:
                        continue
                    payload = (
                        val.get("data")
                        if isinstance(val, dict)
                        and "data" in val
                        and ("is_expired" in val or "cached_at" in val or "expires_at" in val)
                        else val
                    )
                    if payload is None:
                        continue
                    if ticker_match:
                        sym = (
                            payload.get("symbol")
                            if isinstance(payload, dict)
                            else getattr(payload, "symbol", None)
                        )
                        if str(sym or "").strip().upper() != ticker_match:
                            continue
                    return payload
        except Exception:
            pass
        return None

    @staticmethod
    def _resolve_cik_from_cache(ticker: str, cache: Any) -> Optional[str]:
        """Resolve 10-digit zero-padded SEC CIK offline from static table or cached SEC map."""
        clean = ticker.strip().upper()
        try:
            from tools.market.terminal_v2.adapters.sec_edgar_adapter import TICKER_TO_CIK

            mapped = TICKER_TO_CIK.get(clean)
            if mapped:
                return str(mapped).strip().zfill(10)
        except Exception:
            pass

        if cache is not None:
            ticker_map = EquityCorpusAdapter._cache_lookup(cache, "sec:company_tickers_map")
            if isinstance(ticker_map, dict):
                direct = ticker_map.get(clean)
                if direct:
                    return str(direct).strip().zfill(10)
                for row in ticker_map.values():
                    if isinstance(row, dict) and str(row.get("ticker") or "").strip().upper() == clean:
                        cik_val = row.get("cik_str") or row.get("cik")
                        if cik_val is not None:
                            return str(cik_val).strip().zfill(10)
        return None

    @staticmethod
    def _load_offline_sqlite_financials(ticker: str, market: str) -> Optional[Dict[str, Any]]:
        """Read cached FinancialStatementsDTO v6 from SQLite without live network fetches."""
        try:
            from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
        except Exception:
            return None

        clean = ticker.strip().upper()
        clean_mkt = market.strip().upper()
        symbols_to_try = [clean]
        if is_thai_listing_symbol(clean):
            symbols_to_try.append(bare_symbol(clean))
        elif clean_mkt == "TH":
            symbols_to_try.insert(0, with_thai_suffix(clean))

        db_path = Path(state_db_path())
        adapter = SQLiteCacheAdapter(db_path=str(db_path))
        read_errors: List[str] = []
        for sym in symbols_to_try:
            try:
                entry = adapter.get_read_only(clean_mkt, sym)
                if entry is not None and getattr(entry, "statements", None) is not None:
                    return serialize_cache_object(entry.statements)
            except Exception as exc:
                read_errors.append(f"{db_path.name}: {exc}")
        if read_errors:
            raise ValueError("Failed to read retained financials: " + "; ".join(read_errors))
        return None

    @staticmethod
    def _call_provider(
        provider: Optional[Callable[[str], Any]],
        ticker: str,
        warnings: List[str],
        label: str,
        default: Any = None,
    ) -> Any:
        """Safely invoke an optional injected data provider, failing open on errors."""
        if provider is None:
            return default
        try:
            result = provider(ticker)
            return default if result is None else result
        except Exception as exc:
            logger.debug("Optional provider %s failed for %s: %s", label, ticker, exc)
            warnings.append(f"Failed to read {label} for {ticker}: {exc}")
            return default

    @staticmethod
    def _dedupe_news_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deduplicate news items by normalized URL or title while preserving order."""
        seen: set[str] = set()
        deduped: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url_key = str(
                item.get("url") or item.get("article_url") or item.get("link") or ""
            ).strip().lower()
            title_key = str(item.get("headline") or item.get("title") or "").strip().lower()
            key = url_key or title_key
            if not key or key not in seen:
                if key:
                    seen.add(key)
                deduped.append(item)
        return deduped

    @staticmethod
    def _load_local_promise_scores(ticker: str) -> Optional[Dict[str, Any]]:
        """Fallback local promise-ledger reader when no service provider is injected."""
        try:
            from core.promise_check.scoring import compute_promise_scores
            from tools.market.adapters.transcript_vault_adapter import load_promise_ledger

            ledger = load_promise_ledger(ticker)
            if not ledger:
                return None
            return {
                "ledger": ledger,
                "scores": compute_promise_scores(ledger),
            }
        except Exception:
            return None

    @property
    def vault_path(self) -> Path:
        return self._vault_path

    def _read_historical_analyses(self, ticker: str, warnings: List[str]) -> List[Dict[str, Any]]:
        """Deduplicate equivalent JSON only; keep every distinct retained version."""
        records: List[Dict[str, Any]] = []
        seen_payloads: set[str] = set()
        try:
            paths = sorted(self._vault_adapter._sidecar_files(ticker),
                           key=self._vault_adapter._date_key, reverse=True)
            for path in paths:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("Expected an equity analysis object")
                    fingerprint = analysis_fingerprint(payload)
                    if fingerprint in seen_payloads:
                        continue
                    seen_payloads.add(fingerprint)
                    records.append(payload)
                except Exception as exc:
                    warnings.append(f"Failed to read historical equity analysis {path.name}: {exc}")
        except Exception as exc:
            warnings.append(f"Failed to discover historical equity analyses for {ticker}: {exc}")
        return records

    def _read_financials(self, clean_ticker: str, clean_market: str, warnings: List[str]) -> Any:
        """Financial Statements (injected offline SQLite v6 cache or disk cache, zero HTTP)."""
        financials = None
        if self._financials_provider is not None:
            try:
                raw_fin = self._financials_provider(clean_ticker, clean_market)
                if raw_fin is not None:
                    financials = serialize_cache_object(raw_fin)
            except Exception as exc:
                logger.debug("[EquityCorpusAdapter] financials_provider failed for %s: %s", clean_ticker, exc)
                warnings.append(f"Failed to read cached financials for {clean_ticker}: {exc}")

        if financials is None:
            try:
                financials = self._load_offline_sqlite_financials(clean_ticker, clean_market)
            except Exception as exc:
                message = f"Failed to read cached financials for {clean_ticker}: {exc}"
                if message not in warnings:
                    warnings.append(message)

        if financials is None:
            try:
                fin_cache_file = Path("data/cache") / f"financials_{clean_market}_{clean_ticker}.json"
                if fin_cache_file.is_file():
                    financials = json.loads(fin_cache_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.debug("[EquityCorpusAdapter] No cached financials file: %s", exc)
        return financials

    def _read_sec_filings(
        self, clean_ticker: str, clean_market: str, warnings: List[str], cache: Any,
    ) -> Tuple[Any, Any]:
        """SEC EDGAR Financials & Form 4 Insider Trades (US only; resolve CIK_10 + peek_data)."""
        sec_financials = None
        sec_insider_trades = None
        if clean_market == "US":
            if cache:
                try:
                    cik_10 = self._resolve_cik_from_cache(clean_ticker, cache)
                    facts_obj = None
                    if cik_10:
                        facts_obj = self._cache_lookup(cache, f"sec:facts:{cik_10}")
                    if facts_obj is None:
                        facts_obj = self._cache_lookup(cache, f"sec:facts:{clean_ticker}")
                    if facts_obj is None:
                        facts_obj = self._cache_lookup_prefix(cache, "sec:facts:", ticker_match=clean_ticker)
                    if facts_obj is not None:
                        sec_financials = _serialize_cache_object(facts_obj)

                    insider_obj = None
                    if cik_10:
                        for key in (
                            f"sec:insider_trades:{cik_10}:20",
                            f"sec:insider_trades:{cik_10}:10",
                        ):
                            insider_obj = self._cache_lookup(cache, key)
                            if insider_obj is not None:
                                break
                        if insider_obj is None:
                            insider_obj = self._cache_lookup_prefix(cache, f"sec:insider_trades:{cik_10}:")
                    if insider_obj is None:
                        insider_obj = self._cache_lookup(cache, f"sec:insider:{clean_ticker}")
                    if insider_obj is None:
                        insider_obj = self._cache_lookup_prefix(cache, "sec:insider_trades:", ticker_match=clean_ticker)
                    if insider_obj is not None:
                        sec_insider_trades = _serialize_cache_object(insider_obj)
                except Exception as exc:
                    logger.debug("[EquityCorpusAdapter] SEC cache read error: %s", exc)

            if not sec_financials:
                try:
                    sec_fin_file = Path("data/cache") / f"sec_financials_{clean_ticker}.json"
                    if sec_fin_file.is_file():
                        sec_financials = json.loads(sec_fin_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

            if not sec_insider_trades:
                try:
                    sec_insider_file = Path("data/cache") / f"sec_insider_{clean_ticker}.json"
                    if sec_insider_file.is_file():
                        sec_insider_trades = json.loads(sec_insider_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

        else:
            warnings.append(f"SEC EDGAR filings not applicable for {clean_market} market")
        return sec_financials, sec_insider_trades

    def _read_news(
        self, clean_ticker: str, clean_market: str, warnings: List[str], cache: Any,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """News, Digest Takeaways, and Curated References; the notes when the same pass over the Vault read them."""
        prefetched_note_list: Optional[Dict[str, Any]] = None
        can_single_pass_vault = (
            callable(getattr(self._vault_adapter, "capture_news_and_notes", None))
            and type(self._vault_adapter).get_news is EquityVaultQueryAdapter.get_news
            and type(self._vault_adapter).list_extended_notes is EquityVaultQueryAdapter.list_extended_notes
            and type(self._vault_adapter).list_notes is EquityVaultQueryAdapter.list_notes
            and not any(
                k in getattr(self._vault_adapter, "__dict__", {})
                for k in ("get_news", "list_extended_notes", "list_notes", "capture_news_and_notes")
            )
        )
        news_items: List[Dict[str, Any]] = []
        youtube_mentions: List[Dict[str, Any]] = []
        if cache:
            news_variants = symbol_lookup_variants(clean_ticker, clean_market)
            news_cache_keys = tuple(
                key
                for sym_var in news_variants
                for key in (
                    f"news:discovery:{sym_var}:30",
                    f"news:discovery:{sym_var}:15",
                    f"news:discovery:{sym_var}:10",
                    f"rss:news:{sym_var}",
                )
            )
            seen_cache_keys: set[str] = set()
            for cache_key in news_cache_keys:
                try:
                    rss_snap = self._cache_lookup(cache, cache_key)
                    if rss_snap:
                        seen_cache_keys.add(cache_key)
                        serialized_news = _serialize_cache_object(rss_snap)
                        candidates = None
                        if isinstance(serialized_news, dict):
                            candidates = serialized_news.get("items") or serialized_news.get("candidates")
                        elif isinstance(serialized_news, (list, tuple)):
                            candidates = serialized_news
                        if isinstance(candidates, (list, tuple)) and candidates:
                            news_items.extend(list(candidates))
                except Exception as exc:
                    logger.debug("[EquityCorpusAdapter] RSS cache read error for %s: %s", cache_key, exc)
            try:
                if hasattr(cache, "snapshot_entries"):
                    entries = cache.snapshot_entries() or {}
                    disc_prefixes = tuple(f"news:discovery:{sym_var}:" for sym_var in news_variants)
                    for k, val in entries.items():
                        ks = str(k)
                        if ks in seen_cache_keys or not any(ks.startswith(dp) for dp in disc_prefixes) or val is None:
                            continue
                        payload = val.get("data") if isinstance(val, dict) and "data" in val else val
                        serialized_news = _serialize_cache_object(payload)
                        candidates = (
                            serialized_news.get("items") or serialized_news.get("candidates")
                            if isinstance(serialized_news, dict)
                            else serialized_news
                        )
                        if isinstance(candidates, (list, tuple)) and candidates:
                            news_items.extend(list(candidates))
                else:
                    for sym_var in news_variants:
                        rss_snap = self._cache_lookup_prefix(cache, f"news:discovery:{sym_var}:")
                        if rss_snap:
                            serialized_news = _serialize_cache_object(rss_snap)
                            candidates = (
                                serialized_news.get("items") or serialized_news.get("candidates")
                                if isinstance(serialized_news, dict)
                                else serialized_news
                            )
                            if isinstance(candidates, (list, tuple)) and candidates:
                                news_items.extend(list(candidates))
            except Exception as exc:
                logger.debug("[EquityCorpusAdapter] Prefix news cache scan failed for %s: %s", clean_ticker, exc)

        try:
            if can_single_pass_vault:
                raw_news, prefetched_note_list = self._vault_adapter.capture_news_and_notes(
                    clean_ticker, days=0
                )
            else:
                raw_news = self._vault_adapter.get_news(clean_ticker)
            if isinstance(raw_news, dict):
                if isinstance(raw_news.get("items"), list):
                    news_items.extend(raw_news["items"])
                if isinstance(raw_news.get("youtube_mentions"), list):
                    youtube_mentions.extend(
                        m for m in raw_news["youtube_mentions"] if isinstance(m, dict)
                    )
        except Exception as news_exc:
            warnings.append(f"Failed to read vault news for {clean_ticker}: {news_exc}")

        try:
            terminal_news_file = Path("data/cache") / f"terminal_news_{clean_ticker}.json"
            if terminal_news_file.is_file():
                t_news = json.loads(terminal_news_file.read_text(encoding="utf-8"))
                if isinstance(t_news, list):
                    news_items.extend(t_news)
        except Exception:
            pass

        news_items = self._dedupe_news_items(news_items)
        return news_items, youtube_mentions, prefetched_note_list

    def _read_cached_options(self, clean_ticker: str, cache: Any) -> Tuple[Any, Any, Any, Any]:
        options_chain = None
        max_pain = None
        consensus = None
        finra_shortvol = None
        if cache:
            try:
                opt_entry = self._cache_lookup(cache, f"yahoo:options:{clean_ticker}")
                if opt_entry is not None:
                    options_chain = _serialize_cache_object(opt_entry)
                cons_entry = self._cache_lookup(cache, f"yahoo:consensus:{clean_ticker}")
                if cons_entry is not None:
                    consensus = _serialize_cache_object(cons_entry)
                sv_entry = self._cache_lookup(cache, "finra:shortvol:latest")
                if sv_entry is not None:
                    sv_data = _serialize_cache_object(sv_entry)
                    if isinstance(sv_data, dict):
                        finra_shortvol = sv_data.get(clean_ticker) or sv_data.get(clean_ticker.upper())
                        if finra_shortvol is None and str(sv_data.get("symbol") or "").upper() == clean_ticker:
                            finra_shortvol = sv_data
            except Exception as exc:
                logger.debug("[EquityCorpusAdapter] Optional terminal cache read: %s", exc)

        if options_chain is None:
            try:
                opt_file = Path("data/cache") / f"options_chain_{clean_ticker}.json"
                if opt_file.is_file():
                    options_chain = json.loads(opt_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        if max_pain is None:
            try:
                mp_file = Path("data/cache") / f"max_pain_{clean_ticker}.json"
                if mp_file.is_file():
                    max_pain = json.loads(mp_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        if consensus is None:
            try:
                cons_file = Path("data/cache") / f"consensus_{clean_ticker}.json"
                if cons_file.is_file():
                    consensus = json.loads(cons_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return options_chain, max_pain, consensus, finra_shortvol

    def _read_earnings_calls(self, clean_ticker: str) -> List[Dict[str, Any]]:
        """Earnings Call Notes from canonical Vault V2 partitions."""
        earnings_calls: List[Dict[str, Any]] = []
        seen_ec_paths: set[str] = set()
        ec_dirs = [
            self.vault_path / "30_Knowledge_Base" / "Stocks" / clean_ticker / "Earnings",
        ]
        try:
            for notes_dir in ec_dirs:
                if not notes_dir.is_dir():
                    continue
                for call_file in notes_dir.rglob("*.md"):
                    if (
                        "Revisions" in call_file.parts
                        or ".trash" in call_file.parts
                        or call_file.name.startswith(".")
                        or call_file.name == "index.md"
                    ):
                        continue
                    rel_path = str(call_file.relative_to(self.vault_path)).replace("\\", "/")
                    if rel_path in seen_ec_paths:
                        continue
                    seen_ec_paths.add(rel_path)
                    try:
                        content = call_file.read_text(encoding="utf-8", errors="ignore")
                        earnings_calls.append({
                            "title": call_file.stem,
                            "filename": call_file.name,
                            "relative_path": rel_path,
                            "content": content,
                            "modified_at": datetime.fromtimestamp(
                                call_file.stat().st_mtime, tz=timezone.utc
                            ).isoformat(),
                        })
                    except Exception:
                        pass
            earnings_calls.sort(
                key=lambda item: (str(item.get("modified_at") or ""), str(item.get("title") or "")),
                reverse=True,
            )
        except Exception:
            pass
        return earnings_calls

    def _read_user_notes(
        self, clean_ticker: str, warnings: List[str], prefetched_note_list: Optional[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """User Notes & Dated Analysis Note Body (all retained dates)."""
        user_notes: List[Dict[str, Any]] = []
        analysis_note_content: Optional[Dict[str, Any]] = None
        try:
            note_items: List[Dict[str, Any]] = []
            if prefetched_note_list is not None:
                if isinstance(prefetched_note_list.get("items"), list):
                    note_items = [item for item in prefetched_note_list["items"] if isinstance(item, dict)]
            else:
                note_list = self._vault_adapter.list_notes(clean_ticker, days=0)
                seen_rel_paths: set[str] = set()
                if note_list and isinstance(note_list.get("items"), list):
                    for item in note_list["items"]:
                        if isinstance(item, dict):
                            rp = str(item.get("relative_path") or "")
                            if rp:
                                seen_rel_paths.add(rp)
                            note_items.append(item)
                list_ext = getattr(self._vault_adapter, "list_extended_notes", None)
                if callable(list_ext):
                    try:
                        ext_list = list_ext(clean_ticker, days=0)
                        if isinstance(ext_list, dict) and isinstance(ext_list.get("items"), list):
                            for item in ext_list["items"]:
                                if not isinstance(item, dict):
                                    continue
                                rp = str(item.get("relative_path") or "")
                                if rp and rp in seen_rel_paths:
                                    continue
                                if rp:
                                    seen_rel_paths.add(rp)
                                note_items.append(item)
                    except Exception as ext_exc:
                        logger.debug("[EquityCorpusAdapter] list_extended_notes failed for %s: %s", clean_ticker, ext_exc)
            if note_items:
                for item in note_items:
                    user_notes.append(item)
                # Read the latest dated equity_analysis note body when available
                analysis_items = [
                    it for it in note_items
                    if isinstance(it, dict) and (
                        str(it.get("note_type", "")).lower() in {"equity_analysis", "stock_analysis"}
                        or str(it.get("matched_by", "")).lower() in {"equity_analysis", "stock_analysis"}
                        or "/analysis" in str(it.get("folder") or it.get("relative_path") or "").lower()
                    )
                ]
                target_note = analysis_items[0] if analysis_items else (
                    note_items[0] if note_items else None
                )
                rel_path = target_note.get("relative_path") if isinstance(target_note, dict) else None
                if rel_path:
                    try:
                        note_doc = self._vault_adapter.read_note(str(rel_path))
                        if isinstance(note_doc, dict) and note_doc.get("content"):
                            analysis_note_content = {
                                "relative_path": rel_path,
                                "title": target_note.get("title"),
                                "note_type": target_note.get("note_type") or target_note.get("matched_by"),
                                "updated_at": (
                                    target_note.get("updated_at")
                                    or target_note.get("modified_at")
                                    or target_note.get("as_of_date")
                                ),
                                "content": note_doc.get("content"),
                            }
                    except Exception as note_exc:
                        warnings.append(f"Failed to read analysis note {rel_path}: {note_exc}")
        except Exception as notes_exc:
            warnings.append(f"Failed to list vault notes for {clean_ticker}: {notes_exc}")
        return user_notes, analysis_note_content

    def _read_holding(self, clean_ticker: str, warnings: List[str], latest_analysis: Any) -> Optional[Dict[str, Any]]:
        """Prefer live PortfolioService truth over potentially stale sidecar portfolio_context."""
        portfolio_holding = None
        if self._portfolio_provider is not None:
            portfolio_holding = self._call_provider(
                self._portfolio_provider, clean_ticker, warnings, "portfolio holding"
            )
        sidecar_port_ctx = None
        if isinstance(latest_analysis, dict):
            sidecar_port_ctx = latest_analysis.get("portfolio_context")
        if portfolio_holding is None and isinstance(sidecar_port_ctx, dict):
            portfolio_holding = dict(sidecar_port_ctx)
        elif isinstance(portfolio_holding, dict) and isinstance(sidecar_port_ctx, dict):
            if portfolio_holding.get("position_action_hint") is None and sidecar_port_ctx.get("position_action_hint") is not None:
                portfolio_holding["position_action_hint"] = sidecar_port_ctx.get("position_action_hint")
            for extra_k in ("bucket_name", "strategy_bucket", "target_weight_pct"):
                if portfolio_holding.get(extra_k) is None and sidecar_port_ctx.get(extra_k) is not None:
                    portfolio_holding[extra_k] = sidecar_port_ctx.get(extra_k)
        return portfolio_holding

    def _read_price_summary(
        self, clean_ticker: str, clean_market: str, warnings: List[str], analysis: Fields,
    ) -> Optional[Dict[str, Any]]:
        """OHLCV Market Summary (embedded snapshot enriched/fallback via offline OHLCV cache)."""
        ohlcv_summary: Optional[Dict[str, Any]] = dict(analysis.section("atomic_market_snapshot")) or None
        if self._ohlcv_provider is not None:
            try:
                cached_ohlcv = self._ohlcv_provider(clean_ticker, clean_market)
                if isinstance(cached_ohlcv, dict) and cached_ohlcv:
                    if ohlcv_summary is None:
                        ohlcv_summary = dict(cached_ohlcv)
                    else:
                        for k, v in cached_ohlcv.items():
                            if v is not None:
                                ohlcv_summary[k] = v
            except Exception as exc:
                warnings.append(f"Failed to read cached OHLCV summary for {clean_ticker}: {exc}")
        return ohlcv_summary

    def _read_wider_context(self, clean_ticker: str, warnings: List[str]) -> Dict[str, Any]:
        """Guru Roundtable parity & extended ledgers, by the names of the snapshot's fields."""
        portfolio_overview = self._call_zero_arg_provider(
            self._portfolio_overview_provider, warnings, "portfolio overview"
        )
        investor_essence_context = self._call_zero_arg_provider(
            self._essence_provider, warnings, "investor essence context"
        )
        macro_context = self._call_zero_arg_provider(
            self._macro_context_provider, warnings, "live macro context"
        )
        daily_digest = self._call_zero_arg_provider(
            self._digest_provider, warnings, "daily market digest"
        )

        # Weekly Digest, Thesis History, PIT, DCF, Estimates, Catalysts, Roundtable, Earnings Runs, Raw Transcripts
        weekly_digest = self._call_zero_arg_provider(
            self._weekly_digest_provider, warnings, "weekly digest"
        )
        thesis_history = self._call_provider(
            self._thesis_history_provider, clean_ticker, warnings, "thesis claim history", default=[]
        ) or []
        pit_ledger = self._call_provider(
            self._pit_ledger_provider, clean_ticker, warnings, "PIT fundamentals ledger"
        )
        dcf_evaluations = self._call_provider(
            self._dcf_evaluations_provider, clean_ticker, warnings, "DCF evaluations ledger", default=[]
        ) or []
        estimate_records = self._call_provider(
            self._estimate_records_provider, clean_ticker, warnings, "estimate records", default=[]
        ) or []
        catalyst_ledger = self._call_provider(
            self._catalyst_ledger_provider, clean_ticker, warnings, "catalyst ledger"
        )
        roundtable_sessions = self._call_provider(
            self._roundtable_sessions_provider, clean_ticker, warnings, "roundtable sessions", default=[]
        ) or []
        earnings_call_runs = self._call_provider(
            self._earnings_call_runs_provider, clean_ticker, warnings, "earnings call runs", default=[]
        ) or []

        raw_transcripts = _read_raw_transcripts(clean_ticker, warnings)
        return {
            "portfolio_overview": portfolio_overview,
            "investor_essence_context": investor_essence_context,
            "macro_context": macro_context,
            "daily_digest": daily_digest,
            "weekly_digest": weekly_digest,
            "thesis_history": thesis_history,
            "pit_ledger": pit_ledger,
            "dcf_evaluations": dcf_evaluations,
            "estimate_records": estimate_records,
            "catalyst_ledger": catalyst_ledger,
            "roundtable_sessions": roundtable_sessions,
            "earnings_call_runs": earnings_call_runs,
            "raw_transcripts": raw_transcripts,
        }

    def capture_snapshot(self, ticker: str, market: str = "US") -> EquityCorpusSnapshot:
        clean_ticker = (ticker or "").strip().upper()
        clean_market = (market or "US").strip().upper()
        snapshot_at = _utc_now_iso()
        warnings: List[str] = []

        # 1. Latest Analysis Sidecar & Historical Analyses (newest-first & deduplicated)
        latest_analysis = self._vault_adapter.get_detail(clean_ticker)
        analysis = fields_of_detail(latest_analysis)
        historical_analyses = self._read_historical_analyses(clean_ticker, warnings)

        if not latest_analysis:
            warnings.append(f"No baseline analysis found in Vault for {clean_ticker}")

        # 2. Financial Statements (injected offline SQLite v6 cache or disk cache, zero HTTP)
        financials = self._read_financials(clean_ticker, clean_market, warnings)

        # Obtain shared terminal in-memory TTL cache if available
        cache = None
        try:
            from tools.market.terminal_v2.bootstrap import get_shared_market_cache

            cache = get_shared_market_cache()
        except Exception as exc:
            logger.debug("[EquityCorpusAdapter] Optional terminal cache lookup: %s", exc)

        # 3. SEC EDGAR Financials & Form 4 Insider Trades (US only; resolve CIK_10 + peek_data)
        sec_financials, sec_insider_trades = self._read_sec_filings(clean_ticker, clean_market, warnings, cache)

        # 4. News, Digest Takeaways, and Curated References
        news_items, youtube_mentions, prefetched_note_list = self._read_news(
            clean_ticker, clean_market, warnings, cache,
        )

        # 4b. SQLite 180D Insider Intelligence DB & Analyst Context Cache
        insider_db = self._call_provider(
            self._insider_db_provider, clean_ticker, warnings, "insider DB summary"
        )
        analyst_context = self._call_provider(
            self._analyst_context_provider, clean_ticker, warnings, "analyst context cache"
        )

        financials_has_sec = isinstance(financials, dict) and str(financials.get("provider") or "").lower() in {
            "edgartools",
            "sec_edgar",
            "sec",
        }
        insider_db_has_form4 = isinstance(insider_db, dict) and (
            str(insider_db.get("source_provenance") or "").upper()
            in {"SEC_FORM4_XML", "MIXED_FORM4_AND_YFINANCE"}
            or any(isinstance(t, dict) and bool(t.get("has_raw_xml")) for t in (insider_db.get("transactions") or []))
        )
        if clean_market == "US":
            if not sec_financials and not financials_has_sec:
                warnings.append(f"SEC EDGAR financial statements not cached for {clean_ticker}")
            if not sec_insider_trades and not insider_db_has_form4:
                warnings.append(f"SEC Form 4 insider transactions not cached for {clean_ticker}")

        # 5. Options Chain, Max Pain, Put/Call Ratios, Consensus, FINRA Short Volume
        options_chain = None
        max_pain = None
        put_call_ratios = None
        consensus = None
        finra_shortvol = None
        if clean_market == "US":
            options_chain, max_pain, consensus, finra_shortvol = self._read_cached_options(clean_ticker, cache)
            max_pain, put_call_ratios = _derive_from_options(clean_ticker, analysis, options_chain, max_pain)

            if not options_chain:
                warnings.append(f"Options chain data not cached for {clean_ticker}")
            if not consensus and not analyst_context:
                warnings.append(f"Analyst consensus not cached for {clean_ticker}")
        else:
            warnings.append(f"US options / analyst consensus not applicable for {clean_market} market")

        # Merge/backfill NASQ consensus fields from analyst_context when cache lacks target prices
        consensus = _fill_consensus(analyst_context, consensus)

        # Extract valuation_targets cleanly when latest_analysis provides reverse/forward targets
        valuation_targets = _valuation_targets(latest_analysis, analysis, consensus)

        # 6. Earnings Call Notes from canonical Vault V2 partitions.
        earnings_calls = self._read_earnings_calls(clean_ticker)

        # 7. User Notes & Dated Analysis Note Body (all retained dates)
        user_notes, analysis_note_content = self._read_user_notes(clean_ticker, warnings, prefetched_note_list)

        # 8. Portfolio Position Context, Watchlist & Holding Advisory
        # Prefer live PortfolioService truth over potentially stale sidecar portfolio_context
        portfolio_holding = self._read_holding(clean_ticker, warnings, latest_analysis)

        holding_advisory = self._call_provider(
            self._holding_advisory_provider, clean_ticker, warnings, "holding advisory"
        )
        watchlist_item = self._call_provider(
            self._watchlist_provider, clean_ticker, warnings, "watchlist entry"
        )

        # 9. Active Stock Thesis, Watchdog Breaches, Position Review & Promise Credibility
        active_thesis = self._call_provider(
            self._active_thesis_provider, clean_ticker, warnings, "active thesis"
        )
        thesis_pending_exceptions = self._call_provider(
            self._thesis_exceptions_provider, clean_ticker, warnings, "thesis pending exceptions", default=[]
        )
        position_review = self._call_provider(
            self._position_review_provider, clean_ticker, warnings, "position review"
        )
        promise_scores = self._call_provider(
            self._promise_scores_provider, clean_ticker, warnings, "promise scores"
        )
        if promise_scores is None:
            promise_scores = self._load_local_promise_scores(clean_ticker)
        cyclical_business = self._call_provider(
            self._cyclical_business_provider, clean_ticker, warnings, "profit cycle"
        )

        # 10. OHLCV Market Summary
        ohlcv_summary = self._read_price_summary(clean_ticker, clean_market, warnings, analysis)

        # 11. Guru Roundtable Parity Context (Portfolio Overview, Investor Essence, Macro, Digest)
        wider = self._read_wider_context(clean_ticker, warnings)

        snapshot = EquityCorpusSnapshot(
            ticker=clean_ticker,
            market=clean_market,
            snapshot_at=snapshot_at,
            latest_analysis=latest_analysis,
            historical_analyses=historical_analyses,
            financials=financials,
            sec_financials=sec_financials,
            sec_insider_trades=sec_insider_trades,
            insider_filings=insider_db,
            insider_db=insider_db,
            earnings_calls=earnings_calls,
            news=news_items,
            youtube_mentions=youtube_mentions,
            options_chain=options_chain,
            max_pain=max_pain,
            consensus=consensus,
            analyst_context=analyst_context,
            valuation_targets=valuation_targets,
            ohlcv_summary=ohlcv_summary,
            notes=user_notes,
            analysis_note_content=analysis_note_content,
            portfolio_holding=portfolio_holding,
            holding_advisory=holding_advisory,
            watchlist_item=watchlist_item,
            active_thesis=active_thesis,
            thesis_pending_exceptions=thesis_pending_exceptions or [],
            position_review=position_review,
            promise_scores=promise_scores,
            cyclical_business=cyclical_business,
            put_call_ratios=put_call_ratios,
            finra_shortvol=finra_shortvol,
            **wider,
        )
        snapshot.metadata = _corpus_metadata(snapshot, analysis, warnings, financials_has_sec, insider_db_has_form4)
        return snapshot
