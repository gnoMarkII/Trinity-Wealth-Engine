"""Application service for Mutual Fund Performance & Risk analysis.

Architecture Layer: application/portfolio/ (Use Cases & Orchestration).
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

from application.portfolio.advisory_ports import PortfolioStateReaderPort
from application.portfolio.fund_performance_ports import (
    BenchmarkHistoryPort,
    FundCompareValidationError,
    FundDataUnavailableError,
    FundNotFoundError,
    FundPerformanceDataPort,
)
from application.portfolio.pvd_proxy_resolver import (
    build_pvd_proxy_map,
    resolve_pvd_proxy_override,
)
from core.portfolio.fund_performance_calculator import (
    build_fund_return_series,
    compute_holdings_overlap,
    compute_master_benchmark_overlay,
    compute_multi_fund_comparison,
    compute_single_fund_performance,
    compute_weekly_pairwise_correlation,
)
from core.portfolio.currency_exposure import CurrencyGroup, currency_group_of_fund
from core.portfolio.fund_performance_models import (
    FundFacts,
    FundPerformanceDomain,
    FundTimeframe,
    NavResolutionSource,
)
from core.portfolio_advisory.fund_advisory_enrichment import evaluate_held_fund_advisory_flags
from core.portfolio_advisory.models import DataAnomalyWarning
from schemas.fund_performance_schemas import (
    FundBenchmarkPointDTO,
    FundCompareItemDTO,
    FundCompareResponseDTO,
    FundCompareSeriesPointDTO,
    FundNavPointDTO,
    FundOverlapItemDTO,
    FundPairwiseCorrelationDTO,
    FundPerformanceDTO,
    FundReturnMetricsDTO,
    FundRiskMetricsDTO,
    FundSearchItemDTO,
    MasterBenchmarkOverlayDTO,
)

log = logging.getLogger(__name__)
_ZERO = Decimal("0")
_HUNDRED = Decimal("100")


def _to_dec(val: Any) -> Decimal:
    try:
        if isinstance(val, Decimal):
            return val
        return Decimal(str(val or 0))
    except (InvalidOperation, ValueError, TypeError):
        return _ZERO


def _opt_float(val: Optional[Decimal]) -> Optional[float]:
    return float(val) if val is not None else None


class FundPerformanceService:
    """Orchestrates proxy resolution, NAV history lookup, holding status, and Decimal calculations."""

    def __init__(
        self,
        portfolio_reader: PortfolioStateReaderPort,
        fund_port: FundPerformanceDataPort,
        benchmark_port: Optional[BenchmarkHistoryPort] = None,
        state_cache_ttl_seconds: float = 15.0,
    ) -> None:
        self._portfolio_reader = portfolio_reader
        self._fund_port = fund_port
        self._benchmark_port = benchmark_port
        self._state_cache_ttl = state_cache_ttl_seconds
        self._state_cache_lock = threading.Lock()
        self._state_cache: Dict[str, Tuple[float, Any]] = {}

    def _get_cached_portfolio_state(self, portfolio_id: str) -> Any:
        now = time.monotonic()
        with self._state_cache_lock:
            hit = self._state_cache.get(portfolio_id)
            if hit is not None and (now - hit[0]) < self._state_cache_ttl:
                return hit[1]
        state = self._portfolio_reader.get_current_portfolio_state(portfolio_id=portfolio_id)
        with self._state_cache_lock:
            self._state_cache[portfolio_id] = (now, state)
        return state

    def _compute_holding_status_from_state(
        self, requested_symbol: str, state: Any
    ) -> Tuple[Optional[bool], Optional[float]]:
        """Check whether the requested symbol is actively held in an already-loaded portfolio state."""
        holdings = getattr(state, "holdings", None)
        if not isinstance(holdings, (list, tuple)):
            return None, None

        target = requested_symbol.strip().upper()
        total_val = _ZERO
        held_val = _ZERO
        is_held = False

        for h in holdings:
            if getattr(h, "status", "active") != "active":
                continue
            val = _to_dec(getattr(h, "market_value_thb", 0))
            if val > _ZERO:
                total_val += val
            sym = str(getattr(h, "symbol", "") or "").strip().upper()
            if sym == target:
                is_held = True
                if val > _ZERO:
                    held_val += val

        if not is_held:
            return False, None
        if total_val > _ZERO and held_val > _ZERO:
            weight = ((held_val / total_val) * _HUNDRED).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            return True, float(weight)
        return True, 0.0

    def _compute_holding_status(
        self, requested_symbol: str, portfolio_id: str
    ) -> Tuple[Optional[bool], Optional[float]]:
        """Check whether the requested symbol is actively held in the specified portfolio."""
        try:
            state = self._get_cached_portfolio_state(portfolio_id)
        except Exception as e:
            log.debug("Could not read portfolio '%s' for holding badge: %s", portfolio_id, e)
            return None, None
        return self._compute_holding_status_from_state(requested_symbol, state)

    def _domain_to_dto(
        self,
        domain: FundPerformanceDomain,
        is_held: Optional[bool],
        weight_pct: Optional[float],
    ) -> FundPerformanceDTO:
        return FundPerformanceDTO(
            symbol=domain.symbol,
            name_th=domain.name_th,
            resolved_proxy_symbol=domain.resolved_proxy_symbol,
            resolution_source=domain.resolution_source,
            latest_nav=_opt_float(domain.latest_nav),
            latest_nav_date=domain.latest_nav_date,
            daily_percent_change=_opt_float(domain.daily_percent_change),
            currency=domain.currency,
            currency_source=domain.currency_source,
            timeframe=domain.timeframe,
            effective_start_date=domain.effective_start_date,
            effective_end_date=domain.effective_end_date,
            observations=domain.observations,
            data_quality=domain.data_quality,
            is_stale=domain.is_stale,
            fetched_at=domain.fetched_at,
            return_basis=domain.return_basis,
            dividend_data_quality=domain.dividend_data_quality,
            dividend_policy=domain.dividend_policy,
            caveat_message_th=domain.caveat_message_th,
            is_held_in_portfolio=is_held,
            portfolio_weight_pct=weight_pct,
            returns=FundReturnMetricsDTO(
                return_1m_pct=_opt_float(domain.returns.return_1m_pct),
                return_3m_pct=_opt_float(domain.returns.return_3m_pct),
                return_6m_pct=_opt_float(domain.returns.return_6m_pct),
                return_ytd_pct=_opt_float(domain.returns.return_ytd_pct),
                return_1y_pct=_opt_float(domain.returns.return_1y_pct),
                cagr_3y_pct=_opt_float(domain.returns.cagr_3y_pct),
                cagr_5y_pct=_opt_float(domain.returns.cagr_5y_pct),
                since_inception_cagr_pct=_opt_float(domain.returns.since_inception_cagr_pct),
            ),
            risk=FundRiskMetricsDTO(
                annualized_vol_pct=_opt_float(domain.risk.annualized_vol_pct),
                max_drawdown_pct=_opt_float(domain.risk.max_drawdown_pct),
                max_drawdown_peak_date=domain.risk.max_drawdown_peak_date,
                max_drawdown_trough_date=domain.risk.max_drawdown_trough_date,
                recovery_days=domain.risk.recovery_days,
                sharpe_proxy=_opt_float(domain.risk.sharpe_proxy),
                risk_free_rate_pct=float(domain.risk.risk_free_rate_pct),
            ),
            nav_series=[
                FundNavPointDTO(
                    date=pt.date,
                    nav=float(pt.nav),
                    drawdown_pct=float(pt.drawdown_pct),
                )
                for pt in domain.nav_series
            ],
        )

    def _fetch_fund_facts(self, fund_id: Optional[str]) -> Optional[FundFacts]:
        """Load provider facts fail-open; None makes the calculator label results NAV-only."""
        if not fund_id:
            return None
        try:
            facts = self._fund_port.fetch_fund_facts(fund_id)
        except Exception as e:
            log.warning("Fail-open fund facts fetch failed for id=%s: %s", fund_id, e)
            return None
        return facts if isinstance(facts, FundFacts) else None

    def _build_benchmark_overlay_dto(
        self,
        fetch_sym: str,
        fund_series: Tuple[Tuple[str, Decimal], ...],
        facts: Optional[FundFacts],
        fund_currency: str,
        timeframe: FundTimeframe,
    ) -> Optional[MasterBenchmarkOverlayDTO]:
        if self._benchmark_port is None or not fund_series:
            return None
        try:
            const_data = self._fund_port.fetch_constituents(fetch_sym)
        except Exception as e:
            log.debug("Fail-open constituents fetch for benchmark overlay failed (%s): %s", fetch_sym, e)
            return None

        raw_ticker = getattr(const_data, "master_fund_ticker", None) if const_data is not None else None
        master_ticker = str(raw_ticker or "").strip().upper()
        if not master_ticker:
            return None
        master_name = getattr(const_data, "master_fund_name", None)
        price_symbol = getattr(const_data, "master_price_symbol", None)
        fx_hedging = facts.fx_hedging if facts is not None else "UNKNOWN"

        master_series: Tuple[Tuple[str, Decimal], ...] = ()
        fx_series: Tuple[Tuple[str, Decimal], ...] = ()
        if price_symbol:
            with ThreadPoolExecutor(max_workers=2) as executor:
                fut_master = executor.submit(
                    self._benchmark_port.fetch_adjusted_benchmark_series, str(price_symbol), "max"
                )
                fut_fx = (
                    executor.submit(self._benchmark_port.fetch_daily_fx_series, "THB=X", "max")
                    if fund_currency == "THB" and fx_hedging != "HEDGED"
                    else None
                )
                master_series = fut_master.result()
                fx_series = fut_fx.result() if fut_fx is not None else ()

        fund_returns = build_fund_return_series(fund_series, facts)
        ov = compute_master_benchmark_overlay(
            fund_series=fund_returns.series,
            fund_return_basis=fund_returns.return_basis,
            fx_hedging=fx_hedging,
            master_ticker=master_ticker,
            master_series=master_series,
            fx_usd_thb_series=fx_series,
            fund_currency=fund_currency,
            timeframe=timeframe,
            master_name=str(master_name) if master_name else None,
        )
        return MasterBenchmarkOverlayDTO(
            master_ticker=ov.master_ticker,
            master_name=ov.master_name,
            status=ov.status,
            target_currency=ov.target_currency,
            fx_converted=ov.fx_converted,
            price_basis=ov.price_basis,
            aligned_start_date=ov.aligned_start_date,
            aligned_end_date=ov.aligned_end_date,
            fund_window_return_pct=_opt_float(ov.fund_window_return_pct),
            benchmark_window_return_pct=_opt_float(ov.benchmark_window_return_pct),
            tracking_difference_pct=_opt_float(ov.tracking_difference_pct),
            note_th=ov.note_th,
            aligned_series=[
                FundBenchmarkPointDTO(
                    date=p.date,
                    fund_base100=float(p.fund_base100),
                    benchmark_base100=float(p.benchmark_base100),
                )
                for p in ov.aligned_series
            ],
        )

    def get_fund_performance_dto(
        self,
        symbol: str,
        timeframe: FundTimeframe = "3Y",
        portfolio_id: Optional[str] = None,
        include_benchmark: bool = False,
    ) -> FundPerformanceDTO:
        """Fetch NAV history once, resolve proxy provenance, and compute performance/risk DTO."""
        clean_sym = (symbol or "").strip()
        if not clean_sym:
            raise FundNotFoundError("Fund symbol is required.")

        loaded_state: Any = None
        proxy_override: Optional[str] = None
        if portfolio_id is not None:
            try:
                loaded_state = self._get_cached_portfolio_state(portfolio_id)
                proxy_override = build_pvd_proxy_map(loaded_state).get(clean_sym.upper())
            except Exception as e:
                log.debug("Could not read portfolio state '%s' for fund '%s': %s", portfolio_id, clean_sym, e)
                proxy_override = None
        elif clean_sym.upper().startswith("PVD_"):
            proxy_override = resolve_pvd_proxy_override(
                self._portfolio_reader, clean_sym, portfolio_id=None
            )

        fetch_sym = proxy_override or clean_sym
        history = self._fund_port.fetch_nav_history(fetch_sym)

        if history.status == "NOT_FOUND":
            raise FundNotFoundError(f"Fund '{clean_sym}' not found in catalog.")
        if history.status == "UNAVAILABLE":
            raise FundDataUnavailableError(
                f"Upstream NAV data is currently unavailable for fund '{clean_sym}'."
            )

        resolution_source: Optional[NavResolutionSource]
        resolved_proxy_symbol: Optional[str]
        if proxy_override:
            resolution_source = "PLAN_OVERRIDE"
            resolved_proxy_symbol = history.resolved_symbol or proxy_override
        elif history.resolution_source == "BUILTIN_PVD":
            resolution_source = "BUILTIN_PVD"
            resolved_proxy_symbol = history.resolved_symbol
        else:
            resolution_source = "EXACT"
            resolved_proxy_symbol = None

        name_lookup_sym = resolved_proxy_symbol or history.resolved_symbol or clean_sym
        try:
            name_th = self._fund_port.get_fund_name(name_lookup_sym)
        except Exception as e:
            log.debug("Failed to look up fund name for %s: %s", name_lookup_sym, e)
            name_th = None

        facts = self._fetch_fund_facts(history.fund_id)
        domain = compute_single_fund_performance(
            symbol=clean_sym,
            nav_series=history.series,
            facts=facts,
            timeframe=timeframe,
            name_th=name_th,
            resolved_proxy_symbol=resolved_proxy_symbol,
            resolution_source=resolution_source,
            is_stale=(history.status == "STALE"),
            fetched_at=history.fetched_at,
        )

        is_held: Optional[bool] = None
        weight_pct: Optional[float] = None
        if portfolio_id is not None and loaded_state is not None:
            is_held, weight_pct = self._compute_holding_status_from_state(clean_sym, loaded_state)

        dto = self._domain_to_dto(domain, is_held=is_held, weight_pct=weight_pct)
        if include_benchmark:
            dto.benchmark_overlay = self._build_benchmark_overlay_dto(
                fetch_sym=fetch_sym,
                fund_series=history.series,
                facts=facts,
                fund_currency=domain.currency,
                timeframe=timeframe,
            )
        return dto

    def get_currency_groups(self, symbols: List[str], portfolio_id: str = "default") -> Dict[str, CurrencyGroup]:
        """Which currency group each fund belongs to. Funds whose hedging is not known are left out."""
        def group(symbol: str) -> Optional[CurrencyGroup]:
            try:
                proxy = resolve_pvd_proxy_override(self._portfolio_reader, symbol, portfolio_id=portfolio_id)
                history = self._fund_port.fetch_nav_history(proxy or symbol)
            except Exception as e:
                log.warning("Could not look up %s for its currency hedging: %s", symbol, e)
                return None
            facts = self._fetch_fund_facts(history.fund_id)
            return currency_group_of_fund(facts) if facts is not None else None

        if not symbols:
            return {}
        with ThreadPoolExecutor(max_workers=min(4, len(symbols))) as executor:
            groups = list(executor.map(group, symbols))
        return {symbol.strip().upper(): found for symbol, found in zip(symbols, groups) if found}

    def evaluate_held_funds_for_advisory(
        self,
        symbols: List[str],
        portfolio_id: str = "default",
        weights_by_symbol: Optional[Dict[str, Decimal]] = None,
        max_funds: int = 12,
    ) -> Tuple[List[Dict[str, Any]], List[DataAnomalyWarning]]:
        """Evaluate held mutual/PVD funds for Portfolio Advisory context and risk flags."""
        cleaned: List[str] = []
        seen: set[str] = set()
        for raw in symbols:
            sym = (raw or "").strip()
            if not sym:
                continue
            key = sym.upper()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(sym)
            if len(cleaned) >= max_funds:
                break

        if not cleaned:
            return [], []

        with ThreadPoolExecutor(max_workers=min(4, len(cleaned))) as executor:
            futures = [
                executor.submit(self._fetch_compare_bundle, sym, portfolio_id)
                for sym in cleaned
            ]
            bundles = [f.result() for f in futures]

        usable = [b for b in bundles if b["status"] in ("OK", "STALE") and b["series"]]
        if not usable:
            return [], []

        fund_items: List[Dict[str, Any]] = []
        weights_map = {k.upper(): v for k, v in (weights_by_symbol or {}).items()}
        for b in usable:
            sym = str(b["symbol"])
            dom = compute_single_fund_performance(
                symbol=sym,
                nav_series=b["series"],
                facts=b["facts"],
                timeframe="3Y",
                name_th=b.get("name_th"),
                resolved_proxy_symbol=b.get("resolved_proxy_symbol"),
                resolution_source=b.get("resolution_source"),
                is_stale=bool(b.get("is_stale", False)),
            )
            w = weights_map.get(sym.upper())
            fund_items.append(
                {
                    "symbol": sym,
                    "name_th": dom.name_th,
                    "resolved_proxy_symbol": dom.resolved_proxy_symbol,
                    "currency": dom.currency,
                    "weight_pct": float(w) if w is not None else None,
                    "return_1y_pct": _opt_float(dom.returns.return_1y_pct),
                    "cagr_3y_pct": _opt_float(dom.returns.cagr_3y_pct),
                    "annualized_vol_pct": _opt_float(dom.risk.annualized_vol_pct),
                    "max_drawdown_pct": _opt_float(dom.risk.max_drawdown_pct),
                    "sharpe_proxy": _opt_float(dom.risk.sharpe_proxy),
                    "dividend_policy": dom.dividend_policy,
                    "return_basis": dom.return_basis,
                    "dividend_data_quality": dom.dividend_data_quality,
                    "data_quality": dom.data_quality,
                    "is_stale": dom.is_stale,
                }
            )

        pair_correlations: List[Dict[str, Any]] = []
        pair_overlap_totals: List[Dict[str, Any]] = []
        return_series = {
            str(b["symbol"]): build_fund_return_series(b["series"], b["facts"]).series for b in usable
        }
        for i in range(len(usable)):
            for j in range(i + 1, len(usable)):
                ba, bb = usable[i], usable[j]
                sa, sb = str(ba["symbol"]), str(bb["symbol"])
                corr = compute_weekly_pairwise_correlation(
                    return_series[sa], return_series[sb], symbol_a=sa, symbol_b=sb, window_timeframe="3Y"
                )
                if corr.correlation is not None:
                    pair_correlations.append(
                        {"symbol_a": sa, "symbol_b": sb, "correlation": corr.correlation}
                    )
                if ba.get("holdings") and bb.get("holdings"):
                    overlaps = compute_holdings_overlap({sa: ba["holdings"], sb: bb["holdings"]})
                    total_ov = sum((o.overlap_weight_pct for o in overlaps), _ZERO)
                    if total_ov > _ZERO:
                        pair_overlap_totals.append(
                            {"symbol_a": sa, "symbol_b": sb, "overlap_total_pct": total_ov}
                        )

        return evaluate_held_fund_advisory_flags(fund_items, pair_correlations, pair_overlap_totals)

    def search_funds(self, query: str, limit: int = 20) -> List[FundSearchItemDTO]:
        """Search the Thai mutual fund catalog by code or Thai/English display name."""
        clean_q = (query or "").strip()
        if not clean_q or limit <= 0:
            return []
        raw_hits = self._fund_port.search_funds(query=clean_q, limit=min(50, limit))
        return [
            FundSearchItemDTO(
                symbol=str(item.get("symbol", "")),
                name=str(item.get("name", "") or item.get("symbol", "")),
                fund_id=str(item.get("fund_id", "")),
            )
            for item in raw_hits
            if item.get("symbol")
        ]

    def _fetch_compare_bundle(
        self, symbol: str, portfolio_id: Optional[str]
    ) -> Dict[str, Any]:
        proxy_override = resolve_pvd_proxy_override(
            self._portfolio_reader, symbol, portfolio_id=portfolio_id
        )
        fetch_sym = proxy_override or symbol
        history = self._fund_port.fetch_nav_history(fetch_sym)

        resolution_source: Optional[NavResolutionSource] = None
        resolved_proxy_symbol: Optional[str] = None
        if history.status not in ("NOT_FOUND", "UNAVAILABLE"):
            if proxy_override:
                resolution_source = "PLAN_OVERRIDE"
                resolved_proxy_symbol = history.resolved_symbol or proxy_override
            elif history.resolution_source == "BUILTIN_PVD":
                resolution_source = "BUILTIN_PVD"
                resolved_proxy_symbol = history.resolved_symbol
            else:
                resolution_source = "EXACT"

        name_th: Optional[str] = None
        if history.status not in ("NOT_FOUND", "UNAVAILABLE"):
            name_lookup = resolved_proxy_symbol or history.resolved_symbol or symbol
            try:
                name_th = self._fund_port.get_fund_name(name_lookup)
            except Exception as e:
                log.debug("Failed to look up fund name for %s: %s", name_lookup, e)

        holdings_list: List[Dict[str, object]] = []
        master_fund_ticker: Optional[str] = None
        if history.status in ("OK", "STALE"):
            try:
                const_data = self._fund_port.fetch_constituents(fetch_sym)
                if const_data is not None:
                    raw_mt = getattr(const_data, "master_fund_ticker", None)
                    master_fund_ticker = str(raw_mt).strip().upper() if raw_mt else None
                    for h in getattr(const_data, "top_holdings", []) or []:
                        holdings_list.append(
                            {
                                "name": getattr(h, "name", ""),
                                "ticker": getattr(h, "ticker", None),
                                "percent": getattr(h, "percent", 0),
                            }
                        )
            except Exception as e:
                log.debug("Fail-open constituents fetch failed for %s: %s", fetch_sym, e)

        return {
            "symbol": symbol,
            "fund_id": history.fund_id,
            "facts": self._fetch_fund_facts(history.fund_id) if history.status in ("OK", "STALE") else None,
            "status": history.status,
            "name_th": name_th,
            "resolved_proxy_symbol": resolved_proxy_symbol,
            "resolution_source": resolution_source,
            "is_stale": history.status == "STALE",
            "series": history.series,
            "holdings": holdings_list,
            "master_fund_ticker": master_fund_ticker,
        }

    def compare_funds_dto(
        self,
        symbols: List[str],
        timeframe: FundTimeframe = "3Y",
        portfolio_id: Optional[str] = None,
    ) -> FundCompareResponseDTO:
        """Compare 2-4 unique Thai mutual funds (parallel fetch, duplicate fund_id guard, weekly corr)."""
        cleaned: List[str] = []
        seen_upper: set[str] = set()
        for raw in symbols:
            sym = (raw or "").strip()
            if not sym:
                continue
            key = sym.upper()
            if key in seen_upper:
                raise FundCompareValidationError(f"Duplicate fund symbol in compare request: '{sym}'.")
            seen_upper.add(key)
            cleaned.append(sym)

        if len(cleaned) < 2 or len(cleaned) > 4:
            raise FundCompareValidationError("Compare request requires 2 to 4 unique fund symbols.")

        with ThreadPoolExecutor(max_workers=min(4, len(cleaned))) as executor:
            futures = [
                executor.submit(self._fetch_compare_bundle, sym, portfolio_id)
                for sym in cleaned
            ]
            bundles = [f.result() for f in futures]

        # Reject distinct requested symbols that resolve to the exact same underlying fund_id.
        seen_fids: Dict[str, str] = {}
        for b in bundles:
            fid = b.get("fund_id")
            if fid:
                fid_str = str(fid)
                if fid_str in seen_fids:
                    prev_sym = seen_fids[fid_str]
                    raise FundCompareValidationError(
                        f"'{b['symbol']}' และ '{prev_sym}' อ้างอิงกองทุนเดียวกัน (fund_id={fid_str}) จึงไม่สามารถนำมาเทียบกันได้"
                    )
                seen_fids[fid_str] = str(b["symbol"])

        usable_count = sum(1 for b in bundles if b["status"] in ("OK", "STALE") and b["series"])
        if usable_count < 2:
            if any(b["status"] == "UNAVAILABLE" for b in bundles):
                raise FundDataUnavailableError(
                    "ไม่สามารถดึงข้อมูลกองทุนได้เพียงพอสำหรับการเปรียบเทียบ (แหล่งข้อมูลไม่พร้อมใช้งาน)"
                )
            raise FundNotFoundError(
                "พบข้อมูลกองทุนไม่เพียงพอสำหรับการเปรียบเทียบ (ต้องมีอย่างน้อย 2 กองทุนที่มีข้อมูล NAV)"
            )

        constituents_map: Dict[str, List[Dict[str, object]]] = {
            str(b["symbol"]): b["holdings"]
            for b in bundles
            if b["status"] in ("OK", "STALE") and b["holdings"]
        }

        domain = compute_multi_fund_comparison(
            bundles,
            timeframe=timeframe,
            constituents_by_symbol=constituents_map,
        )

        return FundCompareResponseDTO(
            timeframe=domain.timeframe,
            correlation_window=domain.correlation_window,
            aligned_start_date=domain.aligned_start_date,
            aligned_end_date=domain.aligned_end_date,
            currency_warning_th=domain.currency_warning_th,
            funds=[
                FundCompareItemDTO(
                    symbol=f.symbol,
                    status=f.status,
                    name_th=f.name_th,
                    resolved_proxy_symbol=f.resolved_proxy_symbol,
                    resolution_source=f.resolution_source,
                    currency=f.currency,
                    is_stale=f.is_stale,
                    dividend_policy=f.dividend_policy,
                    return_basis=f.return_basis,
                    dividend_data_quality=f.dividend_data_quality,
                    caveat_message_th=f.caveat_message_th,
                    data_quality=f.data_quality,
                    returns=FundReturnMetricsDTO(
                        return_1m_pct=_opt_float(f.returns.return_1m_pct),
                        return_3m_pct=_opt_float(f.returns.return_3m_pct),
                        return_6m_pct=_opt_float(f.returns.return_6m_pct),
                        return_ytd_pct=_opt_float(f.returns.return_ytd_pct),
                        return_1y_pct=_opt_float(f.returns.return_1y_pct),
                        cagr_3y_pct=_opt_float(f.returns.cagr_3y_pct),
                        cagr_5y_pct=_opt_float(f.returns.cagr_5y_pct),
                        since_inception_cagr_pct=_opt_float(f.returns.since_inception_cagr_pct),
                    ),
                    risk=FundRiskMetricsDTO(
                        annualized_vol_pct=_opt_float(f.risk.annualized_vol_pct),
                        max_drawdown_pct=_opt_float(f.risk.max_drawdown_pct),
                        max_drawdown_peak_date=f.risk.max_drawdown_peak_date,
                        max_drawdown_trough_date=f.risk.max_drawdown_trough_date,
                        recovery_days=f.risk.recovery_days,
                        sharpe_proxy=_opt_float(f.risk.sharpe_proxy),
                        risk_free_rate_pct=float(f.risk.risk_free_rate_pct),
                    ),
                    master_fund_ticker=f.master_fund_ticker,
                )
                for f in domain.funds
            ],
            normalized_series=[
                FundCompareSeriesPointDTO(
                    date=pt.date,
                    values={k: float(v) for k, v in pt.values},
                )
                for pt in domain.normalized_series
            ],
            correlations=[
                FundPairwiseCorrelationDTO(
                    symbol_a=c.symbol_a,
                    symbol_b=c.symbol_b,
                    correlation=_opt_float(c.correlation),
                    common_weeks=c.common_weeks,
                    warning_th=c.warning_th,
                )
                for c in domain.correlations
            ],
            overlapping_holdings=[
                FundOverlapItemDTO(
                    name=ov.name,
                    ticker=ov.ticker,
                    weights_by_symbol={k: float(v) for k, v in ov.weights_by_symbol},
                    overlap_weight_pct=float(ov.overlap_weight_pct),
                )
                for ov in domain.overlapping_holdings
            ],
        )

