import os
import re
from datetime import datetime
from typing import Optional, Any, Callable
import yfinance as yf
from fredapi import Fred

from core.data_health import check
from core.logger import get_logger
from schemas.macro_schemas import MarketObservable
from .ticker_config import VALUATION_RICH_ERP_THRESHOLD, CREDIT_SPREAD_DANGER_THRESHOLD, CREDIT_SPREAD_WIDENING_3M_BPS

log = get_logger(__name__)


def _default_ticker_info_getter(symbol: str) -> dict[str, Any]:
    try:
        with check("macro.markets", symbol) as answer:
            info = answer.got(yf.Ticker(symbol).info)
        return info if isinstance(info, dict) else {}
    except Exception as e:
        log.warning(f"Failed to fetch info for symbol {symbol}: {e}")
        return {}


from core.financial_parsers import extract_valuation_metric

# Centralized context-aware valuation and metric parser
_parse_val_to_float = extract_valuation_metric


def _find_dgs10_in_observables(observables: list[MarketObservable]) -> tuple[Optional[float], Optional[str]]:
    valid_cands = []
    for obs in observables:
        if not obs.is_valid:
            continue
        ind_low = obs.indicator.lower()
        id_low = obs.observable_id.lower()
        # Look for 10Y Treasury Yield
        if "dgs10" in id_low or "t10y" in id_low or "tnx" in id_low or "10y" in id_low or "10-year treasury" in ind_low or "10-year" in ind_low:
            if "spread" in ind_low or "breakeven" in ind_low or "t10y2y" in id_low or "t10yie" in id_low or "dfii10" in id_low:
                continue
            val = _parse_val_to_float(obs.value)
            if val is not None and val > 0:
                obs_date_str = getattr(obs, "observed_at", None) or getattr(obs, "as_of_date", None) or ""
                valid_cands.append((obs_date_str, val, obs.observable_id))
    if valid_cands:
        valid_cands.sort(key=lambda x: x[0], reverse=True)
        return valid_cands[0][1], valid_cands[0][2]
    return None, None


def _resolve_dgs10(
    existing_observables: list[MarketObservable], dgs10_value: Optional[float],
) -> tuple[float, str, str, bool]:
    """The 10-year Treasury yield: given, else from the snapshot, else from FRED, else a fixed number that is marked as such."""
    # 1. Resolve 10Y Treasury Yield (DGS10)
    resolved_dgs10 = dgs10_value
    dgs10_obs_id: Optional[str] = None
    provider_source = "Provided Input"
    if resolved_dgs10 is None:
        resolved_dgs10, dgs10_obs_id = _find_dgs10_in_observables(existing_observables)
        if resolved_dgs10 is not None:
            provider_source = "Snapshot Observables"
    if resolved_dgs10 is None:
        # Try fetching from FRED or fallback default
        try:
            api_key = os.getenv("FRED_API_KEY")
            if api_key:
                with check("macro.fred", "DGS10") as answer:
                    s = answer.got(Fred(api_key=api_key).get_series("DGS10").dropna())
                if not s.empty:
                    resolved_dgs10 = float(s.iloc[-1])
                    provider_source = "FRED API"
        except Exception as e:
            log.debug(f"Could not fetch DGS10 from FRED: {e}")

    if resolved_dgs10 is None:
        resolved_dgs10 = 4.25  # Reasonable fallback if offline
        provider_source = "Static Fallback"
        log.info(f"Using default DGS10 fallback: {resolved_dgs10}%")

    dgs10_is_fallback = provider_source == "Static Fallback"
    if not dgs10_obs_id:
        dgs10_obs_id = f"obs_fred_dgs10_{datetime.now().strftime('%Y%m%d')}"
    return resolved_dgs10, dgs10_obs_id, provider_source, dgs10_is_fallback


def _add_dgs10(
    existing_observables: list[MarketObservable], today_str: str, results: list[MarketObservable],
    resolved_dgs10: float, dgs10_obs_id: str, provider_source: str,
) -> None:
    """Always there, so that later tools (e.g. dcf_valuation) can find it."""
    # Always ensure standalone DGS10 observable is appended so downstream tools (e.g. dcf_valuation) can find it
    if not any(o.observable_id == dgs10_obs_id for o in existing_observables):
        obs_dgs10 = MarketObservable(
            observable_id=dgs10_obs_id,
            asset_bucket="fixed_income",
            region="US",
            indicator="10Y Treasury Yield",
            value=f"{resolved_dgs10:.2f}",
            unit="%",
            observed_at=today_str,
            source_file="valuation.py",
            provider=provider_source,
            confidence="high" if provider_source != "Static Fallback" else "medium",
            is_valid=provider_source != "Static Fallback",
            stale_reason="" if provider_source != "Static Fallback" else "DGS10 unavailable from snapshot/FRED — using static offline fallback (4.25%)",
            observable_type="rates",
            calculation_method=f"Direct Observable ({provider_source})",
        )
        results.append(obs_dgs10)


def _find_forward_pe(
    ticker_info_getter: Callable[[str], dict[str, Any]],
) -> tuple[Optional[float], str, bool, Optional[float], str]:
    """Forward P/E of the index or an index fund, else of its largest companies together."""
    # 2. Strict lookup order for Forward P/E
    lookup_order = ["^GSPC", "SPY", "VOO"]
    forward_pe: Optional[float] = None
    symbol_used: str = ""
    is_proxy = False
    trailing_pe: Optional[float] = None
    trailing_symbol_used: str = ""

    for sym in lookup_order:
        info = ticker_info_getter(sym)
        val_fpe = info.get("forwardPE")
        if val_fpe is None:
            val_fpe = info.get("forward_pe")
        val_fpe_num = _parse_val_to_float(val_fpe)
        if val_fpe_num is not None and val_fpe_num > 0:
            forward_pe = val_fpe_num
            symbol_used = sym
            break
        # Track trailing P/E as potential fallback isolation
        if trailing_pe is None:
            val_tpe = info.get("trailingPE")
            if val_tpe is None:
                val_tpe = info.get("trailing_pe")
            val_tpe_num = _parse_val_to_float(val_tpe)
            if val_tpe_num is not None and val_tpe_num > 0:
                trailing_pe = val_tpe_num
                trailing_symbol_used = sym

    if forward_pe is None:
        log.info("Forward P/E missing from index/ETF symbols (%s). Attempting Top S&P 500 Mega-Cap Consensus Proxy...", ", ".join(lookup_order))
        top_sp500_proxies = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "JPM"]
        proxy_fpes = []
        for sym in top_sp500_proxies:
            try:
                info = ticker_info_getter(sym)
                val_fpe_num = _parse_val_to_float(info.get("forwardPE") or info.get("forward_pe"))
                if val_fpe_num is not None and val_fpe_num > 0:
                    proxy_fpes.append(val_fpe_num)
            except Exception:
                pass
        if proxy_fpes and len(proxy_fpes) >= 3:
            # Aggregate earnings yields (1/PE), not P/E ratios: the mean of
            # 1/PE is the harmonic mean of P/E, the correct basket average.
            mean_ey = sum(1.0 / pe for pe in proxy_fpes) / len(proxy_fpes)
            forward_pe = 1.0 / mean_ey
            is_proxy = True
            symbol_used = f"S&P 500 Top Holdings Consensus Proxy ({len(proxy_fpes)} stocks)"
            log.info("Computed S&P 500 Consensus Proxy Forward P/E: %.2f from %d stocks", forward_pe, len(proxy_fpes))
    return forward_pe, symbol_used, is_proxy, trailing_pe, trailing_symbol_used


def _add_forward_yields(
    today_str: str, results: list[MarketObservable], resolved_dgs10: float, dgs10_obs_id: str, provider_source: str,
    dgs10_is_fallback: bool, forward_pe: float, symbol_used: str, is_proxy: bool,
) -> None:
    """Forward earnings yield and what it pays above the 10-year Treasury."""
    ey_decimal = 1.0 / forward_pe
    ey_pct = ey_decimal * 100.0
    dgs10_decimal = resolved_dgs10 / 100.0
    erp_decimal = ey_decimal - dgs10_decimal
    erp_pct = erp_decimal * 100.0
    valuation_confidence = "low" if is_proxy else "high"
    proxy_note = "Equal-weight harmonic-mean forward P/E of top S&P 500 holdings, not the index itself" if is_proxy else ""

    # Forward Earnings Yield Observable
    obs_ey = MarketObservable(
        observable_id="obs_ey_gspc",
        asset_bucket="equities",
        region="US",
        indicator="S&P 500 Forward Earnings Yield",
        value=f"{ey_pct:.2f}",
        unit="%",
        observed_at=today_str,
        source_file="valuation.py",
        provider=f"Yahoo Finance ({symbol_used})",
        confidence=valuation_confidence,
        is_valid=True,
        observable_type="valuation",
        calculation_method="1 / ForwardPE",
        metadata={
            "forward_pe": round(forward_pe, 2),
            "earnings_yield_decimal": round(ey_decimal, 6),
            "earnings_yield_pct": round(ey_pct, 2),
            "symbol_used": symbol_used,
            "is_proxy": is_proxy,
            **({"proxy_note": proxy_note} if is_proxy else {}),
        }
    )
    results.append(obs_ey)

    # Equity Risk Premium (ERP) Observable
    obs_erp = MarketObservable(
        observable_id="obs_erp_gspc",
        asset_bucket="equities",
        region="US",
        indicator="S&P 500 Equity Risk Premium (ERP)",
        value=f"{erp_pct:.2f}",
        unit="%",
        observed_at=today_str,
        source_file="valuation.py",
        provider=f"Yahoo Finance ({symbol_used}) & {provider_source} (DGS10)",
        # Fail closed: an ERP built on the static offline DGS10 is not a market reading.
        confidence="low" if dgs10_is_fallback else valuation_confidence,
        is_valid=not dgs10_is_fallback,
        status="unverified" if dgs10_is_fallback else "verified",
        stale_reason="DGS10 unavailable — ERP not computed from a live 10Y yield" if dgs10_is_fallback else "",
        observable_type="valuation",
        calculation_method="(1 / ForwardPE) - 10Y Treasury Yield",
        input_observable_ids=["obs_ey_gspc"] + ([dgs10_obs_id] if dgs10_obs_id else []),
        metadata={
            "forward_pe": round(forward_pe, 2),
            "dgs10": round(resolved_dgs10, 2),
            "erp_decimal": round(erp_decimal, 6),
            "erp_pct": round(erp_pct, 2),
            "threshold_decimal": VALUATION_RICH_ERP_THRESHOLD,
            "is_rich": erp_decimal < VALUATION_RICH_ERP_THRESHOLD,
            "symbol_used": symbol_used,
            "is_proxy": is_proxy,
            "dgs10_source": provider_source,
        }
    )
    results.append(obs_erp)


def _add_missing_premium(
    today_str: str, results: list[MarketObservable], trailing_pe: Optional[float], trailing_symbol_used: str,
) -> None:
    """Without a forward P/E there is no premium; the trailing P/E is shown on its own."""
    # Safe Fallback State when Forward P/E is missing
    log.warning("Forward P/E missing across ^GSPC, SPY, VOO. Setting ERP.is_valid = False.")
    obs_erp_invalid = MarketObservable(
        observable_id="obs_erp_gspc",
        asset_bucket="equities",
        region="US",
        indicator="S&P 500 Equity Risk Premium (ERP)",
        value="N/A",
        unit="%",
        observed_at=today_str,
        source_file="valuation.py",
        provider="Yahoo Finance",
        confidence="low",
        is_valid=False,
        stale_reason="Missing forwardPE from all benchmark symbols (^GSPC, SPY, VOO)",
        observable_type="valuation",
        calculation_method="(1 / ForwardPE) - 10Y Treasury Yield",
        metadata={"threshold_decimal": VALUATION_RICH_ERP_THRESHOLD}
    )
    results.append(obs_erp_invalid)

    # If Trailing P/E exists, isolate it as a separate observable without using it for ERP
    if trailing_pe is not None and trailing_pe > 0:
        obs_tpe = MarketObservable(
            observable_id="obs_trailing_pe_gspc",
            asset_bucket="equities",
            region="US",
            indicator="S&P 500 Trailing P/E Ratio",
            value=f"{trailing_pe:.2f}",
            unit="ratio",
            observed_at=today_str,
            source_file="valuation.py",
            provider=f"Yahoo Finance ({trailing_symbol_used})",
            confidence="medium",
            is_valid=True,
            observable_type="valuation",
            calculation_method="Trailing P/E from Yahoo Finance",
            metadata={
                "trailing_pe": round(trailing_pe, 2),
                "symbol_used": trailing_symbol_used,
                "note": "Isolated trailing P/E; NOT used for ERP or forward valuation calculations."
            }
        )
        results.append(obs_tpe)


def build_valuation_observables(
    existing_observables: Optional[list[MarketObservable]] = None,
    ticker_info_getter: Optional[Callable[[str], dict[str, Any]]] = None,
    dgs10_value: Optional[float] = None,
) -> list[MarketObservable]:
    """
    Build Equity Risk Premium (ERP), Forward Earnings Yield, and isolation for Trailing P/E.
    Strict lookup order: ^GSPC -> SPY -> VOO.
    Only forwardPE is used for ERP and Forward Earnings Yield.
    If forwardPE is missing, sets ERP.is_valid = False and fallback to trailingPE as a separate observable.
    """
    if existing_observables is None:
        existing_observables = []
    if ticker_info_getter is None:
        ticker_info_getter = _default_ticker_info_getter

    today_str = datetime.now().strftime("%Y-%m-%d")
    results: list[MarketObservable] = []

    resolved_dgs10, dgs10_obs_id, provider_source, dgs10_is_fallback = _resolve_dgs10(
        existing_observables, dgs10_value,
    )
    _add_dgs10(existing_observables, today_str, results, resolved_dgs10, dgs10_obs_id, provider_source)
    forward_pe, symbol_used, is_proxy, trailing_pe, trailing_symbol_used = _find_forward_pe(ticker_info_getter)

    # 3. Create Observables based on rules
    if forward_pe is not None and forward_pe > 0:
        _add_forward_yields(
            today_str, results, resolved_dgs10, dgs10_obs_id, provider_source, dgs10_is_fallback, forward_pe,
            symbol_used, is_proxy,
        )
    else:
        _add_missing_premium(today_str, results, trailing_pe, trailing_symbol_used)

    return results


def _is_exact_hy_spread_id(obs_id: str) -> bool:
    oid = (obs_id or "").lower()
    return oid == "obs_hy_spread" or "bamlh0a0hym2" in oid or "hy_oas" in oid


def _is_hy_credit_spread_observable(obs: MarketObservable) -> bool:
    """Return True only for actual HY Credit Spread/OAS series, never bond ETF prices (e.g. HYG)."""
    if not getattr(obs, "is_valid", False):
        return False
    oid = (getattr(obs, "observable_id", "") or "").lower()
    indicator = (getattr(obs, "indicator", "") or "").lower()
    unit = (getattr(obs, "unit", "") or "").strip().lower()

    if _is_exact_hy_spread_id(oid):
        return True
    if unit in ("usd", "$", "ratio", "shares"):
        return False
    if any(tok in oid or tok in indicator for tok in ("etf", "(hyg)", "_hyg_", "hyg/", "/hyg", "ratio")):
        return False
    return "high yield" in indicator and ("spread" in indicator or "oas" in indicator)


def build_credit_spread_observable(
    existing_observables: Optional[list[MarketObservable]] = None,
    fred_getter: Optional[Callable[[str], Optional[float]]] = None,
) -> Optional[MarketObservable]:
    """
    Build or enhance High Yield Credit Spread observable (BAMLH0A0HYM2).
    Tool produces data with machine-readable metadata; validator checks warning conditions.
    """
    if existing_observables is None:
        existing_observables = []
    today_str = datetime.now().strftime("%Y-%m-%d")

    # Prefer exact BAMLH0A0HYM2 / obs_hy_spread IDs first, then non-ETF High Yield Spread/OAS
    candidates = [o for o in existing_observables if _is_hy_credit_spread_observable(o)]
    candidates.sort(key=lambda o: 0 if _is_exact_hy_spread_id(getattr(o, "observable_id", "")) else 1)
    for obs in candidates:
        val_num = _parse_val_to_float(obs.value)
        if val_num is not None:
            obs.observable_type = "valuation"
            obs.metadata.update({
                "hy_spread_pct": val_num,
                "danger_threshold": CREDIT_SPREAD_DANGER_THRESHOLD,
                "widening_3m_bps_threshold": CREDIT_SPREAD_WIDENING_3M_BPS,
            })
            return obs

    # If not present, try fetching or using getter
    val: Optional[float] = None
    if fred_getter is not None:
        val = fred_getter("BAMLH0A0HYM2")
    else:
        try:
            api_key = os.getenv("FRED_API_KEY")
            if api_key:
                with check("macro.fred", "BAMLH0A0HYM2") as answer:
                    s = answer.got(Fred(api_key=api_key).get_series("BAMLH0A0HYM2").dropna())
                if not s.empty:
                    val = float(s.iloc[-1])
        except Exception as e:
            log.debug(f"Could not fetch BAMLH0A0HYM2 from FRED: {e}")

    if val is not None and val > 0:
        obs_hy = MarketObservable(
            observable_id="obs_hy_spread",
            asset_bucket="fixed_income",
            region="US",
            indicator="High Yield Bond Spread (ICE BofA)",
            value=f"{val:.2f}",
            unit="% pts",
            observed_at=today_str,
            source_file="valuation.py",
            provider="FRED (BAMLH0A0HYM2)",
            confidence="high",
            is_valid=True,
            observable_type="valuation",
            metadata={
                "hy_spread_pct": round(val, 2),
                "danger_threshold": CREDIT_SPREAD_DANGER_THRESHOLD,
                "widening_3m_bps_threshold": CREDIT_SPREAD_WIDENING_3M_BPS,
            }
        )
        return obs_hy

    return None


def _default_damodaran_page_fetcher(url: str) -> Optional[str]:
    """GET the page HTML (10 s timeout); None on any network or HTTP failure."""
    import requests

    try:
        with check("macro.risk_premium"):
            resp = requests.get(url, timeout=10, headers={"User-Agent": "invest-agents-macro/1.0"})
            resp.raise_for_status()
        return resp.text
    except Exception as e:  # network is optional: the DCF falls back to the dated policy constant
        log.info("[DAMODARAN ERP] | fetch failed | %s", e)
        return None


def build_damodaran_erp_observable(
    page_fetcher: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[MarketObservable]:
    """Monthly implied ERP from Damodaran's home page as the CAPM premium observable.

    Returns None when the page cannot be read or the line does not parse; the DCF then uses the
    dated policy constant in core.equity_analytics.erp_policy (with its lineage flag).
    """
    from core.equity_analytics.erp_policy import DAMODARAN_HOME_URL, parse_damodaran_implied_erp

    html = (page_fetcher or _default_damodaran_page_fetcher)(DAMODARAN_HOME_URL)
    if not html:
        return None
    parsed = parse_damodaran_implied_erp(re.sub(r"<[^>]+>", " ", html))
    if parsed is None:
        log.warning("[DAMODARAN ERP] | implied ERP line not found | page layout may have changed")
        return None
    value, as_of = parsed
    log.info("[DAMODARAN ERP] | %s%% | as of %s", value, as_of.isoformat())
    return MarketObservable(
        observable_id="obs_us_damodaran_erp",
        asset_bucket="equities",
        region="US",
        indicator="US Implied ERP (Damodaran, trailing 12m, adjusted payout)",
        value=str(value),
        unit="%",
        observed_at=as_of.isoformat(),
        source_file="valuation.py",
        provider="Damodaran Online",
        observable_type="valuation",
        calculation_method="Damodaran monthly implied ERP, read from home page",
        metadata={"source_url": DAMODARAN_HOME_URL, "publication_cadence": "monthly"},
    )
