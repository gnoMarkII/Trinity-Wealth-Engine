"""Everything that the analysis of a stock asks from outside."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.company_data.models import Part
from core.data_health import check
from core.equity_analytics.management_credibility import CredibilityAssessment, assess_management_credibility
from core.logger import get_logger
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import InsiderConviction, SmartMoneyFlags, TacticalSetup
from tools.macro.evaluation import load_latest_macro_observables
from tools.macro.valuation import _find_dgs10_in_observables
from tools.market.asset_resolver import resolve_asset
from tools.market.company_data.bootstrap import get_company_data
from tools.market.earnings_momentum import fetch_earnings_revision_data
from tools.market.equity_rules_engine import load_latest_macro_regime_context
from tools.market.financial_autopsy import FinancialAutopsySnapshot, get_financial_autopsy
from tools.market.fundamentals_currency import NormalizedFundamentals, normalize_fundamentals
from tools.market.guidance_engine import extract_verified_earnings_guidance
from tools.market.latest_price import get_latest_price
from tools.market.ownership import compute_canonical_insider_conviction, compute_smart_money_flags
from tools.market.peer_valuation import fetch_peer_metrics
from tools.market.pit_fundamentals_ledger import compute_pit_multiple_bands
from tools.market.quant_engine import (
    _get_price_history, compute_beta, compute_mdd, compute_price_percentile, compute_technical_indicators, compute_volatility,
)
from tools.market.technical import compute_tactical_setup

log = get_logger(__name__)

# ThaiDEX SET50 ETF: daily history exists on Yahoo while ^SET.BK returns a single bar.
TH_BETA_PROXY_BENCHMARK = "TDEX.BK"


@dataclass(frozen=True)
class Company:
    """The company summary and its accounts, already in the currency in which the share trades."""

    ticker: str  # as it was asked for
    market: str
    raw_symbol: str
    provider_symbol: str
    info: Dict[str, Any]
    autopsy: Optional[FinancialAutopsySnapshot]
    currency: NormalizedFundamentals
    may_judge_price: bool
    data_ids: Dict[str, str]
    flags: Tuple[str, ...]

    @property
    def symbol(self) -> str:
        return self.raw_symbol.strip().upper()

    @property
    def currency_blocked(self) -> bool:
        return not self.currency.basis.is_usable


@dataclass(frozen=True)
class Prices:
    year: Optional[pd.DataFrame]
    quote_price: Optional[float]  # asked for only without a price history
    benchmark: str
    beta: Optional[float]
    beta_quality: Any
    beta_benchmark_flags: Tuple[str, ...]
    volatility_pct: Optional[float]
    volatility_quality: Any
    mdd_pct: Optional[float]
    mdd_quality: Any
    technicals: Optional[Dict[str, Any]]
    technicals_quality: Any
    percentile_5y: Optional[float]
    zscore_5y: Optional[float]
    percentile_quality: Any


@dataclass(frozen=True)
class Surroundings:
    """What can only be asked for once the sector, the price and the P/E of the company are known."""

    peers: List[dict]
    revisions: Optional[dict]
    revisions_flag: Optional[str]
    macro_registry: Any
    insiders: InsiderConviction
    insider_flags: List[str]
    smart_money: SmartMoneyFlags
    smart_money_flags: List[str]
    tactical: TacticalSetup
    tactical_flags: List[str]
    pit_bands: Any  # None when they could not be worked out
    guidance: Any
    guidance_flags: List[str]
    macro_context: Optional[Dict[str, Any]]
    credibility: Optional[CredibilityAssessment]


def fetch_company(ticker: str, market: str) -> Company:
    resolved = resolve_asset(ticker, market_hint=market)
    provider_symbol = resolved.provider_symbol or ticker.strip().upper()

    autopsy_result = get_financial_autopsy(resolved)
    autopsy = autopsy_result.snapshot

    data_ids = dict(autopsy.data_ids) if autopsy else {}
    old_parts = dict(autopsy.old_parts) if autopsy else {}
    may_judge_price = autopsy.may_judge_price if autopsy else True
    flags: list[str] = []
    try:
        profile = get_company_data().get(provider_symbol, Part.PROFILE)
        info = profile.content
        data_ids[Part.PROFILE.value] = profile.id
        if profile.is_old:
            old_parts[Part.PROFILE.value] = profile.day
            may_judge_price = may_judge_price and profile.may_judge_price(datetime.now(timezone.utc))
        elif not profile.is_whole:
            flags.append("company_data_half:profile")
    except Exception as e:
        log.warning("compute_equity_quant_signals: no company data for %s: %s", provider_symbol, e)
        info = {}

    flags += [f"company_data_old:{part}:{day}" for part, day in sorted(old_parts.items())]
    if autopsy and autopsy.ttm_period and autopsy.filed_on:
        flags.append(f"accounts_from_sec:{autopsy.ttm_period.fiscal_period_end[:10]}:{autopsy.filed_on}")
    if autopsy and autopsy.one_off_gain:
        gain = autopsy.one_off_gain
        sizes = [gain.reported] if gain.taken_out is None else [gain.reported, gain.taken_out]
        flags.append(":".join((
            "one_off_gain_unclear" if gain.taken_out is None else "one_off_gain_left_out", gain.period_end,
            *(f"{size / 1e6:.0f}" for size in sizes),
        )))
    if not may_judge_price:
        flags.append("company_data_too_old:valuation")

    # Reporting-currency basis: every money figure must be in the trading
    # currency before it meets price/market cap (ADRs, USD-reporting SET names).
    fundamentals_ccy = normalize_fundamentals(info, autopsy, market_currency="THB" if market == "TH" else "USD")
    return Company(
        ticker=ticker, market=market, raw_symbol=resolved.raw_symbol, provider_symbol=provider_symbol, info=fundamentals_ccy.info,
        autopsy=fundamentals_ccy.autopsy, currency=fundamentals_ccy, may_judge_price=may_judge_price, data_ids=data_ids, flags=tuple(flags),
    )


def fetch_prices(company: Company) -> Prices:
    symbol, market = company.provider_symbol, company.market
    year = None
    try:
        year = _get_price_history(symbol, "1y")
    except Exception as e:
        log.warning("compute_equity_quant_signals: _get_price_history failed for %s: %s", symbol, e)

    benchmark = "^SET.BK" if market == "TH" else "^GSPC"
    beta, beta_quality = compute_beta(symbol, benchmark=benchmark)
    beta_benchmark_flags: tuple[str, ...] = ()
    if market == "TH" and beta is None:
        # Yahoo serves only the latest bar for ^SET.BK; the SET50 tracker ETF stands in, flagged.
        proxy_beta, proxy_quality = compute_beta(symbol, benchmark=TH_BETA_PROXY_BENCHMARK)
        if proxy_beta is not None:
            beta, beta_quality, benchmark = proxy_beta, proxy_quality, TH_BETA_PROXY_BENCHMARK
            beta_benchmark_flags = ("beta_benchmark_proxy:beta",)
    volatility_pct, volatility_quality = compute_volatility(symbol)
    mdd_pct, mdd_quality = compute_mdd(symbol)
    technicals, technicals_quality = compute_technical_indicators(symbol)
    # A percentile of the price, not of a valuation multiple (see its docstring).
    percentile_5y, zscore_5y, percentile_quality = compute_price_percentile(symbol)
    return Prices(
        year=year, quote_price=get_latest_price(symbol) if year is None or year.empty else None,
        benchmark=benchmark, beta=beta, beta_quality=beta_quality, beta_benchmark_flags=beta_benchmark_flags,
        volatility_pct=volatility_pct, volatility_quality=volatility_quality, mdd_pct=mdd_pct, mdd_quality=mdd_quality,
        technicals=technicals, technicals_quality=technicals_quality,
        percentile_5y=percentile_5y, zscore_5y=zscore_5y, percentile_quality=percentile_quality,
    )


def fetch_surroundings(
    company: Company, prices: Prices, info: Dict[str, Any], price: Optional[float], judged_pe: Optional[float],
) -> Surroundings:
    """`info` is that of the basis: its sector is another one than Yahoo's for a hidden lender."""
    symbol, market = company.provider_symbol, company.market
    peers = fetch_peer_metrics(info.get("sector"), exclude_ticker=company.raw_symbol, market=market)
    revisions, revisions_flag = fetch_earnings_revision_data(symbol)
    macro_registry = _with_a_fresh_ten_year_yield(load_latest_macro_observables(), market)
    insiders, insider_flags = compute_canonical_insider_conviction(symbol, market=market)
    smart_money, smart_money_flags = _smart_money(symbol, info, insiders)
    tactical, tactical_flags = compute_tactical_setup(symbol, market=market, current_price=price, price_history_df=prices.year)
    pit_bands = None
    try:
        pit_bands = compute_pit_multiple_bands(company.symbol, current_pe=judged_pe)
    except Exception as pit_err:
        log.debug("compute_pit_multiple_bands skipped for %s: %s", symbol, pit_err)
    periods = company.autopsy.periods if company.autopsy else []
    guidance, guidance_flags = extract_verified_earnings_guidance(
        ticker=company.symbol, target_fiscal_period=periods[0].fiscal_period_end if periods else None,
    )
    return Surroundings(
        peers=peers, revisions=revisions, revisions_flag=revisions_flag, macro_registry=macro_registry,
        insiders=insiders, insider_flags=insider_flags, smart_money=smart_money, smart_money_flags=smart_money_flags,
        tactical=tactical, tactical_flags=tactical_flags, pit_bands=pit_bands, guidance=guidance, guidance_flags=guidance_flags,
        macro_context=load_latest_macro_regime_context(), credibility=_management_credibility(company.symbol),
    )


def _smart_money(symbol: str, info: Dict[str, Any], insiders: InsiderConviction) -> Tuple[SmartMoneyFlags, List[str]]:
    has_filtered_form4 = bool(
        insiders and insiders.status not in ("unavailable", "not_applicable") and insiders.data_status == "available"
    )
    if not has_filtered_form4:
        return compute_smart_money_flags(symbol, info)
    return compute_smart_money_flags(
        symbol,
        info,
        has_10b51_filtered_data=True,
        discretionary_buy_count=insiders.open_market_p_count_90d,
        discretionary_sell_count=insiders.unflagged_s_count_90d,
    )


def _with_a_fresh_ten_year_yield(macro_registry: Any, market: str) -> Any:
    # Ensure fresh 10Y yield for US equities if vault snapshot is stale (non-mock, non-test environment)
    if market == "US" and "PYTEST_CURRENT_TEST" not in os.environ and isinstance(macro_registry, dict) and "MagicMock" not in type(macro_registry).__name__ and macro_registry:
        now_dt = datetime.now(timezone.utc)
        dgs10_val, dgs10_id = _find_dgs10_in_observables(list(macro_registry.values()))
        obs_item = macro_registry.get(dgs10_id) if dgs10_id else None
        obs_date_str = getattr(obs_item, "observed_at", None) if obs_item else None
        is_dgs10_stale = True
        if obs_date_str and isinstance(obs_date_str, str):
            try:
                obs_d = datetime.strptime(obs_date_str[:10], "%Y-%m-%d").date()
                if (now_dt.date() - obs_d).days <= 7:
                    is_dgs10_stale = False
            except Exception:
                pass
        if is_dgs10_stale and obs_item and getattr(obs_item, "source_file", "") != "mock" and "MagicMock" not in type(obs_item).__name__:
            try:
                import yfinance as yf
                with check("macro.markets", "^TNX") as answer:
                    tnx_ticker = yf.Ticker("^TNX")
                    live_tnx = answer.got(tnx_ticker.fast_info.get("lastPrice"))
                if live_tnx and float(live_tnx) > 0:
                    today_str = now_dt.strftime("%Y-%m-%d")
                    macro_registry["obs_dgs10_live"] = MarketObservable(
                        observable_id="obs_dgs10_live",
                        asset_bucket="fixed_income",
                        region="US",
                        indicator="10-Year Treasury Constant Maturity Rate",
                        value=f"{float(live_tnx):.2f}",
                        unit="%",
                        observed_at=today_str,
                        source_file="live_market",
                        provider="Yahoo Finance (^TNX)",
                        confidence="high",
                        is_valid=True,
                        observable_type="economic_indicator",
                    )
            except Exception as tnx_err:
                log.warning("Could not fetch live ^TNX for fresh DCF: %s", tnx_err)
    return macro_registry


def _management_credibility(ticker: str) -> Optional[CredibilityAssessment]:
    """Promise-ledger credibility for the scorecard (penalty only); None when no ledger is cached."""
    from core.promise_check.scoring import compute_promise_scores
    from tools.market.adapters.transcript_vault_adapter import read_promise_ledger_if_present

    ledger = read_promise_ledger_if_present(ticker)
    if not ledger:
        return None
    try:
        scores = compute_promise_scores(ledger)
    except Exception as exc:  # a malformed ledger must not break the analysis
        log.warning("[CREDIBILITY] | ledger scoring failed | %s: %s", ticker, exc)
        return None
    call_dates = []
    for call in ledger.get("calls") or []:
        if call.get("retired") or call.get("status") != "ok":
            continue
        try:
            call_dates.append(datetime.strptime(str(call.get("date"))[:10], "%Y-%m-%d").date())
        except ValueError:
            continue
    return assess_management_credibility(
        scores.get("credibility"), scores.get("confidence"),
        max(call_dates) if call_dates else None, datetime.now(timezone.utc).date(),
    )
