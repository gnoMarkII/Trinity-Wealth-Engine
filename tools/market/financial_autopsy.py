"""Typed Financial Autopsy สำหรับดึงและคำนวณข้อมูลการเงินย้อนหลัง 3-5 ปีจริง (FCF, Debt, Payout Ratio)"""
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Tuple, Union
from datetime import date, datetime, timezone
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import time
from core.company_data.filed_accounts import LINES, FiledPeriod
from core.company_data.four_quarters import (
    AccountsPeriod, better_of, growth_of_the_newest, newest_four_quarters, total_of_the_source,
)
from core.company_data.models import CompanyAnswer, Part
from core.company_data.one_off import OneOffGain
from core.equity_analytics.sector_policy import is_balance_sheet_business
import pandas as pd
from langchain_core.tools import tool
from core.logger import get_logger
from schemas.micro_quant_schemas import PiotroskiFScoreBreakdown, DataStatus
from tools.market.asset_resolver import AssetClass, ResolvedAsset, resolve_asset
from tools.market.autopsy.models import (
    FinancialAutopsyFetchResult,
    FinancialAutopsyPeriod,
    FinancialAutopsySnapshot,
    OneOffGainItem,
)
from tools.market.autopsy.tables import Tables, read_year, year_ends
from tools.market.company_data.accounts_tables import CASH_FLOW, INCOME, table_of
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_data.filed_quarters import filed_four_quarters, is_on, one_off_gain
from tools.market.company_data.sec_source import CURRENCY
from tools.market.company_data.tables import unpack
from tools.market.company_data.yahoo_source import QUARTERLY, TRAILING, YEARLY
from tools.market.company_facts_source import (
    OPERATING_INCOME_BEFORE_SPECIAL,
    debt_with_leases,
    read_common_equity,
    read_company_facts,
)

log = get_logger(__name__)

from threading import BoundedSemaphore
from core.portfolio.security_identity import market_currency, resolve_market

_SHARED_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="yf_autopsy_pool")
_POOL_SEMAPHORE = BoundedSemaphore(4)


class ProviderBusyError(Exception):
    """Raised when bounded pool semaphore cannot be acquired within admission deadline."""
    pass


def _run_with_deadline(func, args, timeout_sec: float, admission_timeout: float = 0.5):
    if not _POOL_SEMAPHORE.acquire(timeout=admission_timeout):
        raise ProviderBusyError("PROVIDER_BUSY: Autopsy thread pool saturated")
    def _worker():
        try:
            return func(*args)
        finally:
            _POOL_SEMAPHORE.release()
    future = _SHARED_POOL.submit(_worker)
    try:
        return future.result(timeout=timeout_sec)
    except (FuturesTimeoutError, TimeoutError) as e:
        future.cancel()
        raise FuturesTimeoutError(f"Operation timed out after {timeout_sec}s") from e


# --- Caches ---
_AUTOPSY_ERROR_CACHE: Dict[str, Tuple[FinancialAutopsyFetchResult, float]] = {}
_ERROR_TTL_SECONDS = 60.0


def _build_rolling_ttm_period(q_financials: Any, q_cashflow: Any) -> Optional[AccountsPeriod]:
    return newest_four_quarters(table_of(q_financials, INCOME), table_of(q_cashflow, CASH_FLOW))


def _quarters_lag(info: dict, q_financials: Any) -> bool:
    """Whether the company has filed, or may have filed, a quarter that the table of quarters does not have yet."""
    newest, filed = max(table_of(q_financials, INCOME), default=None), read_company_facts(info).latest_quarter
    return newest is not None and (filed is None or (filed - newest).days > 10)


def _as_period(four_quarters: Optional[AccountsPeriod], operating_income_is_filed: bool = False) -> Optional[FinancialAutopsyPeriod]:
    if four_quarters is None:
        return None
    figures, is_from_sec = four_quarters.figures, isinstance(four_quarters, FiledPeriod)
    paid, profit = figures.get("dividends_paid"), figures["net_income"]
    return FinancialAutopsyPeriod(
        **{name: None if amount is None else float(amount) for name, amount in figures.items() if name != "dividends_paid"},
        fiscal_period_end=f"{four_quarters.end.isoformat()} (TTM)",
        dividends_paid=None if paid is None else -float(paid),
        payout_ratio_pct=float(round(paid / profit * 100, 2)) if paid is not None and profit and profit > 0 else None,
        operating_income_is_filed=figures["operating_income"] is not None and operating_income_is_filed,
        source="sec" if is_from_sec else "yahoo",
        source_tier="filing_authoritative",
        period_type="ttm",
    )


def lasting_operating_income(accounts: FinancialAutopsySnapshot) -> Optional[float]:
    """Of the last four quarters, without a gain that comes once."""
    profit = accounts.ttm_period.operating_income if accounts.ttm_period else None
    gain = accounts.one_off_gain.taken_out if accounts.one_off_gain else None
    return float(Decimal(str(profit)) - Decimal(str(gain))) if profit is not None and gain else profit


def interest_and_profit(accounts: FinancialAutopsySnapshot) -> Tuple[Optional[float], Optional[float]]:
    """Interest and the operating profit that paid it, both of the last four quarters or, where the source lacks the
    interest of one of them, both of the last year. Newer profit beside older interest makes growing debt look safe."""
    latest = accounts.periods[0] if accounts.periods else None
    for period in (accounts.ttm_period, latest):
        operating = lasting_operating_income(accounts) if period is accounts.ttm_period else period.operating_income if period else None
        profit = None if period is None else period.ebit if operating is None else operating
        if profit is not None and period.interest_expense:
            return period.interest_expense, profit
    return (latest.interest_expense, None) if latest else (None, None)


def _filed_four_quarters(
    symbol: str, yahoos: AccountsPeriod, year: FinancialAutopsyPeriod, newest_known: Optional[date],
) -> Optional[Tuple[FiledPeriod, CompanyAnswer]]:
    """Nothing when the SEC does not answer either: the analysis then goes on with what Yahoo has."""
    known, year_end = [yahoos], date.fromisoformat(year.fiscal_period_end[:10])
    if (yahoos.end - year_end).days > 10:
        known.append(AccountsPeriod(year_end, {
            line: Decimal(str(amount)) for line in LINES if (amount := getattr(year, line)) is not None
        }))
    try:
        return _run_with_deadline(filed_four_quarters, (symbol, known, newest_known), timeout_sec=10.0, admission_timeout=2.0)
    except Exception as exc:
        log.warning("get_financial_autopsy: nothing from the SEC for %s: %s", symbol, type(exc).__name__)
        return None


def _one_off_gain(symbol: str, four_quarters: AccountsPeriod) -> Optional[Tuple[OneOffGain, CompanyAnswer]]:
    try:
        return _run_with_deadline(one_off_gain, (symbol, four_quarters), timeout_sec=10.0, admission_timeout=2.0)
    except Exception as exc:
        log.warning("get_financial_autopsy: one-off gains of %s not looked up: %s", symbol, type(exc).__name__)
        return None


def _as_item(gain: OneOffGain) -> OneOffGainItem:
    return OneOffGainItem(
        reported=float(gain.filed.amount), taken_out=None if gain.taken_out is None else float(gain.taken_out),
        period_end=gain.filed.end.isoformat(), filed_on=gain.filed.filed, report=gain.filed.report,
    )


def _fetch_autopsy_raw(provider_symbol: str) -> Tuple[Any, ...]:
    """The company's data as every reader gets it, last the answers that it comes from."""
    data = get_company_data()
    profile = data.get(provider_symbol, Part.PROFILE)
    statements = data.get(provider_symbol, Part.STATEMENTS)
    answers = [profile, statements]
    tables = {name: unpack(statements.content[name]) for name in (*YEARLY, *QUARTERLY)}
    q_financials, q_cashflow = tables["quarterly_financials"], tables["quarterly_cashflow"]
    trailing = None
    quarters = _build_rolling_ttm_period(q_financials, q_cashflow)
    if _quarters_lag(profile.content, q_financials) or quarters is None or quarters.lacks_a_quarter:
        answers.append(data.get(provider_symbol, Part.TRAILING))
        trailing = tuple(unpack(answers[-1].content[name]) for name in TRAILING)
    return (
        profile.content, *(tables[name] for name in YEARLY), q_financials, q_cashflow, statements.content["currencies"],
        tables["quarterly_balance_sheet"], trailing, answers,
    )


def _resolve_statement_currency(
    info: Dict[str, Any], trading: str, by_end: Optional[Dict[str, str]]
) -> Tuple[Optional[str], List[str]]:
    """Return (currency of the accounts or None, notes on periods in another one)."""
    from tools.market.financials.domain.reporting_currency import resolve_reporting_currency

    if by_end:
        return resolve_reporting_currency(by_end, trading)
    # The quote's own field is wrong for some companies, so alone it only confirms the usual case.
    return (trading if read_company_facts(info, trading).quoted_accounts_currency == trading else None), []


class _Raw(NamedTuple):
    """What `_fetch_autopsy_raw` gives. An older source may leave the last ones out."""

    info: Dict[str, Any] = {}
    income: Any = None
    cash_flow: Any = None
    balance_sheet: Any = None
    quarterly_income: Any = None
    quarterly_cash_flow: Any = None
    currencies: Optional[Dict[str, str]] = None
    quarterly_balance_sheet: Any = None
    trailing: Optional[Tuple[Any, Any]] = None
    answers: List[CompanyAnswer] = []

    def tables(self) -> Tables:
        income, cash_flow = self.trailing or (None, None)
        return Tables(
            self.income, self.cash_flow, self.balance_sheet, self.quarterly_income, self.quarterly_cash_flow,
            self.quarterly_balance_sheet, income, cash_flow,
        )


def _refused(
    asset: ResolvedAsset, status: Literal["unavailable", "error"], code: str, message: str,
    remember_as: Optional[str] = None, now: float = 0.0,
) -> FinancialAutopsyFetchResult:
    result = FinancialAutopsyFetchResult(asset=asset, status=status, error_code=code, error_message=message)
    if remember_as is not None:
        _AUTOPSY_ERROR_CACHE[remember_as] = (result, now)
    return result


def _ask_for_raw(asset: ResolvedAsset, prov_sym: str, now: float) -> Union[_Raw, FinancialAutopsyFetchResult]:
    try:
        raw = _run_with_deadline(_fetch_autopsy_raw, (prov_sym,), timeout_sec=10.0, admission_timeout=10.0)
        return _Raw(*raw[:len(_Raw._fields)]) if isinstance(raw, (tuple, list)) else _Raw()
    except ProviderBusyError as e:
        log.warning("get_financial_autopsy busy for %s: %s", prov_sym, e)
        # not remembered: the source was not asked
        return _refused(asset, "error", "PROVIDER_BUSY", "Autopsy thread pool saturated (max_workers=4)")
    except (FuturesTimeoutError, TimeoutError):
        log.warning("get_financial_autopsy timed out after 10s for %s", prov_sym)
        return _refused(asset, "error", "PROVIDER_TIMEOUT", "Yahoo Finance request timed out after 10s", prov_sym, now)
    except Exception as e:
        log.warning("get_financial_autopsy failed for %s: %s", prov_sym, e)
        return _refused(asset, "error", "PROVIDER_ERROR", str(e) or type(e).__name__, prov_sym, now)


def _health_summary(
    latest: FinancialAutopsyPeriod, current_pe: Optional[float], forward_pe: Optional[float], currency_notes: List[str],
) -> str:
    notes = []
    if latest.free_cash_flow is not None and latest.total_debt is not None:
        if latest.total_debt > 0:
            ratio = latest.free_cash_flow / latest.total_debt
            if ratio < 0:
                notes.append("Negative FCF relative to Debt")
            elif ratio < 0.1:
                notes.append("Low FCF/Debt coverage (<10%)")
            else:
                notes.append(f"FCF/Debt: {ratio:.2f}x")
        elif latest.free_cash_flow > 0:
            notes.append("Positive FCF with zero reported debt")
    if current_pe is not None:
        notes.append(f"PE: {current_pe:.1f}")
    if forward_pe is not None:
        notes.append(f"Fwd PE: {forward_pe:.1f}")
    notes.extend(currency_notes)
    return "; ".join(notes) if notes else "Basic financial statements verified"


@dataclass(frozen=True)
class _LastFourQuarters:
    figures: Optional[AccountsPeriod]
    is_filed: bool  # whether its operating profit is the one that the company filed
    answers: List[CompanyAnswer]
    gain: Optional[OneOffGain] = None


def _last_four_quarters(tables: Tables, newest_year: Any, answers: List[CompanyAnswer]) -> _LastFourQuarters:
    """The sum of the quarters or Yahoo's own total, whichever is newer and complete."""
    income = table_of(tables.quarterly_income, INCOME)
    total = total_of_the_source(
        table_of(tables.trailing_income, INCOME), table_of(tables.trailing_cash_flow, CASH_FLOW),
        not_before=max(income, default=None) or pd.to_datetime(newest_year).date(),
    )
    figures = better_of(_build_rolling_ttm_period(tables.quarterly_income, tables.quarterly_cash_flow), total)
    used = tables.trailing_income if figures is total else tables.quarterly_income
    return _LastFourQuarters(figures, used is not None and OPERATING_INCOME_BEFORE_SPECIAL in used.index, answers)


def _with_the_filed_ones(
    known: _LastFourQuarters, prov_sym: str, latest_year: FinancialAutopsyPeriod, newest_quarter: Optional[date],
) -> _LastFourQuarters:
    """The SEC's, where it has a newer quarter than Yahoo, and a gain that comes once."""
    if known.figures is None or known.figures.lacks_a_quarter:
        return known
    figures, is_filed, answers = known.figures, known.is_filed, known.answers
    found = _filed_four_quarters(prov_sym, figures, latest_year, newest_quarter)
    if found is not None:
        (figures, answer), is_filed = found, True
        answers = [*answers, answer]
    gain = _one_off_gain(prov_sym, figures)
    if gain is not None and all(a.part is not Part.FILED for a in answers):
        answers = [*answers, gain[1]]
    return _LastFourQuarters(figures, is_filed, answers, gain[0] if gain is not None else None)


def _about_common_equity(
    tables: Tables, currencies: Optional[Dict[str, str]], currency: Optional[str], figures: Optional[AccountsPeriod],
) -> Dict[str, Any]:
    common = read_common_equity(
        tables.quarterly_balance_sheet, tables.balance_sheet, tables.income, currencies, currency, figures,
    )
    return {
        "common_equity": float(common.amount) if common.amount is not None else None,
        "common_equity_day": common.day.isoformat() if common.day else None,
        "common_return_pct": float(common.return_pct) if common.return_pct is not None else None,
        "common_return_average_pct": float(common.average_return_pct) if common.average_return_pct is not None else None,
    }


def _about_the_answers(answers: List[CompanyAnswer]) -> Dict[str, Any]:
    """Where the figures come from and how old they are."""
    fetched = min((a.fetched_at.astimezone() for a in answers), default=datetime.now())
    return {
        "retrieval_timestamp": fetched.strftime("%Y-%m-%d %H:%M:%S"),
        "data_ids": {a.part.value: f"{a.source}:{a.id}" if a.part is Part.FILED else a.id for a in answers},
        "old_parts": {a.part.value: a.day for a in answers if a.is_old},
        "may_judge_price": all(a.may_judge_price(datetime.now(timezone.utc)) for a in answers),
    }


def _make_snapshot(
    asset: ResolvedAsset, prov_sym: str, market: Literal["TH", "US"], raw: _Raw, tables: Tables,
    ends: List[Any], periods: List[FinancialAutopsyPeriod],
) -> FinancialAutopsySnapshot:
    currency = str(raw.info.get("currency") or market_currency(market))
    statement_currency, currency_notes = _resolve_statement_currency(raw.info, currency, raw.currencies)
    facts = read_company_facts(raw.info, currency)
    current_pe = float(facts.trailing_pe) if facts.trailing_pe is not None else None
    forward_pe = float(facts.forward_pe) if facts.forward_pe is not None else None

    latest = periods[0]
    if statement_currency is not None and facts.quoted_accounts_currency == statement_currency:
        latest.total_debt_with_leases = debt_with_leases(latest.total_debt, facts, tables.quarterly_balance_sheet)
    four = _last_four_quarters(tables, ends[0], raw.answers)
    if is_on() and market == "US" and statement_currency == CURRENCY:
        four = _with_the_filed_ones(four, prov_sym, latest, facts.latest_quarter)

    return FinancialAutopsySnapshot(
        ticker=asset.raw_symbol,
        provider_symbol=prov_sym,
        market=market,
        currency=currency,
        statement_currency=statement_currency,
        unit="raw",
        source="Yahoo Finance (yfinance)",
        source_tier="primary_best_effort",
        filed_on=four.figures.filed_on if isinstance(four.figures, FiledPeriod) else None,
        one_off_gain=_as_item(four.gain) if four.gain is not None else None,
        **_about_common_equity(tables, raw.currencies, statement_currency, four.figures),
        **_about_the_answers(four.answers),
        periods=periods,
        ttm_period=_as_period(four.figures, four.is_filed),
        trailing_quarters_growth=growth_of_the_newest(table_of(tables.quarterly_income, INCOME)),
        current_pe=current_pe,
        forward_pe=forward_pe,
        market_cap=float(facts.market_value.amount) if facts.market_value is not None else None,
        health_summary=_health_summary(latest, current_pe, forward_pe, currency_notes),
    )


def get_financial_autopsy(resolved_asset: ResolvedAsset) -> FinancialAutopsyFetchResult:
    """ดึงข้อมูล Snapshot การเงินเชิงลึกย้อนหลัง 3-5 ปีจริง โดย Align วันที่งบให้ตรงกัน และจัดการ timeout 10s พร้อม cache"""
    prov_sym = resolved_asset.provider_symbol or resolved_asset.raw_symbol
    now = time.time()
    if not resolved_asset.eligible_for_financial_autopsy:
        return _refused(
            resolved_asset, "unavailable", "INELIGIBLE_ASSET",
            f"Symbol {resolved_asset.raw_symbol} ({resolved_asset.asset_class}) is not eligible for financial autopsy",
        )
    if prov_sym in _AUTOPSY_ERROR_CACHE:
        remembered, at = _AUTOPSY_ERROR_CACHE[prov_sym]
        if now - at < _ERROR_TTL_SECONDS:
            return remembered
        del _AUTOPSY_ERROR_CACHE[prov_sym]

    raw = _ask_for_raw(resolved_asset, prov_sym, now)
    if isinstance(raw, FinancialAutopsyFetchResult):
        return raw
    market: Literal["TH", "US"] = resolve_market(prov_sym, resolved_asset.market) or "US"
    tables = raw.tables().put_right(market)
    ends = year_ends(tables)
    if not ends:
        return _refused(
            resolved_asset, "unavailable", "NO_FINANCIAL_DATA", f"No statement data available for {prov_sym}", prov_sym, now,
        )
    periods = [period for end in ends if (period := read_year(tables, end)) is not None]
    if not periods:
        return _refused(
            resolved_asset, "unavailable", "NO_FINANCIAL_DATA", f"No periods could be extracted for {prov_sym}", prov_sym, now,
        )
    snapshot = _make_snapshot(resolved_asset, prov_sym, market, raw, tables, ends, periods)
    return FinancialAutopsyFetchResult(asset=resolved_asset, status="success", snapshot=snapshot)


def calculate_piotroski_f_score(
    periods: List[FinancialAutopsyPeriod],
    sector: Optional[str] = None,
    ticker: Optional[str] = None,
) -> PiotroskiFScoreBreakdown:
    """คำนวณ Piotroski F-Score 9 ข้อเต็มรูปแบบ (0-9) พร้อมกฎ Sector Exclusion และ Data Status ชัดเจน"""
    # Same predicate as the DCF exclusion (substring match, so "Banks - Regional" is caught too).
    if is_balance_sheet_business(sector, ticker):
        return PiotroskiFScoreBreakdown(
            f_score=None,
            status="not_applicable",
            is_eligible=False,
            exclusion_reason=f"Sector '{sector}' is excluded from standard Piotroski F-Score (bank/financial/REIT structure)",
        )

    if not periods or len(periods) < 2:
        return PiotroskiFScoreBreakdown(
            f_score=None,
            status="unavailable" if not periods else "partial",
            is_eligible=True,
            exclusion_reason="At least 2 historical periods are required to compute Piotroski F-Score",
        )

    t0 = periods[0]
    t1 = periods[1]

    roa_pos = (t0.net_income > 0) if (t0.net_income is not None) else None

    cfo_pos = (t0.operating_cash_flow > 0) if (t0.operating_cash_flow is not None) else None

    delta_roa = None
    if (t0.net_income is not None and t0.total_assets and t0.total_assets > 0 and
        t1.net_income is not None and t1.total_assets and t1.total_assets > 0):
        roa0 = t0.net_income / t0.total_assets
        roa1 = t1.net_income / t1.total_assets
        delta_roa = roa0 > roa1
    elif t0.net_income is not None and t1.net_income is not None:
        delta_roa = t0.net_income > t1.net_income

    accrual = None
    if t0.operating_cash_flow is not None and t0.net_income is not None:
        accrual = t0.operating_cash_flow > t0.net_income

    delta_lev = None
    # Compare like with like: long-term debt in both years, else total debt in both years.
    if t0.long_term_debt is not None and t1.long_term_debt is not None:
        lt_debt0, lt_debt1 = t0.long_term_debt, t1.long_term_debt
    elif t0.total_debt is not None and t1.total_debt is not None:
        lt_debt0, lt_debt1 = t0.total_debt, t1.total_debt
    else:
        lt_debt0 = lt_debt1 = None
    if lt_debt0 is not None and lt_debt1 is not None:
        if t0.total_assets and t0.total_assets > 0 and t1.total_assets and t1.total_assets > 0:
            lev0 = lt_debt0 / t0.total_assets
            lev1 = lt_debt1 / t1.total_assets
            delta_lev = lev0 <= lev1
        else:
            delta_lev = lt_debt0 <= lt_debt1

    delta_liq = None
    if (t0.current_assets is not None and t0.current_liabilities and t0.current_liabilities > 0 and
        t1.current_assets is not None and t1.current_liabilities and t1.current_liabilities > 0):
        cr0 = t0.current_assets / t0.current_liabilities
        cr1 = t1.current_assets / t1.current_liabilities
        delta_liq = cr0 > cr1

    no_dilution = None
    if t0.shares_outstanding is not None and t1.shares_outstanding is not None and t1.shares_outstanding > 0:
        no_dilution = t0.shares_outstanding <= (t1.shares_outstanding * 1.01)

    delta_gm = None
    if (t0.gross_profit is not None and t0.total_revenue and t0.total_revenue > 0 and
        t1.gross_profit is not None and t1.total_revenue and t1.total_revenue > 0):
        gm0 = t0.gross_profit / t0.total_revenue
        gm1 = t1.gross_profit / t1.total_revenue
        delta_gm = gm0 > gm1
    elif (t0.ebit is not None and t0.total_revenue and t0.total_revenue > 0 and
          t1.ebit is not None and t1.total_revenue and t1.total_revenue > 0):
        delta_gm = (t0.ebit / t0.total_revenue) > (t1.ebit / t1.total_revenue)

    delta_at = None
    if (t0.total_revenue is not None and t0.total_assets and t0.total_assets > 0 and
        t1.total_revenue is not None and t1.total_assets and t1.total_assets > 0):
        at0 = t0.total_revenue / t0.total_assets
        at1 = t1.total_revenue / t1.total_assets
        delta_at = at0 > at1
    elif t0.total_revenue is not None and t1.total_revenue is not None:
        delta_at = t0.total_revenue > t1.total_revenue

    criteria_list = [
        roa_pos, cfo_pos, delta_roa, accrual,
        delta_lev, delta_liq, no_dilution,
        delta_gm, delta_at
    ]

    valid_count = sum(1 for c in criteria_list if c is not None)
    if valid_count < 5:
        return PiotroskiFScoreBreakdown(
            roa_positive=roa_pos,
            cfo_positive=cfo_pos,
            delta_roa_positive=delta_roa,
            accrual_quality=accrual,
            delta_leverage_improved=delta_lev,
            delta_liquidity_improved=delta_liq,
            no_share_dilution=no_dilution,
            delta_gross_margin_improved=delta_gm,
            delta_asset_turnover_improved=delta_at,
            f_score=None,
            status="partial",
            is_eligible=True,
            exclusion_reason=f"Insufficient data to score F-Score (only {valid_count}/9 criteria available)",
        )

    score = sum(1 for c in criteria_list if c is True)
    return PiotroskiFScoreBreakdown(
        roa_positive=roa_pos,
        cfo_positive=cfo_pos,
        delta_roa_positive=delta_roa,
        accrual_quality=accrual,
        delta_leverage_improved=delta_lev,
        delta_liquidity_improved=delta_liq,
        no_share_dilution=no_dilution,
        delta_gross_margin_improved=delta_gm,
        delta_asset_turnover_improved=delta_at,
        f_score=score,
        status="available" if valid_count == 9 else "partial",
        is_eligible=True,
    )


@tool
def ingest_financial_autopsy(symbol: str, market: str = "US") -> str:
    """ดึงข้อมูล Financial Autopsy เชิงลึกของหุ้น (FCF, Debt, Payout Ratio ย้อนหลัง 3-5 ปี) พร้อมตรวจสอบสิทธิของสินทรัพย์

    Args:
        symbol (str): Ticker symbol เช่น 'NVDA', 'PTT'
        market (str): 'US' หรือ 'TH' (default: 'US')

    Returns:
        str: JSON string ของ FinancialAutopsyFetchResult หรือข้อความ Error. ตัวเลขงบใน periods/ttm_period อยู่ในสกุล
            statement_currency ส่วน market_cap อยู่ในสกุล currency ห้ามนำสองส่วนมาเทียบกันถ้าสกุลต่างกัน
    """
    try:
        mkt: Optional[Literal["TH", "US"]] = "TH" if market.upper() == "TH" else "US"
        asset = resolve_asset(symbol, market_hint=mkt)
        if not asset.eligible_for_financial_autopsy:
            res = FinancialAutopsyFetchResult(
                asset=asset,
                status="unavailable",
                error_code="INELIGIBLE_ASSET",
                error_message=f"Symbol {symbol} ({asset.asset_class}) is not eligible for financial autopsy",
            )
            return res.model_dump_json()

        result = get_financial_autopsy(asset)
        return result.model_dump_json()
    except Exception as exc:
        return f"Error: {exc}"
