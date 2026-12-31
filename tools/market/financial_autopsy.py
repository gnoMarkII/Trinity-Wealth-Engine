"""Typed Financial Autopsy สำหรับดึงและคำนวณข้อมูลการเงินย้อนหลัง 3-5 ปีจริง (FCF, Debt, Payout Ratio)"""
from typing import Optional, Literal, Dict, Tuple, List, Any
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
from pydantic import BaseModel, model_validator
from langchain_core.tools import tool
from core.logger import get_logger
from schemas.micro_quant_schemas import PiotroskiFScoreBreakdown, DataStatus
from tools.market.asset_resolver import ResolvedAsset, resolve_asset, AssetClass
from tools.market.company_data.accounts_tables import CASH_FLOW, INCOME, table_of
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_data.filed_quarters import filed_four_quarters, is_on, one_off_gain
from tools.market.company_data.sec_source import CURRENCY
from tools.market.company_data.tables import unpack
from tools.market.company_data.yahoo_source import QUARTERLY, TRAILING, YEARLY
from tools.market.company_facts_source import (
    FILED_OPERATING_INCOME,
    OPERATING_INCOME_BEFORE_SPECIAL,
    debt_with_leases,
    read_common_equity,
    read_company_facts,
    with_operating_income_as_filed,
    with_total_revenue,
    without_content_amortization,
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


class FinancialAutopsyPeriod(BaseModel):
    fiscal_period_end: str
    free_cash_flow: Optional[float] = None
    operating_cash_flow: Optional[float] = None
    capital_expenditure: Optional[float] = None
    depreciation: Optional[float] = None
    total_debt: Optional[float] = None
    total_debt_with_leases: Optional[float] = None  # newest year only: the table leaves leases out for some companies
    total_revenue: Optional[float] = None
    net_income: Optional[float] = None
    dividends_paid: Optional[float] = None
    payout_ratio_pct: Optional[float] = None
    ebit: Optional[float] = None
    operating_income: Optional[float] = None
    operating_income_is_filed: bool = False  # False: the company reports none, or the source does not say
    operating_income_before_special_items: Optional[float] = None  # without lawsuits, restructuring and the like
    interest_expense: Optional[float] = None
    tax_expense: Optional[float] = None
    income_before_tax: Optional[float] = None
    # Additive fields for Piotroski 9 Criteria & Quality of Earnings
    gross_profit: Optional[float] = None
    research_and_development: Optional[float] = None
    selling_general_admin: Optional[float] = None
    total_assets: Optional[float] = None
    current_assets: Optional[float] = None
    current_liabilities: Optional[float] = None
    long_term_debt: Optional[float] = None
    stockholders_equity: Optional[float] = None
    cash_and_equivalents: Optional[float] = None  # cash + short-term investments (Damodaran invested-capital convention)
    inventory: Optional[float] = None
    minority_interest: Optional[float] = None  # book value of non-controlling interests (claim on consolidated cash flow)
    goodwill: Optional[float] = None  # acquisition premium; excluded from capital that organic growth must earn on
    other_intangible_assets: Optional[float] = None  # acquired intangibles net of amortisation (balance sheet)
    stock_based_compensation: Optional[float] = None  # non-cash in OCF, so reported FCF is before this expense
    amortization_of_intangibles: Optional[float] = None  # acquired-intangible amortisation inside EBIT
    acquisitions: Optional[float] = None  # cash paid for businesses (positive number); not in capex
    shares_outstanding: Optional[float] = None
    source_tier: Optional[Literal["filing_authoritative", "primary_best_effort", "fallback", "unknown"]] = None
    period_type: Optional[Literal["annual", "quarterly", "ttm", "unknown"]] = None
    source: Literal["yahoo", "sec"] = "yahoo"


class OneOffGainItem(BaseModel):
    """A gain such as from the sale of a business, in the operating profit of the last four quarters."""

    reported: float
    taken_out: Optional[float] = None  # None: how much of it is in the operating profit cannot be told
    period_end: str
    filed_on: str
    report: str


class FinancialAutopsySnapshot(BaseModel):
    ticker: str
    provider_symbol: str
    market: Literal["TH", "US"]
    currency: str  # the share trades in this: market_cap only
    statement_currency: Optional[str] = None  # every figure of the periods; None when it could not be confirmed
    unit: str = "raw"
    source: str = "Yahoo Finance (yfinance)"
    source_tier: Optional[Literal["filing_authoritative", "primary_best_effort", "fallback", "unknown"]] = None
    retrieval_timestamp: str
    data_ids: Dict[str, str] = {}  # the kept answers that this was made from; those of the SEC say so
    filed_on: Optional[str] = None  # the day of the report, where the last four quarters are from the SEC
    one_off_gain: Optional[OneOffGainItem] = None  # in the currency of the accounts
    common_equity: Optional[float] = None  # by the newest balance sheet, without perpetual bonds that count as equity
    common_equity_day: Optional[str] = None
    common_return_pct: Optional[float] = None  # of the last four quarters on that equity
    common_return_average_pct: Optional[float] = None  # of the last three business years
    old_parts: Dict[str, str] = {}  # those of an earlier day, because nothing newer could be fetched, with that day
    may_judge_price: bool = True  # False when they are too old to say whether the stock is cheap
    periods: List[FinancialAutopsyPeriod]
    ttm_period: Optional[FinancialAutopsyPeriod] = None
    current_pe: Optional[float] = None
    forward_pe: Optional[float] = None
    market_cap: Optional[float] = None
    health_summary: Optional[str] = None
    # Latest k quarters vs the same k quarters a year earlier (k = 2-4): fresher than annual YoY.
    trailing_quarters_growth: Optional[Dict[str, Any]] = None

    def _statement_amount(self, value: Optional[float]) -> str:
        return "N/A" if value is None else f"{value:,.2f} {self.statement_currency or 'reported currency'}"

    @property
    def market_cap_formatted(self) -> str:
        if self.market_cap is None:
            return "N/A"
        return f"{self.market_cap:,.2f} {self.currency}"

    @property
    def fcf_formatted(self) -> str:
        return self._statement_amount(self.periods[0].free_cash_flow if self.periods else None)

    @property
    def total_debt_formatted(self) -> str:
        return self._statement_amount(self.periods[0].total_debt if self.periods else None)

    @property
    def revenue_formatted(self) -> str:
        return self._statement_amount(self.periods[0].total_revenue if self.periods else None)

    @property
    def net_income_formatted(self) -> str:
        return self._statement_amount(self.periods[0].net_income if self.periods else None)


class FinancialAutopsyFetchResult(BaseModel):
    asset: ResolvedAsset
    status: Literal["success", "unavailable", "error"]
    snapshot: Optional[FinancialAutopsySnapshot] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    @property
    def availability_block(self) -> bool:
        return self.status != "success"

    @model_validator(mode="after")
    def validate_state(self):
        if self.status == "success" and self.snapshot is None:
            raise ValueError("Successful result requires snapshot")
        if self.status != "success" and self.snapshot is not None:
            raise ValueError("Failed result must not contain snapshot")
        if self.status == "error" and not self.error_message:
            raise ValueError("Error result requires error_message")
        return self


# --- Caches ---
_AUTOPSY_ERROR_CACHE: Dict[str, Tuple[FinancialAutopsyFetchResult, float]] = {}
_ERROR_TTL_SECONDS = 60.0


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _extract_df_val(df: Any, col: Any, candidate_rows: List[str]) -> Optional[float]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or col not in df.columns:
        return None
    for row_name in candidate_rows:
        if row_name in df.index:
            v = _to_float(df.loc[row_name, col])
            if v is not None:
                return v
    return None


def _extract_df_val_aligned(df: Any, target_dt: Any, candidate_rows: List[str], tolerance_days: int = 45) -> Optional[float]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    best_col = None
    min_diff = tolerance_days + 1
    try:
        if hasattr(pd, "to_datetime"):
            t_dt = pd.to_datetime(target_dt)
            for col in df.columns:
                try:
                    c_dt = pd.to_datetime(col)
                    diff = abs((c_dt - t_dt).days)
                    if diff <= tolerance_days and diff < min_diff:
                        min_diff = diff
                        best_col = col
                except Exception:
                    continue
    except Exception:
        pass

    if best_col is None and target_dt in df.columns:
        best_col = target_dt

    if best_col is not None and best_col in df.columns:
        return _extract_df_val(df, best_col, candidate_rows)
    return None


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


def get_financial_autopsy(resolved_asset: ResolvedAsset) -> FinancialAutopsyFetchResult:
    """ดึงข้อมูล Snapshot การเงินเชิงลึกย้อนหลัง 3-5 ปีจริง โดย Align วันที่งบให้ตรงกัน และจัดการ timeout 10s พร้อม cache"""
    prov_sym = resolved_asset.provider_symbol or resolved_asset.raw_symbol
    now = time.time()

    # Check eligibility
    if not resolved_asset.eligible_for_financial_autopsy:
        return FinancialAutopsyFetchResult(
            asset=resolved_asset,
            status="unavailable",
            error_code="INELIGIBLE_ASSET",
            error_message=f"Symbol {resolved_asset.raw_symbol} ({resolved_asset.asset_class}) is not eligible for financial autopsy",
        )

    # Check error cache
    if prov_sym in _AUTOPSY_ERROR_CACHE:
        res, ts = _AUTOPSY_ERROR_CACHE[prov_sym]
        if now - ts < _ERROR_TTL_SECONDS:
            return res
        else:
            del _AUTOPSY_ERROR_CACHE[prov_sym]

    try:
        raw_res = _run_with_deadline(_fetch_autopsy_raw, (prov_sym,), timeout_sec=10.0, admission_timeout=10.0)
        if isinstance(raw_res, (tuple, list)):
            info = raw_res[0] if len(raw_res) > 0 else {}
            financials = raw_res[1] if len(raw_res) > 1 else None
            cashflow = raw_res[2] if len(raw_res) > 2 else None
            balance_sheet = raw_res[3] if len(raw_res) > 3 else None
            q_financials = raw_res[4] if len(raw_res) > 4 else None
            q_cashflow = raw_res[5] if len(raw_res) > 5 else None
            currencies = raw_res[6] if len(raw_res) > 6 else None
            q_balance_sheet = raw_res[7] if len(raw_res) > 7 else None
            trailing_income, trailing_cashflow = (raw_res[8] if len(raw_res) > 8 else None) or (None, None)
            answers = raw_res[9] if len(raw_res) > 9 else []
        else:
            info, financials, cashflow, balance_sheet, q_financials, q_cashflow, currencies, q_balance_sheet = {}, *[None] * 7
            trailing_income = trailing_cashflow = None
            answers = []
    except ProviderBusyError as e:
        log.warning("get_financial_autopsy busy for %s: %s", prov_sym, e)
        err_res = FinancialAutopsyFetchResult(
            asset=resolved_asset,
            status="error",
            error_code="PROVIDER_BUSY",
            error_message="Autopsy thread pool saturated (max_workers=4)",
        )
        return err_res  # not remembered: the source was not asked
    except (FuturesTimeoutError, TimeoutError):
        log.warning("get_financial_autopsy timed out after 10s for %s", prov_sym)
        err_res = FinancialAutopsyFetchResult(
            asset=resolved_asset,
            status="error",
            error_code="PROVIDER_TIMEOUT",
            error_message="Yahoo Finance request timed out after 10s",
        )
        _AUTOPSY_ERROR_CACHE[prov_sym] = (err_res, now)
        return err_res
    except Exception as e:
        log.warning("get_financial_autopsy failed for %s: %s", prov_sym, e)
        err_res = FinancialAutopsyFetchResult(
            asset=resolved_asset,
            status="error",
            error_code="PROVIDER_ERROR",
            error_message=str(e) or type(e).__name__,
        )
        _AUTOPSY_ERROR_CACHE[prov_sym] = (err_res, now)
        return err_res

    market: Literal["TH", "US"] = resolve_market(prov_sym, resolved_asset.market) or "US"
    currency = info.get("currency") or market_currency(market)
    statement_currency, currency_notes = _resolve_statement_currency(info, str(currency), currencies)
    facts = read_company_facts(info, str(currency))
    current_pe = float(facts.trailing_pe) if facts.trailing_pe is not None else None
    forward_pe = float(facts.forward_pe) if facts.forward_pe is not None else None
    market_value = facts.market_value
    market_cap = float(market_value.amount) if market_value is not None else None

    financials, q_financials = with_total_revenue(financials), with_total_revenue(q_financials)
    trailing_income = with_total_revenue(trailing_income)
    cashflow = without_content_amortization(cashflow, financials, balance_sheet)
    q_cashflow = without_content_amortization(q_cashflow, q_financials, balance_sheet)
    trailing_cashflow = without_content_amortization(trailing_cashflow, trailing_income, balance_sheet)
    if market == "US":
        trailing_income = with_operating_income_as_filed(trailing_income)
        # Thai companies count other income and currency gains in theirs
        financials, q_financials = with_operating_income_as_filed(financials), with_operating_income_as_filed(q_financials)

    # Gather all available date columns across statements
    all_cols = set()
    for df in (financials, cashflow, balance_sheet):
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            all_cols.update(df.columns)

    if not all_cols:
        unavail_res = FinancialAutopsyFetchResult(
            asset=resolved_asset,
            status="unavailable",
            error_code="NO_FINANCIAL_DATA",
            error_message=f"No statement data available for {prov_sym}",
        )
        _AUTOPSY_ERROR_CACHE[prov_sym] = (unavail_res, now)
        return unavail_res

    # Sort dates descending (most recent first) and cluster within 45 days for canonical fiscal periods
    sorted_raw = sorted(list(all_cols), key=lambda c: pd.to_datetime(c) if hasattr(pd, "to_datetime") else str(c), reverse=True)
    canonical_cols = []
    for col in sorted_raw:
        try:
            if hasattr(pd, "to_datetime"):
                col_dt = pd.to_datetime(col)
                if not any(abs((pd.to_datetime(c) - col_dt).days) <= 45 for c in canonical_cols):
                    canonical_cols.append(col)
            else:
                if col not in canonical_cols:
                    canonical_cols.append(col)
        except Exception:
            if col not in canonical_cols:
                canonical_cols.append(col)
    sorted_cols = canonical_cols[:5]

    periods: List[FinancialAutopsyPeriod] = []
    for col in sorted_cols:
        if hasattr(col, "strftime"):
            dt_str = col.strftime("%Y-%m-%d")
        else:
            try:
                dt_str = pd.to_datetime(col).strftime("%Y-%m-%d")
            except Exception:
                dt_str = str(col)[:10]

        # Cashflow items
        fcf = _extract_df_val_aligned(cashflow, col, ["Free Cash Flow"])
        ocf = _extract_df_val_aligned(cashflow, col, ["Operating Cash Flow", "Total Cash From Operating Activities"])
        capex = _extract_df_val_aligned(cashflow, col, ["Capital Expenditure", "Capital Expenditures"])
        deprec_val = _extract_df_val_aligned(cashflow, col, ["Depreciation And Amortization", "Depreciation & Amortization", "Depreciation Amortization Depletion", "Depreciation"])
        if deprec_val is None:
            deprec_val = _extract_df_val_aligned(financials, col, ["Depreciation And Amortization", "Depreciation & Amortization", "Depreciation Amortization Depletion", "Depreciation"])
        div_paid = _extract_df_val_aligned(cashflow, col, ["Common Stock Dividend Paid", "Cash Dividends Paid", "Dividends Paid"])

        if fcf is None and ocf is not None and capex is not None:
            fcf = ocf - abs(capex)

        # Balance sheet items
        total_debt = _extract_df_val_aligned(
            balance_sheet, col,
            ["Total Debt", "Total Debt And Capital Lease Obligation"]
        )
        if total_debt is None:
            lt_debt = _extract_df_val_aligned(balance_sheet, col, ["Long Term Debt And Capital Lease Obligation", "Long Term Debt", "Long Term Debt Noncurrent"])
            st_debt = _extract_df_val_aligned(balance_sheet, col, ["Short Term Debt And Capital Lease Obligation", "Short Term Debt", "Current Debt", "Short Term Borrowings"])
            if lt_debt is not None or st_debt is not None:
                total_debt = (lt_debt or 0.0) + (st_debt or 0.0)

        # Expanded Balance Sheet Items for Piotroski F-Score
        tot_assets = _extract_df_val_aligned(balance_sheet, col, ["Total Assets", "Assets"])
        curr_assets = _extract_df_val_aligned(balance_sheet, col, ["Current Assets", "Total Current Assets", "Assets Current"])
        curr_liab = _extract_df_val_aligned(balance_sheet, col, ["Current Liabilities", "Total Current Liabilities", "Liabilities Current"])
        lt_debt_val = _extract_df_val_aligned(balance_sheet, col, ["Long Term Debt And Capital Lease Obligation", "Long Term Debt", "Long Term Debt Noncurrent"])
        stock_equity = _extract_df_val_aligned(balance_sheet, col, ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])
        cash_eq = _extract_df_val_aligned(balance_sheet, col, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
        minority = _extract_df_val_aligned(balance_sheet, col, ["Minority Interest"])
        goodwill_val = _extract_df_val_aligned(balance_sheet, col, ["Goodwill"])
        intangibles_val = _extract_df_val_aligned(balance_sheet, col, ["Other Intangible Assets"])
        sbc_val = _extract_df_val_aligned(cashflow, col, ["Stock Based Compensation"])
        amort_val = _extract_df_val_aligned(cashflow, col, ["Amortization Of Intangibles", "Amortization Cash Flow"])
        acq_val = _extract_df_val_aligned(cashflow, col, ["Purchase Of Business", "Net Business Purchase And Sale"])
        inventory_val = _extract_df_val_aligned(balance_sheet, col, ["Inventory"])
        # "Common Stock" is the par-value dollar line, not a share count.
        shares_out = _extract_df_val_aligned(balance_sheet, col, ["Ordinary Shares Number", "Share Issued"])

        # Financials / Income statement items
        rev = _extract_df_val_aligned(financials, col, ["Total Revenue"])
        gross_prof = _extract_df_val_aligned(financials, col, ["Gross Profit"])
        rd_exp = _extract_df_val_aligned(financials, col, ["Research And Development", "Research & Development", "ResearchAndDevelopmentExpense"])
        sga_exp = _extract_df_val_aligned(financials, col, ["Selling General And Administration", "SG&A", "SellingGeneralAndAdministrativeExpense", "Selling General and Administrative"])
        net_inc = _extract_df_val_aligned(financials, col, ["Net Income", "Net Income Common Stockholders", "Net Income Loss"])
        ebit_val = _extract_df_val_aligned(financials, col, ["EBIT", "Total Operating Income As Reported", "Operating Income"])
        op_income_val = _extract_df_val_aligned(financials, col, ["Operating Income", FILED_OPERATING_INCOME, "EBIT"])
        op_before_special = _extract_df_val_aligned(financials, col, [OPERATING_INCOME_BEFORE_SPECIAL])
        interest_exp = _extract_df_val_aligned(financials, col, ["Interest Expense", "Interest Expense Non Operating"])
        # No substitutes: "Tax Effect Of Unusual Items" is not the provision and continuing-ops net
        # income is after tax; a missing pair falls back to the statutory rate downstream instead.
        tax_exp = _extract_df_val_aligned(financials, col, ["Tax Provision", "Income Tax Expense"])
        pretax_inc = _extract_df_val_aligned(financials, col, ["Pretax Income", "Income Before Tax"])

        # Payout ratio
        payout_pct = None
        if div_paid is not None and net_inc is not None and net_inc > 0:
            payout_pct = round((abs(div_paid) / net_inc) * 100.0, 2)

        # Only add period if at least one quantitative metric exists
        if any(v is not None for v in (fcf, ocf, capex, total_debt, rev, net_inc, div_paid, ebit_val, op_income_val, tot_assets)):
            periods.append(
                FinancialAutopsyPeriod(
                    fiscal_period_end=dt_str,
                    free_cash_flow=fcf,
                    operating_cash_flow=ocf,
                    capital_expenditure=abs(capex) if capex is not None else None,
                    depreciation=abs(deprec_val) if deprec_val is not None else None,
                    total_debt=total_debt,
                    total_revenue=rev,
                    net_income=net_inc,
                    dividends_paid=div_paid,
                    payout_ratio_pct=payout_pct,
                    ebit=ebit_val,
                    operating_income=op_income_val,
                    operating_income_is_filed=(
                        op_income_val is not None and financials is not None and OPERATING_INCOME_BEFORE_SPECIAL in financials.index
                    ),
                    operating_income_before_special_items=op_before_special,
                    interest_expense=interest_exp,
                    tax_expense=tax_exp,
                    income_before_tax=pretax_inc,
                    gross_profit=gross_prof,
                    research_and_development=rd_exp,
                    selling_general_admin=sga_exp,
                    total_assets=tot_assets,
                    current_assets=curr_assets,
                    current_liabilities=curr_liab,
                    long_term_debt=lt_debt_val,
                    stockholders_equity=stock_equity,
                    cash_and_equivalents=cash_eq,
                    minority_interest=minority,
                    goodwill=goodwill_val,
                    other_intangible_assets=intangibles_val,
                    stock_based_compensation=abs(sbc_val) if sbc_val is not None else None,
                    amortization_of_intangibles=abs(amort_val) if amort_val is not None else None,
                    acquisitions=max(0.0, -acq_val) if acq_val is not None else None,
                    inventory=inventory_val,
                    shares_outstanding=shares_out,
                    source_tier="primary_best_effort",
                    period_type="annual",
                )
            )

    if not periods:
        unavail_res = FinancialAutopsyFetchResult(
            asset=resolved_asset,
            status="unavailable",
            error_code="NO_FINANCIAL_DATA",
            error_message=f"No periods could be extracted for {prov_sym}",
        )
        _AUTOPSY_ERROR_CACHE[prov_sym] = (unavail_res, now)
        return unavail_res

    health_notes = []
    latest = periods[0] if periods else None
    if latest is not None and statement_currency is not None and facts.quoted_accounts_currency == statement_currency:
        latest.total_debt_with_leases = debt_with_leases(latest.total_debt, facts, q_balance_sheet)
    if latest and latest.free_cash_flow is not None and latest.total_debt is not None:
        if latest.total_debt > 0:
            ratio = latest.free_cash_flow / latest.total_debt
            if ratio < 0:
                health_notes.append("Negative FCF relative to Debt")
            elif ratio < 0.1:
                health_notes.append("Low FCF/Debt coverage (<10%)")
            else:
                health_notes.append(f"FCF/Debt: {ratio:.2f}x")
        elif latest.free_cash_flow > 0:
            health_notes.append("Positive FCF with zero reported debt")
    if current_pe is not None:
        health_notes.append(f"PE: {current_pe:.1f}")
    if forward_pe is not None:
        health_notes.append(f"Fwd PE: {forward_pe:.1f}")
    health_notes.extend(currency_notes)
    health_summary = "; ".join(health_notes) if health_notes else "Basic financial statements verified"
    income, total_income = table_of(q_financials, INCOME), table_of(trailing_income, INCOME)
    total = total_of_the_source(
        total_income, table_of(trailing_cashflow, CASH_FLOW),
        not_before=max(income, default=None) or pd.to_datetime(sorted_cols[0]).date(),
    )
    quarters = _build_rolling_ttm_period(q_financials, q_cashflow)
    four_quarters = better_of(quarters, total)
    used_income = trailing_income if four_quarters is total else q_financials
    is_filed = used_income is not None and OPERATING_INCOME_BEFORE_SPECIAL in used_income.index
    gain = None
    if is_on() and market == "US" and statement_currency == CURRENCY and four_quarters and not four_quarters.lacks_a_quarter:
        found = _filed_four_quarters(prov_sym, four_quarters, periods[0], facts.latest_quarter)
        if found is not None:
            (four_quarters, answer), is_filed = found, True
            answers = [*answers, answer]
        gain = _one_off_gain(prov_sym, four_quarters)
        if gain is not None and all(a.part is not Part.FILED for a in answers):
            answers = [*answers, gain[1]]

    common = read_common_equity(q_balance_sheet, balance_sheet, financials, currencies, statement_currency, four_quarters)
    snapshot = FinancialAutopsySnapshot(
        ticker=resolved_asset.raw_symbol,
        provider_symbol=prov_sym,
        market=market,
        currency=str(currency),
        statement_currency=statement_currency,
        unit="raw",
        source="Yahoo Finance (yfinance)",
        source_tier="primary_best_effort",
        retrieval_timestamp=min((a.fetched_at.astimezone() for a in answers), default=datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
        data_ids={a.part.value: f"{a.source}:{a.id}" if a.part is Part.FILED else a.id for a in answers},
        filed_on=four_quarters.filed_on if isinstance(four_quarters, FiledPeriod) else None,
        one_off_gain=_as_item(gain[0]) if gain is not None else None,
        common_equity=float(common.amount) if common.amount is not None else None,
        common_equity_day=common.day.isoformat() if common.day else None,
        common_return_pct=float(common.return_pct) if common.return_pct is not None else None,
        common_return_average_pct=float(common.average_return_pct) if common.average_return_pct is not None else None,
        old_parts={answer.part.value: answer.day for answer in answers if answer.is_old},
        may_judge_price=all(answer.may_judge_price(datetime.now(timezone.utc)) for answer in answers),
        periods=periods,
        ttm_period=_as_period(four_quarters, is_filed),
        trailing_quarters_growth=growth_of_the_newest(income),
        current_pe=current_pe,
        forward_pe=forward_pe,
        market_cap=market_cap,
        health_summary=health_summary,
    )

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
