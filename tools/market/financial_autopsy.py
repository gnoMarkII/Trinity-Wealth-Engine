"""Typed Financial Autopsy สำหรับดึงและคำนวณข้อมูลการเงินย้อนหลัง 3-5 ปีจริง (FCF, Debt, Payout Ratio)"""
from typing import Optional, Literal, Dict, Tuple, List, Any
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import time
import requests
from core.data_health import check
from core.equity_analytics.sector_policy import is_balance_sheet_business
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, model_validator
from langchain_core.tools import tool
from core.logger import get_logger
from schemas.micro_quant_schemas import PiotroskiFScoreBreakdown, DataStatus
from tools.market.asset_resolver import ResolvedAsset, resolve_asset, AssetClass
from tools.market.yahoo_session import read_info
from tools.market.company_facts_source import (
    FILED_OPERATING_INCOME,
    OPERATING_INCOME_BEFORE_SPECIAL,
    debt_with_leases,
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


_run_with_hard_timeout = _run_with_deadline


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
_AUTOPSY_SUCCESS_CACHE: Dict[str, Tuple[FinancialAutopsyFetchResult, float]] = {}
_AUTOPSY_ERROR_CACHE: Dict[str, Tuple[FinancialAutopsyFetchResult, float]] = {}
_SUCCESS_TTL_SECONDS = 12 * 3600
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


def _trailing_quarters_yoy(q_financials: Any) -> Optional[Dict[str, Any]]:
    """Revenue / net income growth of the latest k quarters vs the same k quarters a year earlier.

    k = min(4, quarters with revenue - 4), k >= 1 (callers decide whether one quarter is enough;
    Yahoo usually leaves older quarters blank, so k is often 1). Each quarter
    must have its year-ago partner 350-380 days earlier, so gaps in the series cannot misalign it.
    """
    if q_financials is None or not isinstance(q_financials, pd.DataFrame) or q_financials.empty:
        return None
    dated = []
    if "Total Revenue" not in q_financials.index:
        return None
    for column in q_financials.columns:
        ts = pd.to_datetime(column, errors="coerce")
        if not pd.isna(ts) and pd.notna(q_financials.loc["Total Revenue", column]):
            dated.append((ts.normalize(), column))
    dated.sort(key=lambda item: item[0], reverse=True)
    k = min(4, len(dated) - 4)
    if k < 1:
        return None
    for i in range(k):
        gap = (dated[i][0] - dated[i + 4][0]).days
        if not (350 <= gap <= 380):
            return None

    def _growth(labels: List[str]) -> Optional[float]:
        recent, prior = [], []
        for i in range(k):
            recent.append(_extract_df_val_aligned(q_financials, dated[i][1], labels))
            prior.append(_extract_df_val_aligned(q_financials, dated[i + 4][1], labels))
        if any(v is None for v in recent + prior):
            return None
        base = sum(prior)
        if base <= 0:
            return None
        return round((sum(recent) - base) / base * 100, 2)

    rev = _growth(["Total Revenue"])
    ni = _growth(["Net Income", "Net Income Common Stockholders"])
    if rev is None:
        return None
    return {
        "revenue_growth_yoy_pct": rev,
        "net_income_growth_yoy_pct": ni,
        "quarters": k,
        "period_end": dated[0][0].strftime("%Y-%m-%d"),
    }


def _build_rolling_ttm_period(
    q_financials: Any,
    q_cashflow: Any,
    balance_sheet: Any = None,
) -> Optional[FinancialAutopsyPeriod]:
    """Build a rolling four-quarter period from distinct, one-to-one source periods."""
    if q_financials is None and q_cashflow is None:
        return None

    def _columns_by_date(frame: Any) -> Dict[Any, Any]:
        if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
            return {}
        by_date: Dict[Any, Any] = {}
        for column in frame.columns:
            try:
                normalized = pd.to_datetime(column, errors="coerce")
                if pd.isna(normalized):
                    continue
                key = normalized.normalize()
            except Exception:
                continue
            by_date.setdefault(key, column)
        return by_date

    fin_by_date = _columns_by_date(q_financials)
    cf_by_date = _columns_by_date(q_cashflow)
    if not fin_by_date and not cf_by_date:
        return None

    # Pair nearest source dates once each so a reporting-date drift cannot create
    # a duplicate fiscal period or match one cash-flow column to multiple quarters.
    candidate_pairs = []
    for fin_date in fin_by_date:
        for cf_date in cf_by_date:
            diff_days = abs((fin_date - cf_date).days)
            if diff_days <= 45:
                candidate_pairs.append((diff_days, fin_date, cf_date))
    candidate_pairs.sort(key=lambda item: (item[0], -item[1].value, -item[2].value))

    used_fin = set()
    used_cf = set()
    periods = []
    for _diff, fin_date, cf_date in candidate_pairs:
        if fin_date in used_fin or cf_date in used_cf:
            continue
        used_fin.add(fin_date)
        used_cf.add(cf_date)
        periods.append({"date": fin_date, "fin_col": fin_by_date[fin_date], "cf_col": cf_by_date[cf_date]})
    for fin_date, fin_col in fin_by_date.items():
        if fin_date not in used_fin:
            periods.append({"date": fin_date, "fin_col": fin_col, "cf_col": None})
    for cf_date, cf_col in cf_by_date.items():
        if cf_date not in used_cf:
            periods.append({"date": cf_date, "fin_col": None, "cf_col": cf_col})

    periods.sort(key=lambda period: period["date"], reverse=True)
    periods = periods[:4]
    if len(periods) < 4:
        return None

    # The source provides fiscal period end dates but not quarter labels. Allow
    # off-calendar and 52/53-week reporting cadences while rejecting a missing
    # quarter: four consecutive quarter ends span about nine months and have
    # three gaps near one quarter. This is separate from the 45-day statement
    # date-alignment tolerance used above to pair income and cash-flow columns.
    quarter_gaps = [
        (periods[index]["date"] - periods[index + 1]["date"]).days
        for index in range(3)
    ]
    four_quarter_span = (periods[0]["date"] - periods[3]["date"]).days
    if (
        any(gap < 70 or gap > 110 for gap in quarter_gaps)
        or four_quarter_span < 250
        or four_quarter_span > 330
    ):
        return None
    return _sum_periods(periods, q_financials, q_cashflow)


def _newest_column(frame: Any) -> Any:
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    dated = [(day, column) for column in frame.columns if not pd.isna(day := pd.to_datetime(column, errors="coerce"))]
    return max(dated, key=lambda item: item[0])[1] if dated else None


def _lacks_a_quarter(period: Optional[FinancialAutopsyPeriod]) -> bool:
    return period is None or period.net_income is None or period.operating_cash_flow is None


def _quarters_lag(info: dict, q_financials: Any) -> bool:
    """Whether the company has filed, or may have filed, a quarter that the table of quarters does not have yet."""
    newest, filed = _newest_column(q_financials), read_company_facts(info).latest_quarter
    return newest is not None and (filed is None or (filed - pd.to_datetime(newest).date()).days > 10)


def _is_newer_and_as_complete(total: FinancialAutopsyPeriod, quarters: FinancialAutopsyPeriod) -> bool:
    ends = [pd.to_datetime(period.fiscal_period_end[:10]) for period in (total, quarters)]
    return (ends[0] - ends[1]).days > 10 and all(
        getattr(total, name) is not None or getattr(quarters, name) is None
        for name in ("total_revenue", "operating_income", "net_income", "operating_cash_flow", "capital_expenditure", "depreciation")
    )


def _trailing_period(income: Any, cashflow: Any, not_before: Any) -> Optional[FinancialAutopsyPeriod]:
    """The last four quarters as the source adds them up itself. It has them even where it lacks one of the quarters
    (AMZN, second quarter of 2026) or does not have the newest one yet (NVDA, October 2026)."""
    income_col, cashflow_col = _newest_column(income), _newest_column(cashflow)
    if income_col is None or cashflow_col is None:
        return None
    end = pd.to_datetime(income_col).normalize()
    if abs((end - pd.to_datetime(cashflow_col).normalize()).days) > 10:
        return None
    if not_before is not None and (pd.to_datetime(not_before).normalize() - end).days > 10:
        return None  # older than the statements it would stand for
    return _sum_periods([{"date": end, "fin_col": income_col, "cf_col": cashflow_col}], income, cashflow)


def _sum_periods(periods: List[Dict[str, Any]], q_financials: Any, q_cashflow: Any) -> FinancialAutopsyPeriod:
    """Four quarters, or the one column that holds all four."""
    needed = len(periods)
    ttm_rev = Decimal("0")
    revenue_quarters = 0
    ttm_gp = Decimal("0")
    gross_profit_quarters = 0
    ttm_op_inc = 0.0
    ttm_ebit = 0.0
    ttm_net_inc = 0.0
    ttm_ocf = 0.0
    ttm_capex = 0.0
    ttm_fcf = 0.0
    ttm_deprec = 0.0
    ttm_div = 0.0
    n_div = 0
    ttm_sbc = 0.0
    n_sbc = 0
    ttm_amort = 0.0
    n_amort = 0
    ttm_acq = 0.0
    n_acq = 0

    n_op_inc = 0
    before_special: List[Optional[float]] = []
    n_ebit = 0
    n_net_inc = 0
    n_ocf = 0
    n_capex = 0
    n_fcf = 0
    n_deprec = 0

    for period in periods:
        fin_col = period["fin_col"]
        cf_col = period["cf_col"]
        rev = _extract_df_val(q_financials, fin_col, ["Total Revenue"]) if fin_col is not None else None
        if rev is not None:
            try:
                rev_decimal = Decimal(str(rev))
                if rev_decimal.is_finite():
                    ttm_rev += rev_decimal
                    revenue_quarters += 1
            except (InvalidOperation, ValueError):
                pass

        gp = _extract_df_val(q_financials, fin_col, ["Gross Profit"]) if fin_col is not None else None
        if gp is not None:
            try:
                gp_decimal = Decimal(str(gp))
                if gp_decimal.is_finite():
                    ttm_gp += gp_decimal
                    gross_profit_quarters += 1
            except (InvalidOperation, ValueError):
                pass

        op_inc = _extract_df_val(q_financials, fin_col, ["Operating Income", "Total Operating Income As Reported"]) if fin_col is not None else None
        if op_inc is not None:
            ttm_op_inc += op_inc
            n_op_inc += 1

        before_special.append(_extract_df_val(q_financials, fin_col, [OPERATING_INCOME_BEFORE_SPECIAL]) if fin_col is not None else None)

        ebit = _extract_df_val(q_financials, fin_col, ["EBIT", "Operating Income", "Total Operating Income As Reported"]) if fin_col is not None else None
        if ebit is not None:
            ttm_ebit += ebit
            n_ebit += 1

        net_inc = _extract_df_val(q_financials, fin_col, ["Net Income", "Net Income Common Stockholders", "Net Income Loss"]) if fin_col is not None else None
        if net_inc is not None:
            ttm_net_inc += net_inc
            n_net_inc += 1

        ocf = _extract_df_val(q_cashflow, cf_col, ["Operating Cash Flow", "Total Cash From Operating Activities", "Cash Flow From Continuing Operating Activities"]) if cf_col is not None else None
        capex = _extract_df_val(q_cashflow, cf_col, ["Capital Expenditure", "Capital Expenditures"]) if cf_col is not None else None
        fcf = _extract_df_val(q_cashflow, cf_col, ["Free Cash Flow"]) if cf_col is not None else None

        if ocf is not None:
            ttm_ocf += ocf
            n_ocf += 1
        if capex is not None:
            ttm_capex += abs(capex)
            n_capex += 1
        deprec = _extract_df_val(q_cashflow, cf_col, ["Depreciation And Amortization", "Depreciation & Amortization", "Depreciation Amortization Depletion", "Depreciation"]) if cf_col is not None else None
        if deprec is None and fin_col is not None:
            deprec = _extract_df_val(q_financials, fin_col, ["Depreciation And Amortization", "Depreciation & Amortization", "Depreciation Amortization Depletion", "Depreciation"])
        if deprec is not None:
            ttm_deprec += abs(deprec)
            n_deprec += 1
        sbc = _extract_df_val(q_cashflow, cf_col, ["Stock Based Compensation"]) if cf_col is not None else None
        if sbc is not None:
            ttm_sbc += abs(sbc)
            n_sbc += 1
        amort = _extract_df_val(q_cashflow, cf_col, ["Amortization Of Intangibles", "Amortization Cash Flow"]) if cf_col is not None else None
        if amort is not None:
            ttm_amort += abs(amort)
            n_amort += 1
        acq = _extract_df_val(q_cashflow, cf_col, ["Purchase Of Business", "Net Business Purchase And Sale"]) if cf_col is not None else None
        if acq is not None:
            ttm_acq += max(0.0, -acq)
            n_acq += 1
        div = _extract_df_val(q_cashflow, cf_col, ["Common Stock Dividend Paid", "Cash Dividends Paid", "Dividends Paid"]) if cf_col is not None else None
        if div is not None:
            ttm_div += abs(div)
            n_div += 1
        if fcf is not None:
            ttm_fcf += fcf
            n_fcf += 1
        elif ocf is not None and capex is not None:
            ttm_fcf += (ocf - abs(capex))
            n_fcf += 1

    # A TTM figure is the sum of exactly four quarters; three quarters understate it by ~25 %.
    has_rev = revenue_quarters == needed
    has_gp = gross_profit_quarters == needed
    has_op_inc, has_ebit, has_net_inc = n_op_inc == needed, n_ebit == needed, n_net_inc == needed
    has_ocf, has_capex, has_fcf, has_deprec = n_ocf == needed, n_capex == needed, n_fcf == needed, n_deprec == needed
    ttm_payout = (
        round(ttm_div / ttm_net_inc * 100.0, 2)
        if (n_div == needed and has_net_inc and ttm_net_inc > 0)
        else None
    )
    latest_q = periods[0]["date"]
    dt_str = latest_q.strftime("%Y-%m-%d")

    return FinancialAutopsyPeriod(
        fiscal_period_end=f"{dt_str} (TTM)",
        free_cash_flow=round(ttm_fcf, 2) if has_fcf else None,
        operating_cash_flow=round(ttm_ocf, 2) if has_ocf else None,
        capital_expenditure=round(ttm_capex, 2) if has_capex else None,
        depreciation=round(ttm_deprec, 2) if has_deprec else None,
        total_revenue=float(ttm_rev.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) if has_rev else None,
        gross_profit=float(ttm_gp.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) if has_gp else None,
        operating_income=round(ttm_op_inc, 2) if has_op_inc else None,
        operating_income_is_filed=has_op_inc and OPERATING_INCOME_BEFORE_SPECIAL in q_financials.index,
        operating_income_before_special_items=(
            round(sum(before_special), 2) if len(before_special) == needed and None not in before_special else None
        ),
        ebit=round(ttm_ebit, 2) if has_ebit else None,
        net_income=round(ttm_net_inc, 2) if has_net_inc else None,
        dividends_paid=-round(ttm_div, 2) if n_div == needed else None,
        payout_ratio_pct=ttm_payout,
        # A line absent in every quarter means the company does not report it (0 downstream);
        # a line present in only some quarters cannot form a TTM figure.
        stock_based_compensation=round(ttm_sbc, 2) if n_sbc == needed else None,
        amortization_of_intangibles=round(ttm_amort, 2) if n_amort == needed else (0.0 if n_amort == 0 else None),
        acquisitions=round(ttm_acq, 2) if n_acq == needed else (0.0 if n_acq == 0 else None),
        source_tier="filing_authoritative",
        period_type="ttm",
    )

def _fetch_autopsy_raw(provider_symbol: str, timeout: float = 10.0) -> Tuple[dict, Any, Any, Any, Any, Any, Any, Any, Any]:
    from tools.market.financials.adapters.yahoo_currency_source import fetch_currencies

    session = None
    try:
        from curl_cffi import requests as c_requests
        # impersonate="chrome" จำเป็น — Session เปล่าไม่มี browser TLS fingerprint ทำให้ Yahoo
        # ตรวจจับเป็น bot และคืน YFRateLimitError ทันทีตั้งแต่ request แรก (ไม่เกี่ยวกับจำนวนครั้งที่ยิงจริง)
        session = c_requests.Session(timeout=timeout, impersonate="chrome")
    except Exception:
        pass
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            if session is not None:
                tk = yf.Ticker(provider_symbol, session=session)
            else:
                tk = yf.Ticker(provider_symbol)
            info = read_info(provider_symbol, session)
            with check("equity.accounts_yahoo", provider_symbol) as answer:
                financials = tk.financials
                cashflow = tk.cashflow
                balance_sheet = tk.balance_sheet
                answer.got((financials, cashflow, balance_sheet))
            q_financials = getattr(tk, "quarterly_financials", None)
            q_cashflow = getattr(tk, "quarterly_cashflow", None)
            q_balance_sheet = getattr(tk, "quarterly_balance_sheet", None)
            trailing = None
            if _quarters_lag(info, q_financials) or _lacks_a_quarter(_build_rolling_ttm_period(q_financials, q_cashflow)):
                trailing = getattr(tk, "ttm_income_stmt", None), getattr(tk, "ttm_cashflow", None)
            currencies = fetch_currencies(provider_symbol, timeout=3)
            return info, financials, cashflow, balance_sheet, q_financials, q_cashflow, currencies, q_balance_sheet, trailing
        except Exception as e:
            if "Too Many Requests" in str(e) or "Rate limited" in str(e):
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
            raise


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

    # Check success cache
    if prov_sym in _AUTOPSY_SUCCESS_CACHE:
        res, ts = _AUTOPSY_SUCCESS_CACHE[prov_sym]
        if now - ts < _SUCCESS_TTL_SECONDS:
            return res
        else:
            del _AUTOPSY_SUCCESS_CACHE[prov_sym]

    # Check error cache
    if prov_sym in _AUTOPSY_ERROR_CACHE:
        res, ts = _AUTOPSY_ERROR_CACHE[prov_sym]
        if now - ts < _ERROR_TTL_SECONDS:
            return res
        else:
            del _AUTOPSY_ERROR_CACHE[prov_sym]

    try:
        raw_res = _run_with_deadline(_fetch_autopsy_raw, (prov_sym, 10.0), timeout_sec=10.0, admission_timeout=10.0)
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
        else:
            info, financials, cashflow, balance_sheet, q_financials, q_cashflow, currencies, q_balance_sheet = {}, *[None] * 7
            trailing_income = trailing_cashflow = None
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
    ttm_period = _build_rolling_ttm_period(q_financials, q_cashflow, balance_sheet)
    newest_quarter = _newest_column(q_financials)
    total = _trailing_period(
        trailing_income, trailing_cashflow, not_before=sorted_cols[0] if newest_quarter is None else newest_quarter,
    )
    if total is not None and (_lacks_a_quarter(ttm_period) or _is_newer_and_as_complete(total, ttm_period)):
        ttm_period = total

    snapshot = FinancialAutopsySnapshot(
        ticker=resolved_asset.raw_symbol,
        provider_symbol=prov_sym,
        market=market,
        currency=str(currency),
        statement_currency=statement_currency,
        unit="raw",
        source="Yahoo Finance (yfinance)",
        source_tier="primary_best_effort",
        retrieval_timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        periods=periods,
        ttm_period=ttm_period,
        trailing_quarters_growth=_trailing_quarters_yoy(q_financials),
        current_pe=current_pe,
        forward_pe=forward_pe,
        market_cap=market_cap,
        health_summary=health_summary,
    )

    succ_res = FinancialAutopsyFetchResult(
        asset=resolved_asset,
        status="success",
        snapshot=snapshot,
    )
    _AUTOPSY_SUCCESS_CACHE[prov_sym] = (succ_res, now)
    return succ_res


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


# ==============================================================================
# SEC 10-Q / XBRL Financial Filings Adapter & Point-in-Time TTM Engine (P0.3)
# ==============================================================================

class XBRLFactRecord(BaseModel):
    cik: str
    form: str  # "10-Q", "10-K", "10-Q/A", "10-K/A"
    accession_number: str
    filed_date: str  # YYYY-MM-DD
    fiscal_period_end: str  # YYYY-MM-DD
    fiscal_period_start: Optional[str] = None
    duration_days: int = 90  # 90, 180, 270, 365
    concept: str  # "revenue", "operating_income", "operating_cash_flow", "capex", "tax_expense", "pretax_income"
    tag: str
    unit: str = "USD"
    value: float
    is_consolidated: bool = True
    source_hash: Optional[str] = None
    lineage_status: str = "as_reported"


class SecFinancialFilingsAdapter:
    """Institutional SEC XBRL adapter with ConceptResolver, FactSelector, and PIT Cutoffs."""

    CONCEPT_TAG_MAP: Dict[str, List[str]] = {
        "revenue": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "Revenues",
            "SalesRevenueServicesGross",
        ],
        "operating_income": [
            "OperatingIncomeLoss",
            "OperatingIncome",
        ],
        "operating_cash_flow": [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
        "capex": [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
            "PaymentsForPropertyPlantAndEquipment",
        ],
        "tax_expense": [
            "IncomeTaxExpenseBenefit",
            "IncomeTaxExpenseBenefitContinuingOperations",
        ],
        "pretax_income": [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxes",
            "OperatingIncomeLoss",
        ],
    }

    @classmethod
    def select_facts(
        cls,
        facts: List[XBRLFactRecord],
        as_of_date: Optional[str] = None,
    ) -> List[XBRLFactRecord]:
        """Filters facts with PIT cutoff (filed_date <= as_of_date) and selects latest filed revision per period/concept."""
        filtered = [f for f in facts if f.is_consolidated and (as_of_date is None or f.filed_date <= as_of_date)]
        # Sort by filed_date ascending so latest supersedes
        filtered.sort(key=lambda x: x.filed_date)
        dedup_map: Dict[Tuple[str, str, int], XBRLFactRecord] = {}
        for f in filtered:
            key = (f.concept, f.fiscal_period_end, f.duration_days)
            dedup_map[key] = f
        return list(dedup_map.values())


def deaccumulate_quarterly_cashflows(
    cumulative_periods: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Converts cumulative YTD cash flows (10-Q 6M, 9M, 10-K FY, 52/53-week, or transition stubs) into standalone single quarters.

    Prevents double-counting in TTM aggregation.
    Formula:
      Quarter_n = Cumulative_n - Cumulative_{n-1} (within the same fiscal year)
    """
    sorted_periods = sorted(cumulative_periods, key=lambda p: p.get("fiscal_period_end", ""))
    standalone_quarters: List[Dict[str, Any]] = []

    # Group by fiscal year
    by_year: Dict[str, List[Dict[str, Any]]] = {}
    for p in sorted_periods:
        fy = p.get("fiscal_year") or p.get("fiscal_period_end", "")[:4]
        by_year.setdefault(fy, []).append(p)

    for fy, periods in by_year.items():
        # Sort by duration_days ascending
        periods.sort(key=lambda x: x.get("duration_days", 90))
        prev_ocf_cum = 0.0
        prev_capex_cum = 0.0
        prev_rev_cum = 0.0
        prev_op_inc_cum = 0.0
        prev_net_inc_cum = 0.0
        prev_tax_cum = 0.0
        prev_pretax_cum = 0.0
        prev_dur_cum = 0

        for p in periods:
            dur = p.get("duration_days", 90)
            raw_ocf = float(p.get("operating_cash_flow") or 0.0)
            raw_capex = float(p.get("capital_expenditure") or 0.0)
            raw_rev = float(p.get("total_revenue") or 0.0)
            raw_op_inc = float(p.get("operating_income") or 0.0)
            raw_net_inc = float(p.get("net_income") or 0.0)
            raw_tax = float(p.get("tax_expense") or 0.0)
            raw_pretax = float(p.get("income_before_tax") or 0.0)

            if dur <= 95 and prev_dur_cum == 0:
                # Standalone first quarter or discrete quarter
                standalone_ocf = raw_ocf
                standalone_capex = raw_capex
                standalone_rev = raw_rev
                standalone_op_inc = raw_op_inc
                standalone_net_inc = raw_net_inc
                standalone_tax = raw_tax
                standalone_pretax = raw_pretax
                standalone_dur = dur
                prev_ocf_cum = raw_ocf
                prev_capex_cum = raw_capex
                prev_rev_cum = raw_rev
                prev_op_inc_cum = raw_op_inc
                prev_net_inc_cum = raw_net_inc
                prev_tax_cum = raw_tax
                prev_pretax_cum = raw_pretax
                prev_dur_cum = dur
            else:
                # Cumulative YTD -> Subtract previous cumulative
                standalone_ocf = raw_ocf - prev_ocf_cum
                standalone_capex = raw_capex - prev_capex_cum
                standalone_rev = raw_rev - prev_rev_cum if p.get("is_revenue_cumulative", False) else raw_rev
                standalone_op_inc = raw_op_inc - prev_op_inc_cum if p.get("is_operating_income_cumulative", False) else raw_op_inc
                standalone_net_inc = raw_net_inc - prev_net_inc_cum if p.get("is_net_income_cumulative", False) else raw_net_inc
                standalone_tax = raw_tax - prev_tax_cum if p.get("is_tax_cumulative", False) else raw_tax
                standalone_pretax = raw_pretax - prev_pretax_cum if p.get("is_pretax_cumulative", False) else raw_pretax
                standalone_dur = dur - prev_dur_cum

                prev_ocf_cum = raw_ocf
                prev_capex_cum = raw_capex
                if p.get("is_revenue_cumulative", False):
                    prev_rev_cum = raw_rev
                if p.get("is_operating_income_cumulative", False):
                    prev_op_inc_cum = raw_op_inc
                if p.get("is_net_income_cumulative", False):
                    prev_net_inc_cum = raw_net_inc
                if p.get("is_tax_cumulative", False):
                    prev_tax_cum = raw_tax
                if p.get("is_pretax_cumulative", False):
                    prev_pretax_cum = raw_pretax
                prev_dur_cum = dur

            standalone_fcf = standalone_ocf - standalone_capex
            standalone_quarters.append({
                "fiscal_period_start": p.get("fiscal_period_start"),
                "fiscal_period_end": p.get("fiscal_period_end"),
                "fiscal_quarter": p.get("fiscal_quarter"),
                "fiscal_year": fy,
                "duration_days": standalone_dur if standalone_dur > 0 else dur,
                "total_revenue": standalone_rev,
                "operating_income": standalone_op_inc,
                "operating_cash_flow": standalone_ocf,
                "capital_expenditure": standalone_capex,
                "net_income": standalone_net_inc,
                "free_cash_flow": standalone_fcf,
                "tax_expense": standalone_tax,
                "income_before_tax": standalone_pretax,
                "total_debt": p.get("total_debt"),
                "stockholders_equity": p.get("stockholders_equity"),
                "cash_and_equivalents": p.get("cash_and_equivalents"),
            })

    return standalone_quarters


def compute_ttm_standardized_fundamentals(
    standalone_quarters: List[Dict[str, Any]],
    issuer_reported_fcf: Optional[float] = None,
    market: str = "US",
    is_us_domestic: bool = True,
) -> Dict[str, Any]:
    """Computes Standardized TTM fundamentals from contiguous standalone quarters with duration coverage validation."""
    if len(standalone_quarters) < 4:
        return {
            "status": "insufficient_quarters",
            "exclusion_reason": "insufficient_quarters",
            "ttm_revenue": None,
            "ttm_operating_income": None,
            "standardized_ttm_gaap_operating_margin_pct": None,
            "standardized_ttm_fcf": None,
            "issuer_reported_fcf": issuer_reported_fcf,
            "fcf_reconciliation_delta": None,
            "ocf_to_net_income": None,
            "ttm_effective_tax_rate_pct": None,
            "effective_tax_rate_used_dec": 0.21 if (market == "US" and is_us_domestic) else None,
            "tax_policy_note": "default_statutory_due_to_insufficient_quarters",
        }

    # Sort chronological
    sorted_q = sorted(standalone_quarters, key=lambda q: q.get("fiscal_period_end", ""))
    latest_4 = sorted_q[-4:]

    # Validate Contiguous Date Ranges & Annual Duration Coverage (364-371 days)
    total_duration_days = sum(q.get("duration_days", 90) for q in latest_4)
    has_gap_or_overlap = False

    for i in range(len(latest_4) - 1):
        end_str = latest_4[i].get("fiscal_period_end")
        start_next_str = latest_4[i + 1].get("fiscal_period_start")
        end_next_str = latest_4[i + 1].get("fiscal_period_end")
        if end_str and end_next_str:
            try:
                d_end = datetime.strptime(end_str[:10], "%Y-%m-%d").date()
                d_end_next = datetime.strptime(end_next_str[:10], "%Y-%m-%d").date()
                if d_end >= d_end_next:  # Overlap
                    has_gap_or_overlap = True
                    break
                if start_next_str:
                    d_start_next = datetime.strptime(start_next_str[:10], "%Y-%m-%d").date()
                    if (d_start_next - d_end).days > 2:  # Gap > 1 day
                        has_gap_or_overlap = True
                        break
            except Exception:
                pass

    if has_gap_or_overlap or not (350 <= total_duration_days <= 380):
        return {
            "status": "partial",
            "exclusion_reason": "incomplete_trailing_duration_coverage",
            "total_duration_days": total_duration_days,
            "has_gap_or_overlap": has_gap_or_overlap,
            "ttm_revenue": None,
            "ttm_operating_income": None,
            "standardized_ttm_gaap_operating_margin_pct": None,
            "standardized_ttm_fcf": None,
            "issuer_reported_fcf": issuer_reported_fcf,
            "fcf_reconciliation_delta": None,
            "ocf_to_net_income": None,
            "ttm_effective_tax_rate_pct": None,
            "effective_tax_rate_used_dec": 0.21 if (market == "US" and is_us_domestic) else None,
            "tax_policy_note": "incomplete_trailing_duration_coverage",
        }

    ttm_rev = sum(q.get("total_revenue", 0.0) for q in latest_4)
    ttm_op_inc = sum(q.get("operating_income", 0.0) for q in latest_4)
    ttm_ocf = sum(q.get("operating_cash_flow", 0.0) for q in latest_4)
    ttm_capex = sum(q.get("capital_expenditure", 0.0) for q in latest_4)
    ttm_net_inc = sum(q.get("net_income", 0.0) for q in latest_4)
    standardized_fcf = ttm_ocf - ttm_capex

    gaap_margin_pct = (ttm_op_inc / ttm_rev * 100.0) if ttm_rev > 0 else None
    ocf_to_ni = (ttm_ocf / ttm_net_inc) if ttm_net_inc > 0 else None

    ttm_tax = sum(q.get("tax_expense", 0.0) for q in latest_4)
    ttm_pretax = sum(q.get("income_before_tax", 0.0) for q in latest_4)

    # Effective Tax Rate Policy: GAAP normalized statutory fallback (21% US Federal)
    if ttm_pretax > 0 and 0.05 <= (ttm_tax / ttm_pretax) <= 0.45:
        tax_rate_dec = ttm_tax / ttm_pretax
        tax_policy_note = "standardized_ttm_effective_tax_rate"
    elif market == "US" and is_us_domestic:
        tax_rate_dec = 0.21  # Normalized US federal statutory fallback
        tax_policy_note = "US_FEDERAL_STATUTORY_21PCT"
    else:
        tax_rate_dec = 0.20
        tax_policy_note = "jurisdiction_normalized_tax_policy"

    recon_delta = (issuer_reported_fcf - standardized_fcf) if issuer_reported_fcf is not None else 0.0

    return {
        "status": "complete",
        "latest_fiscal_period_end": latest_4[-1].get("fiscal_period_end"),
        "total_duration_days": total_duration_days,
        "ttm_revenue": round(ttm_rev, 2),
        "ttm_operating_income": round(ttm_op_inc, 2),
        "ttm_operating_cash_flow": round(ttm_ocf, 2),
        "ttm_capital_expenditure": round(ttm_capex, 2),
        "ttm_net_income": round(ttm_net_inc, 2),
        "standardized_ttm_gaap_operating_margin_pct": round(gaap_margin_pct, 2) if gaap_margin_pct is not None else None,
        "standardized_ttm_fcf": round(standardized_fcf, 2),
        "issuer_reported_fcf": round(issuer_reported_fcf, 2) if issuer_reported_fcf is not None else None,
        "fcf_reconciliation_delta": round(recon_delta, 2),
        "ocf_to_net_income": round(ocf_to_ni, 2) if ocf_to_ni is not None else None,
        "ttm_effective_tax_rate_pct": round(tax_rate_dec * 100.0, 2),
        "effective_tax_rate_used_dec": round(tax_rate_dec, 4),
        "tax_policy_note": tax_policy_note,
    }


def compute_roic_average_invested_capital(
    nopat_ttm: float,
    beginning_balance_sheet: Dict[str, Any],
    ending_balance_sheet: Dict[str, Any],
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Calculates ROIC using NOPAT TTM / Average Invested Capital across beginning and ending periods."""
    def _inv_cap(bs: Dict[str, Any]) -> float:
        debt = float(bs.get("total_debt") or 0.0)
        equity = float(bs.get("stockholders_equity") or bs.get("total_equity") or 0.0)
        cash = float(bs.get("cash_and_equivalents") or bs.get("total_cash") or 0.0)
        return debt + equity - cash

    ic_beg = _inv_cap(beginning_balance_sheet)
    ic_end = _inv_cap(ending_balance_sheet)
    ic_avg = (ic_beg + ic_end) / 2.0

    if ic_avg <= 0:
        return None, {
            "ic_beginning": ic_beg,
            "ic_ending": ic_end,
            "ic_average": ic_avg,
            "status": "non_positive_invested_capital",
        }

    roic_pct = (nopat_ttm / ic_avg) * 100.0
    return round(roic_pct, 2), {
        "ic_beginning": round(ic_beg, 2),
        "ic_ending": round(ic_end, 2),
        "ic_average": round(ic_avg, 2),
        "status": "calculated",
    }
