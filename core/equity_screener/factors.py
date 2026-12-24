"""Turn several years of accounts and today's quote into comparable factor values."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Sequence

from core.equity_screener.models import AnnualRow, UniverseMember

YEARS = 5
MIN_YEARS = 4
# A yearly report is treated as public 90 days after the year ends, the slowest SEC deadline for a 10-K.
REPORTING_LAG = timedelta(days=90)
MAX_REPORT_AGE = timedelta(days=550)
_HUNDRED = Decimal("100")
PRICE_YEAR = timedelta(days=365)


def usable_years(rows: Sequence[AnnualRow], as_of: date) -> List[AnnualRow]:
    """Latest consecutive fiscal years already public on `as_of`, oldest first; empty when too few or too old."""
    public = sorted((r for r in rows if r.assets > 0 and r.fiscal_end + REPORTING_LAG <= as_of), key=lambda r: r.fiscal_end)
    if not public or as_of - public[-1].fiscal_end > MAX_REPORT_AGE:
        return []
    run = [public[-1]]
    for row in reversed(public[:-1]):
        gap = (run[0].fiscal_end - row.fiscal_end).days
        if gap < 330:  # the same year reported twice
            continue
        if gap > 400 or len(run) == YEARS:
            break
        run.insert(0, row)
    return run if len(run) >= MIN_YEARS else []


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal(0)) / len(values)


def _mean_of(values: Sequence[Optional[Decimal]], minimum: int) -> Optional[Decimal]:
    known = [v for v in values if v is not None]
    return _mean(known) if len(known) >= minimum else None


def _std(values: Sequence[Decimal]) -> Decimal:
    mean = _mean(values)
    return _mean([(v - mean) ** 2 for v in values]).sqrt()


def yearly_profitability(rows: Sequence[AnnualRow], is_financial: bool) -> List[Decimal]:
    """Profit over assets per year; one definition for all years so a change in reporting is not read as a trend.

    Older years without the figure are left off, a missing latest year is not.
    """
    if is_financial:
        return [r.net_income / r.assets for r in rows]
    known: List[Decimal] = []
    for r in reversed(rows):
        if r.operating_income is None:
            break
        known.insert(0, r.operating_income / r.assets)
    return known if len(known) >= MIN_YEARS else []


def revenue_cagr(rows: Sequence[AnnualRow]) -> Optional[Decimal]:
    first, last = rows[0].revenue, rows[-1].revenue
    if first is None or last is None or first <= 0 or last <= 0:
        return None
    return (last / first) ** (Decimal(1) / (len(rows) - 1)) - 1


def dividend_cover(rows: Sequence[AnnualRow], from_profit: bool) -> Optional[Decimal]:
    """Average cash left after investment, or profit, for each unit of dividends paid."""
    paid = _mean_of([r.dividends_paid for r in rows], MIN_YEARS - 1)
    if paid is None or paid <= 0:
        return None
    if from_profit:
        return _mean([r.net_income for r in rows]) / paid
    free_cash = _mean_of(
        [r.operating_cash_flow - r.capex if r.operating_cash_flow is not None and r.capex is not None else None for r in rows],
        MIN_YEARS - 1,
    )
    return None if free_cash is None else free_cash / paid


def momentum_12_1(m: UniverseMember, as_of: date) -> Optional[Decimal]:
    """Twelve-month move without roughly the last month.

    The 50-day average is centred about a month ago, so it stands in for the price at that time.
    """
    if m.price is None or m.avg_price_50d is None or m.change_52w_pct is None:
        return None
    # For a younger listing the quoted change starts at its first day, not a year ago.
    if m.first_trade is not None and as_of - m.first_trade < PRICE_YEAR:
        return None
    growth = 1 + m.change_52w_pct / _HUNDRED
    if growth <= 0 or m.price <= 0:
        return None
    return m.avg_price_50d / (m.price / growth) - 1


def compute_metrics(
    m: UniverseMember,
    rows: Sequence[AnnualRow],
    usd_rate: Optional[Decimal],
    as_of: date,
    dividend_rows: Sequence[AnnualRow] = (),
    profit_rows: Sequence[AnnualRow] = (),
) -> Dict[str, Decimal]:
    """`usd_rate` is the dollar value of one unit of the accounts' currency, None when unknown.

    Dividend cover comes from `dividend_rows` and yearly profitability from `profit_rows` alone when given:
    one figure never mixes two sources.
    """
    out: Dict[str, Optional[Decimal]] = {"momentum_12_1": momentum_12_1(m, as_of)}
    if m.dividend_yield_pct is not None and m.dividend_yield_pct > 0:
        out["dividend_yield"] = m.dividend_yield_pct / _HUNDRED
    if rows:
        profit = yearly_profitability(profit_rows or rows, m.is_financial)
        if profit:
            out["operating_profitability_5y"] = _mean(profit)
            out["latest_profitability"] = profit[-1]
            out["profit_stability"] = -_std(profit)
        out["gross_profitability_5y"] = _mean_of(
            [r.gross_profit / r.assets if r.gross_profit is not None else None for r in rows], MIN_YEARS - 1
        )
        out["cash_backed_profit"] = _mean_of(
            [(r.operating_cash_flow - r.net_income) / r.assets if r.operating_cash_flow is not None else None for r in rows],
            MIN_YEARS - 1,
        )
        if rows[-1].equity is not None:
            out["low_liabilities"] = rows[-1].equity / rows[-1].assets
        if all(r.equity is not None and r.equity > 0 for r in rows):
            out["roe_5y"] = _mean([r.net_income / r.equity for r in rows])  # type: ignore[operator]
        out["revenue_cagr_5y"] = revenue_cagr(rows)
        out["dividend_cover_5y"] = dividend_cover(dividend_rows or rows, m.pays_dividends_from_profit)
        if usd_rate is not None and m.market_cap:
            if rows[-1].equity is not None and rows[-1].equity > 0:
                out["latest_year_pb"] = m.market_cap / (rows[-1].equity * usd_rate)
            out["earnings_yield_5y"] = _mean([r.net_income for r in rows]) * usd_rate / m.market_cap
            if rows[-1].net_income > 0:
                out["latest_year_pe"] = m.market_cap / (rows[-1].net_income * usd_rate)
    return {k: v for k, v in out.items() if v is not None}


def growing_years(rows: Sequence[AnnualRow]) -> Optional[tuple[int, int]]:
    """(years revenue rose, years compared) over the last four year-on-year steps."""
    revenue = [r.revenue for r in rows]
    if any(v is None for v in revenue):
        return None
    steps = list(zip(revenue, revenue[1:]))[-4:]
    return sum(b > a for a, b in steps), len(steps)  # type: ignore[operator]
