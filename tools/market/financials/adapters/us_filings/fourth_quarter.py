"""The fourth quarter, which nobody files: the year less the three quarters, and the EPS of the press release."""
from typing import Optional

from tools.market.financials.adapters.us_filings.free_cash_flow import add_the_companys_figure, work_out_free_cash_flow
from tools.market.financials.adapters.us_filings.records import Notes, Periods, Releases, empty_period
from tools.market.financials.domain.cells import (
    FREE_CASH_FLOW_KEYS,
    StatementKind,
    as_reported,
    keys_of,
    not_there,
    value_of,
)
from tools.market.financials.domain.models import FinancialCellDTO, FinancialPeriodDTO
from tools.market.financials.domain.reporting_currency import in_same_currency
from tools.market.financials.domain.stock_splits import restate_per_share

_EPS = ("eps_basic", "eps_diluted")
ThreeQuarters = tuple[Optional[FinancialPeriodDTO], ...]


def _quarter_of(year: FinancialPeriodDTO, kind: StatementKind, is_derived: bool = True) -> FinancialPeriodDTO:
    return empty_period(kind, year.fiscal_year, 4, year.period_end_date, year.form_type, year.filing_url, is_derived)


def _year_less_the_quarters(
    key: str, year: FinancialPeriodDTO, quarters: ThreeQuarters, inputs: Optional[list[str]] = None,
) -> FinancialCellDTO:
    whole, parts = value_of(year, key), [value_of(quarter, key) for quarter in quarters]
    if whole is None or any(part is None for part in parts):
        return not_there(year.filing_url)
    return FinancialCellDTO(
        value=round(whole - (parts[0] + parts[1] + parts[2]), 2),
        source_type="derived",
        source_filing_url=year.filing_url,
        derivation="FY minus (Q1 + Q2 + Q3)",
        formula="FY - (Q1 + Q2 + Q3)",
        input_items=inputs,
        is_derived=True,
    )


def _income(year: FinancialPeriodDTO, quarters: ThreeQuarters, notes: Notes, releases: Releases) -> FinancialPeriodDTO:
    fourth = _quarter_of(year, "income")
    for key in keys_of("income"):
        if key not in _EPS:
            fourth.items[key] = _year_less_the_quarters(key, year, quarters, [key])
    basic, diluted, url, filed = releases.fourth_quarter_eps(year.fiscal_year, year.period_end_date)
    for key, value in (("eps_diluted", diluted), ("eps_basic", basic)):
        fourth.items[key] = not_there(year.filing_url) if value is None else as_reported(
            value, "8-K Exhibit 99.1 Press Release", url or year.filing_url,
        )
    restate_per_share(fourth.items, filed, notes.splits)
    return fourth


def _cash_flow(year: FinancialPeriodDTO, quarters: ThreeQuarters, notes: Notes, releases: Releases) -> FinancialPeriodDTO:
    fourth = _quarter_of(year, "cash_flow")
    for key in keys_of("cash_flow"):
        if key not in FREE_CASH_FLOW_KEYS:
            fourth.items[key] = _year_less_the_quarters(key, year, quarters)
    calculated = work_out_free_cash_flow(fourth)
    add_the_companys_figure(fourth, calculated, releases, notes.continuing_in_quarter(year.fiscal_year, 4))
    return fourth


def add_fourth_quarters(years: Periods, quarters: Periods, notes: Notes, releases: Releases) -> None:
    """Only where the year and its three quarters are there, in one currency."""
    for key, year in list(years.income.items()):
        first_three = [f"{year.fiscal_year}-Q{number}" for number in (1, 2, 3)]
        incomes = tuple(quarters.income.get(k) for k in first_three)
        if not all(incomes) or not all(
            in_same_currency(notes.currencies, year.period_end_date, q.period_end_date) for q in incomes
        ):
            continue
        fourth = f"{year.fiscal_year}-Q4"
        quarters.income[fourth] = _income(year, incomes, notes, releases)
        if at_year_end := years.balance_sheet.get(key):
            snapshot = _quarter_of(at_year_end, "balance_sheet", is_derived=False)
            snapshot.items.update(at_year_end.items)
            quarters.balance_sheet[fourth] = snapshot
        if cash_flow := years.cash_flow.get(key):
            quarters.cash_flow[fourth] = _cash_flow(
                cash_flow, tuple(quarters.cash_flow.get(k) for k in first_three), notes, releases,
            )
