"""The first three quarters of each year, from the 10-Q reports."""
from datetime import date, datetime, timezone
import logging
from typing import Optional

from tools.market.financials.adapters.us_filings.free_cash_flow import add_the_companys_figure, work_out_free_cash_flow
from tools.market.financials.adapters.us_filings.records import Filed, Notes, Periods, Releases, empty_period, end_of
from tools.market.financials.adapters.us_filings.tables import column_of, read_balance_sheet, read_income
from tools.market.financials.domain.cells import FREE_CASH_FLOW_KEYS, as_reported, keys_of, not_there
from tools.market.financials.domain.fiscal_calendar import parse_period_date, resolve_fiscal_quarter
from tools.market.financials.domain.models import FinancialCellDTO, FinancialPeriodDTO
from tools.market.financials.domain.normalizer import continuing_operating_cash_flow, extract_canonical_cell_from_df

log = logging.getLogger(__name__)

# (value, concept) by line, since the start of the year
ToDate = dict[str, tuple[Optional[float], Optional[str]]]


def _year_ends(filed: Filed, notes: Notes) -> list[date]:
    ends = filed.year_ends()
    if not ends and filed.quarterly:
        ends = [date(datetime.now(timezone.utc).year, 12, 31)]
        notes.warnings.append("No annual report filed yet: quarters assume a fiscal year ending in December.")
    return ends


def read_quarters(filed: Filed, notes: Notes, releases: Releases) -> Periods:
    quarters, to_date = Periods(), {}
    year_ends = _year_ends(filed, notes)
    for filing, statements in filed.of_the_quarters():
        end = end_of(filing)
        period_end = parse_period_date(end)
        if period_end is None:
            continue
        fiscal_period = resolve_fiscal_quarter(period_end, year_ends)
        if fiscal_period is None:
            notes.warnings.append(f"Skipped the 10-Q for {end}: it does not fit the company's fiscal year.")
            continue
        url, form = notes.sources.get(end, (None, "10-Q"))
        income = empty_period("income", *fiscal_period, end, form, url)
        balance_sheet = empty_period("balance_sheet", *fiscal_period, end, form, url)
        cash_flow = empty_period("cash_flow", *fiscal_period, end, form, url)
        try:
            read_income(filing, statements, income, notes)
            read_balance_sheet(statements, balance_sheet)
            if (table := statements.cash_flow) is not None and (column := column_of("cash_flow", table, cash_flow)):
                to_date[fiscal_period] = {
                    key: extract_canonical_cell_from_df(table, key, column) for key in keys_of("cash_flow")
                }
                notes.continuing_to_date[fiscal_period] = continuing_operating_cash_flow(table, column)
        except Exception as e:
            log.warning("Error extracting 10-Q %s: %s", end, e)

        key = income.period_key
        quarters.income[key], quarters.balance_sheet[key], quarters.cash_flow[key] = income, balance_sheet, cash_flow

    for (year, quarter), figures in to_date.items():
        if period := quarters.cash_flow.get(f"{year}-Q{quarter}"):
            _own_three_months(period, figures, to_date.get((year, quarter - 1)))
            calculated = work_out_free_cash_flow(period)
            add_the_companys_figure(period, calculated, releases, notes.continuing_in_quarter(year, quarter))
    return quarters


def _own_three_months(period: FinancialPeriodDTO, figures: ToDate, before: Optional[ToDate]) -> None:
    """The quarter's own cash flow: since the start of the year, less the same to the quarter before."""
    quarter = period.fiscal_quarter
    for key in keys_of("cash_flow"):
        if key in FREE_CASH_FLOW_KEYS:
            continue
        value, concept = figures[key]
        if quarter == 1:
            period.items[key] = as_reported(value, concept, period.filing_url)
            continue
        earlier = before[key][0] if before else None
        if value is None or earlier is None:
            period.items[key] = not_there(period.filing_url)
            continue
        period.items[key] = FinancialCellDTO(
            value=round(value - earlier, 2),
            source_type="derived",
            source_concept=concept,
            source_filing_url=period.filing_url,
            derivation=f"YTD Q{quarter} minus YTD Q{quarter - 1}",
            formula=f"YTD_Q{quarter} - YTD_Q{quarter - 1}",
            is_derived=True,
        )
