"""The years, from the 10-K reports."""
import logging

from tools.market.financials.adapters.edgar_subclient import FiledStatements
from tools.market.financials.adapters.us_filings.free_cash_flow import add_the_companys_figure, work_out_free_cash_flow
from tools.market.financials.adapters.us_filings.records import Filed, Notes, Periods, Releases, empty_period, end_of
from tools.market.financials.adapters.us_filings.tables import column_of, read_balance_sheet, read_income, read_lines
from tools.market.financials.domain.fiscal_calendar import fiscal_year_of, parse_period_date
from tools.market.financials.domain.models import FinancialPeriodDTO
from tools.market.financials.domain.normalizer import continuing_operating_cash_flow

log = logging.getLogger(__name__)


def _read_cash_flow(statements: FiledStatements, period: FinancialPeriodDTO, notes: Notes, releases: Releases) -> None:
    table = statements.cash_flow
    if table is None:
        return
    if column := column_of("cash_flow", table, period):
        read_lines("cash_flow", table, column, period)
        calculated = work_out_free_cash_flow(period)
        continuing = continuing_operating_cash_flow(table, column)
        notes.continuing_to_date[(period.fiscal_year, 4)] = continuing
        add_the_companys_figure(period, calculated, releases, continuing)


def read_years(filed: Filed, notes: Notes, releases: Releases) -> Periods:
    years = Periods()
    for filing, statements in filed.of_the_years():
        end = end_of(filing)
        period_end = parse_period_date(end)
        if period_end is None:
            continue
        year = fiscal_year_of(period_end)
        url, form = notes.sources.get(end, (None, "10-K"))
        income = empty_period("income", year, None, end, form, url)
        balance_sheet = empty_period("balance_sheet", year, None, end, form, url)
        cash_flow = empty_period("cash_flow", year, None, end, form, url)
        try:
            read_income(filing, statements, income, notes)
            read_balance_sheet(statements, balance_sheet)
            _read_cash_flow(statements, cash_flow, notes, releases)
        except Exception as e:
            log.warning("Error extracting 10-K %s: %s", end, e)

        key = income.period_key
        years.income[key], years.balance_sheet[key], years.cash_flow[key] = income, balance_sheet, cash_flow
    return years
