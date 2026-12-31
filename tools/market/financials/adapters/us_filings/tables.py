"""Reading one report's tables into the cells of a period."""
from typing import Any, Optional

from tools.market.financials.adapters.edgar_subclient import FiledStatements
from tools.market.financials.adapters.us_filings.records import Notes
from tools.market.financials.domain.cells import StatementKind, as_reported, keys_of
from tools.market.financials.domain.fiscal_calendar import parse_period_date
from tools.market.financials.domain.models import FinancialPeriodDTO
from tools.market.financials.domain.normalizer import (
    extract_canonical_cell_from_df,
    resolve_sub_line_items,
    select_xbrl_column,
)
from tools.market.financials.domain.stock_splits import restate_per_share


def column_of(kind: StatementKind, table: Any, period: FinancialPeriodDTO) -> Optional[str]:
    column, _, _ = select_xbrl_column(
        table.columns.tolist(), period.period_end_date, kind,
        is_quarterly=period.fiscal_quarter is not None, fiscal_quarter=period.fiscal_quarter,
    )
    return column


def read_lines(kind: StatementKind, table: Any, column: str, period: FinancialPeriodDTO) -> None:
    for key in keys_of(kind):
        period.items[key] = as_reported(*extract_canonical_cell_from_df(table, key, column), period.filing_url)


def read_income(filing: Any, statements: FiledStatements, period: FinancialPeriodDTO, notes: Notes) -> None:
    table = statements.income
    if table is None:
        return
    if statements.currency:
        notes.currencies[period.period_end_date] = statements.currency
    if column := column_of("income", table, period):
        read_lines("income", table, column, period)
        resolve_sub_line_items("income", period.items, df=table, target_col=column, filing_url=period.filing_url)
        restate_per_share(period.items, parse_period_date(getattr(filing, "filing_date", None)), notes.splits)


def read_balance_sheet(statements: FiledStatements, period: FinancialPeriodDTO) -> None:
    table = statements.balance_sheet
    if table is None:
        return
    if column := column_of("balance_sheet", table, period):
        read_lines("balance_sheet", table, column, period)
        resolve_sub_line_items("balance_sheet", period.items, df=table, target_col=column, filing_url=period.filing_url)
