"""Oldest year of a foreign company's statements, read from its annual report at the SEC.

Yahoo gives four full years and a fifth with next to nothing in it. The annual report of the following
year shows that fifth year too, as its comparison column.
"""
from datetime import date, timedelta
import logging
from typing import Any, Optional

from core.data_health import check
from tools.market.financials.adapters.edgar_subclient import (
    EdgarSubclient,
    has_statements,
    list_recent_filings_only,
    statement_to_dataframe,
)
from tools.market.financials.domain.models import FinancialCellDTO, FinancialPeriodDTO
from tools.market.financials.domain.normalizer import (
    collect_distinct_authoritative_filings,
    match_comparison_values,
    select_xbrl_column,
    validate_sec_url,
)

log = logging.getLogger(__name__)
_FORMS = ["20-F", "20-F/A", "40-F", "40-F/A"]
_READERS = {"income": "income_statement", "balance_sheet": "balance_sheet", "cash_flow": "cash_flow_statement"}


def _annual_report(ticker: str, period_end: str) -> Optional[Any]:
    if not EdgarSubclient().init_identity():
        return None
    from edgar import Company

    with check("equity.financials_sec", ticker) as answer:
        company = Company(ticker)
        list_recent_filings_only(company)
        listed = answer.got(list(company.get_filings(form=_FORMS) or []))
    # Asking a filing for its period downloads it, so only those filed in the year after are asked.
    end = date.fromisoformat(period_end)
    first, last = str(end), str(end + timedelta(days=366))
    near = [f for f in listed if first < str(f.filing_date) <= last]
    filings = [f for f in near if str(f.period_of_report)[:10] == period_end]
    return next(iter(collect_distinct_authoritative_filings(filings, 1, has_statements)), None)


def read_year_before(
    ticker: str, known: dict[str, FinancialPeriodDTO], older_ends: dict[str, str]
) -> dict[str, dict[str, FinancialCellDTO]]:
    """Cells of the year before the `known` one, per statement; empty when there is no report to read.

    A line counts only when the report shows the same amount as Yahoo for the known year, so both
    sources mean the same thing, in the same currency.
    """
    cells: dict[str, dict[str, FinancialCellDTO]] = {}
    try:
        if not known:
            return {}
        filing = _annual_report(ticker, next(iter(known.values())).period_end_date)
        if filing is None:
            return {}
        statements = filing.xbrl().statements
        url = validate_sec_url(getattr(filing, "filing_url", None))
        for kind, period in known.items():
            statement = getattr(statements, _READERS[kind])()
            if not statement:
                continue
            df = statement_to_dataframe(statement)
            columns = [str(c) for c in df.columns]
            known_col = select_xbrl_column(columns, period.period_end_date, kind, is_quarterly=False)[0]
            older_col = select_xbrl_column(columns, older_ends[kind], kind, is_quarterly=False)[0]
            if known_col and older_col:
                amounts = {key: cell.value for key, cell in period.items.items() if cell.value is not None}
                cells[kind] = {
                    key: FinancialCellDTO(
                        value=value, source_type="reported", source_concept=concept, source_filing_url=url,
                    )
                    for key, (value, concept) in match_comparison_values(df, amounts, known_col, older_col).items()
                }
    except Exception as exc:
        log.warning("Could not read the annual report of %s: %s", ticker, exc)
    return cells
