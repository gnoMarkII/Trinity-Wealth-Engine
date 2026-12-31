"""How one figure of a statement is written down, and the statement that the figures make."""
from typing import Literal, Optional

from tools.market.financials.domain.constants import CANONICAL_LINE_ITEMS
from tools.market.financials.domain.models import (
    FinancialCellDTO,
    FinancialPeriodDTO,
    FinancialStatementCategoryDTO,
    LineItemMetaDTO,
)

StatementKind = Literal["income", "balance_sheet", "cash_flow"]
# Worked out from the other lines, or read in the press release: never taken from the table as they are.
FREE_CASH_FLOW_KEYS = ("free_cash_flow", "calculated_free_cash_flow", "reported_free_cash_flow", "free_cash_flow_adjustments")


def keys_of(kind: StatementKind) -> list[str]:
    return [meta["key"] for meta in CANONICAL_LINE_ITEMS[kind]]


def value_of(period: Optional[FinancialPeriodDTO], key: str) -> Optional[float]:
    return period.items.get(key, FinancialCellDTO()).value if period else None


def as_reported(value: Optional[float], concept: Optional[str], url: Optional[str] = None) -> FinancialCellDTO:
    """The figure as the source gives it. Without a value the cell says that there is none."""
    return FinancialCellDTO(
        value=value,
        source_type="reported" if value is not None else "unavailable",
        source_concept=concept,
        source_filing_url=url,
        is_derived=False,
    )


def not_there(url: Optional[str] = None, reason: Optional[str] = None) -> FinancialCellDTO:
    return FinancialCellDTO(
        value=None, source_type="unavailable", unavailable_reason=reason, source_filing_url=url, is_derived=False,
    )


def category(kind: StatementKind, periods: list[FinancialPeriodDTO]) -> FinancialStatementCategoryDTO:
    return FinancialStatementCategoryDTO(
        statement_type=kind,
        period_kind="instant" if kind == "balance_sheet" else "duration",
        periods=periods,
        line_items=[
            LineItemMetaDTO(
                canonical_key=meta["key"],
                display_label=meta["label"],
                unit_type=meta["unit_type"],
                is_primary_highlight=meta["is_primary"],
            )
            for meta in CANONICAL_LINE_ITEMS[kind]
        ],
    )
