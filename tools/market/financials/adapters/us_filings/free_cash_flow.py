"""Free cash flow of one period: worked out from its cash flow, and as the company gives it in its press release."""
from typing import Optional

from tools.market.financials.adapters.us_filings.records import Releases
from tools.market.financials.domain.cells import not_there, value_of
from tools.market.financials.domain.models import FinancialCellDTO, FinancialPeriodDTO


def work_out_free_cash_flow(period: FinancialPeriodDTO) -> Optional[float]:
    operating, spent = value_of(period, "operating_cash_flow"), value_of(period, "capital_expenditure")
    if operating is None or spent is None:
        return None
    calculated = round(operating - abs(spent), 2)
    period.items["calculated_free_cash_flow"] = FinancialCellDTO(
        value=calculated,
        source_type="derived",
        source_filing_url=period.filing_url,
        derivation="Operating Cash Flow - |CapEx|",
        formula="OCF - |CapEx|",
        input_items=["operating_cash_flow", "capital_expenditure"],
        is_derived=True,
    )
    period.items["free_cash_flow"] = FinancialCellDTO(
        value=calculated,
        source_type="derived",
        source_filing_url=period.filing_url,
        derivation="Operating Cash Flow - |CapEx|",
        is_derived=True,
    )
    return calculated


def add_the_companys_figure(
    period: FinancialPeriodDTO, calculated: Optional[float], releases: Releases, continuing: Optional[float],
) -> None:
    """Non-GAAP free cash flow from Exhibit 99.1 of the 8-K, and how it differs from the calculated one."""
    adjustments, reported, url, explanation, reason = releases.free_cash_flow(
        period.period_end_date, value_of(period, "operating_cash_flow"), calculated, continuing,
    )
    if reported is not None:
        period.items["reported_free_cash_flow"] = FinancialCellDTO(
            value=reported,
            source_type="reported",
            source_concept="8-K Exhibit 99.1 Press Release Non-GAAP Reconciliation",
            source_filing_url=url or period.filing_url,
            is_derived=False,
        )
        period.items["free_cash_flow_adjustments"] = FinancialCellDTO(
            value=adjustments,
            source_type="derived",
            source_filing_url=url or period.filing_url,
            derivation=f"Reported FCF - Calculated FCF: {explanation}",
            is_derived=True,
        )
    elif calculated is not None and reason != "FCF_RECONCILIATION_FAILED":
        period.items["reported_free_cash_flow"] = FinancialCellDTO(
            value=calculated,
            source_type="derived",
            source_filing_url=period.filing_url,
            derivation="Equal to Calculated FCF (no company figure for this period found in the earnings releases)",
            is_derived=True,
        )
        period.items["free_cash_flow_adjustments"] = FinancialCellDTO(
            value=0.0,
            source_type="not_applicable",
            source_filing_url=period.filing_url,
            derivation="No company FCF for this period found in the earnings releases",
            is_derived=False,
        )
    else:
        for key in ("reported_free_cash_flow", "free_cash_flow_adjustments"):
            period.items[key] = not_there(period.filing_url, reason or "FCF_RECONCILIATION_NOT_FOUND")
