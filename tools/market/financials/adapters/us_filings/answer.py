"""Growth, checks, coverage and ratios of the periods that were read, as one answer."""
from datetime import datetime, timezone

from tools.market.financials.adapters.us_filings.records import Notes, Periods
from tools.market.financials.domain.calculations import calc_yoy_growth, compute_ratios_and_charts
from tools.market.financials.domain.cells import category, keys_of
from tools.market.financials.domain.models import FINANCIALS_SCHEMA_VERSION, FinancialPeriodDTO, FinancialStatementsDTO
from tools.market.financials.domain.reporting_currency import in_same_currency, resolve_reporting_currency
from tools.market.financials.domain.validator import compute_coverage_metrics, validate_periods

_KINDS = ("income", "balance_sheet", "cash_flow")


def _add_growth(statements: tuple[list[FinancialPeriodDTO], ...], currencies: dict[str, str]) -> None:
    """คำนวณ YoY Growth % เปรียบเทียบกับปีก่อนหน้า (Q vs Q-4 หรือ FY vs FY-1)"""
    for kind, periods in zip(_KINDS, statements):
        by_key = {p.period_key: p for p in periods}
        for period in periods:
            name = "FY" if period.fiscal_quarter is None else f"Q{period.fiscal_quarter}"
            base = by_key.get(f"{period.fiscal_year - 1}-{name}")
            if base and not in_same_currency(currencies, period.period_end_date, base.period_end_date):
                base = None
            for key in keys_of(kind):
                cell = period.items.get(key)
                if cell and cell.value is not None:
                    before = base.items.get(key) if base else None
                    cell.yoy_growth_pct = calc_yoy_growth(cell.value, before.value if before else None)


def make_answer(ticker: str, provider_symbol: str, years: Periods, quarters: Periods, notes: Notes) -> FinancialStatementsDTO:
    annual, quarterly = years.newest(5), quarters.newest(12)
    _add_growth(annual, notes.currencies)
    _add_growth(quarterly, notes.currencies)

    _, core_years, expanded_years = validate_periods(*annual, is_quarter=False)
    _, core_quarters, expanded_quarters = validate_periods(*quarterly, is_quarter=True)
    core_warnings = sorted(set(core_years + core_quarters))
    expanded_warnings = sorted(set(expanded_years + expanded_quarters))

    annual_categories = [category(kind, periods) for kind, periods in zip(_KINDS, annual)]
    quarterly_categories = [category(kind, periods) for kind, periods in zip(_KINDS, quarterly)]
    core_pct, expanded_pct, missing, missing_expanded = compute_coverage_metrics(annual_categories + quarterly_categories)
    core_status = "complete" if core_pct >= 90.0 and not missing else "partial"
    expanded_status = "complete" if expanded_pct >= 85.0 and not missing_expanded else "partial"

    chart_annual, ratios_annual = compute_ratios_and_charts(*annual)
    chart_quarterly, ratios_quarterly = compute_ratios_and_charts(*quarterly)
    currency, currency_warnings = resolve_reporting_currency(notes.currencies, "USD")

    return FinancialStatementsDTO(
        schema_version=FINANCIALS_SCHEMA_VERSION,
        ticker=ticker.upper(),
        market="US",
        currency=currency,
        provider="edgartools",
        provider_symbol=provider_symbol.upper(),
        data_status="ok" if core_status == "complete" and not core_warnings else "partial",
        coverage_status=core_status,
        core_coverage_status=core_status,
        expanded_coverage_status=expanded_status,
        expanded_data_status=expanded_status,
        core_coverage_pct=core_pct,
        expanded_coverage_pct=expanded_pct,
        missing_required_items=missing,
        missing_expanded_items=missing_expanded,
        validation_warnings=core_warnings,
        expanded_validation_warnings=expanded_warnings,
        expanded_error_count=len(expanded_warnings),
        warnings=[*notes.warnings, *currency_warnings],
        annual=annual_categories,
        quarterly=quarterly_categories,
        summary_chart_annual=chart_annual,
        summary_chart_quarterly=chart_quarterly,
        ratios_annual=ratios_annual,
        ratios_quarterly=ratios_quarterly,
        synced_at=datetime.now(timezone.utc).isoformat(),
    )
