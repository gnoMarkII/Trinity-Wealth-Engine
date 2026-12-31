"""Thai & Fallback Market Financial Statements Provider using yfinance."""
import logging
from datetime import date, datetime, timezone
from typing import Any, Callable, Literal, Optional

import pandas as pd
import yfinance as yf

from tools.market.company_facts_source import with_operating_income_as_filed, with_total_revenue
from tools.market.financials.domain.calculations import (
    calc_yoy_growth,
    compute_ratios_and_charts,
    finite_or_none,
)
from tools.market.financials.domain.cells import (
    FREE_CASH_FLOW_KEYS,
    StatementKind,
    as_reported,
    category,
    keys_of,
    not_there,
    value_of,
)
from tools.market.financials.domain.constants import YFINANCE_CONCEPT_MAP
from tools.market.financials.domain.fiscal_calendar import (
    fiscal_year_of,
    parse_period_date,
    resolve_fiscal_period,
)
from tools.market.financials.domain.models import (
    FINANCIALS_SCHEMA_VERSION,
    FinancialCellDTO,
    FinancialPeriodDTO,
    FinancialStatementsDTO,
)
from tools.market.financials.domain.reporting_currency import in_same_currency, resolve_reporting_currency
from tools.market.financials.domain.validator import compute_coverage_metrics
from tools.market.financials.ports.provider_port import FinancialStatementProviderPort

log = logging.getLogger(__name__)


def name_period(end_date: str, is_quarter: bool, year_ends: list[date]) -> Optional[tuple[str, int, Optional[int]]]:
    """Return (period key, fiscal year, quarter) of a statement column, or None when it is not a date."""
    end = parse_period_date(end_date)
    if end is None:
        return None
    if not is_quarter:
        year = fiscal_year_of(end)
        return f"{year}-FY", year, None
    # Without annual statements the year is assumed to end in December.
    resolved = resolve_fiscal_period(end, year_ends or [date(end.year, 12, 31)])
    return (f"{resolved[0]}-Q{resolved[1]}", *resolved) if resolved else None


def extract_cell_from_yf_df(df: pd.DataFrame, canonical_key: str, col_name: Any) -> tuple[Optional[float], Optional[str]]:
    """ดึงค่าจาก DataFrame ของ yfinance โดยแมป Concept Name"""
    synonyms = YFINANCE_CONCEPT_MAP.get(canonical_key, [])
    for syn in synonyms:
        if syn in df.index:
            row = df.loc[syn]
            val = row[col_name] if col_name in df.columns else None
            f_val = finite_or_none(val)
            if f_val is not None:
                return f_val, syn
    return None, None


# Yahoo's oldest year often holds a line or two; without these it is not a year of accounts.
_YEAR_MARKERS = {
    "income": ("revenue", "net_income"), "balance_sheet": ("total_assets",), "cash_flow": ("operating_cash_flow",),
}
OlderYearSource = Callable[
    [str, dict[str, FinancialPeriodDTO], dict[str, str]], dict[str, dict[str, FinancialCellDTO]]
]

EpsSource = Callable[[str, dict[str, float]], dict[str, dict[str, FinancialCellDTO]]]


def _has_accounts(kind: str, period: FinancialPeriodDTO) -> bool:
    return any(period.items.get(key, FinancialCellDTO()).value is not None for key in _YEAR_MARKERS[kind])


def _set_free_cash_flow(period: FinancialPeriodDTO) -> None:
    ocf = period.items.get("operating_cash_flow", FinancialCellDTO()).value
    capex = period.items.get("capital_expenditure", FinancialCellDTO()).value
    if ocf is None or capex is None:
        return
    for key in ("calculated_free_cash_flow", "free_cash_flow"):
        period.items[key] = FinancialCellDTO(
            value=round(ocf - abs(capex), 2),
            source_type="derived",
            derivation="Operating Cash Flow - |CapEx|",
            is_derived=True,
        )


def complete_oldest_year(
    ticker: str, by_kind: dict[str, list[FinancialPeriodDTO]], source: Optional[OlderYearSource]
) -> None:
    """Fill the nearly empty oldest year from `source`, and drop it where that is not possible."""
    empty = {
        kind: periods for kind, periods in by_kind.items() if len(periods) > 1 and not _has_accounts(kind, periods[-1])
    }
    if not empty:
        return
    known = {kind: periods[-2] for kind, periods in empty.items()}
    ends = {kind: periods[-1].period_end_date for kind, periods in empty.items()}
    cells = source(ticker, known, ends) if source else {}
    for kind, periods in empty.items():
        for key, cell in cells.get(kind, {}).items():
            if periods[-1].items.get(key, FinancialCellDTO()).source_type != "reported":
                periods[-1].items[key] = cell
        if kind == "cash_flow":
            _set_free_cash_flow(periods[-1])
        if not _has_accounts(kind, periods[-1]):
            periods.pop()


_KINDS: tuple[StatementKind, ...] = ("income", "balance_sheet", "cash_flow")
_NOT_AT_YAHOO = "Not available via yfinance"
ByKind = dict[StatementKind, list[FinancialPeriodDTO]]


def _equity_without_minorities(period: FinancialPeriodDTO) -> None:
    """Yahoo gives no line where a company has no non-controlling interests."""
    if value_of(period, "noncontrolling_interests") is not None:
        return
    period.items["noncontrolling_interests"] = FinancialCellDTO(
        value=0.0,
        source_type="not_applicable",
        derivation="No Non-controlling Interests disclosed",
        is_derived=False,
    )
    own = value_of(period, "stockholders_equity")
    if value_of(period, "total_equity") is None and own is not None:
        period.items["total_equity"] = FinancialCellDTO(
            value=own,
            source_type="derived",
            derivation="Total Equity = Stockholders' Equity",
            is_derived=True,
        )


def _read_period(kind: StatementKind, table: pd.DataFrame, column: Any, named: tuple[str, int, Optional[int]]) -> FinancialPeriodDTO:
    key, year, quarter = named
    is_instant = kind == "balance_sheet"
    period = FinancialPeriodDTO(
        period_key=key,
        fiscal_year=year,
        fiscal_quarter=quarter,
        period_end_date=str(column)[:10],
        period_kind="instant" if is_instant else "duration",
        duration_days=None if is_instant else 365 if quarter is None else 91,
        form_type="yfinance",
        is_derived=False,
    )
    for name in keys_of(kind):
        if name not in FREE_CASH_FLOW_KEYS:
            period.items[name] = as_reported(*extract_cell_from_yf_df(table, name, column))
    if kind == "balance_sheet":
        _equity_without_minorities(period)
    if kind == "cash_flow":
        _set_free_cash_flow(period)
        period.items["reported_free_cash_flow"] = not_there(reason=_NOT_AT_YAHOO)
        period.items["free_cash_flow_adjustments"] = not_there(reason=_NOT_AT_YAHOO)
    return period


def _read_periods(kind: StatementKind, table: Optional[pd.DataFrame], is_quarter: bool, year_ends: list[date]) -> list[FinancialPeriodDTO]:
    """The newest first."""
    if table is None or table.empty:
        return []
    periods = [
        _read_period(kind, table, column, named)
        for column in table.columns
        if (named := name_period(str(column)[:10], is_quarter, year_ends)) is not None
    ]
    return sorted(periods, key=lambda p: p.period_end_date, reverse=True)


def _add_growth(statements: ByKind, periods_a_year: int, currencies: dict[str, str]) -> None:
    for periods in statements.values():
        for period, base in zip(periods, periods[periods_a_year:]):
            if in_same_currency(currencies, period.period_end_date, base.period_end_date):
                for key, cell in period.items.items():
                    cell.yoy_growth_pct = calc_yoy_growth(cell.value, value_of(base, key))


class ThaiSetFinancialProvider(FinancialStatementProviderPort):
    """Provider สำหรับดึงงบการเงินตลาดไทย (TH) หรือ Fallback ผ่าน yfinance"""

    def __init__(
        self,
        market: Literal["US", "TH"] = "TH",
        ticker_factory: Optional[Callable[[str], Any]] = None,
        currency_source: Optional[Callable[[str], Optional[dict[str, str]]]] = None,
        older_year_source: Optional[OlderYearSource] = None,
        eps_source: Optional[EpsSource] = None,
    ):
        self._eps_source = eps_source
        self._older_year_source = older_year_source
        self._market = market
        self._currency_source = currency_source
        self._ticker_factory = ticker_factory or (lambda s: yf.Ticker(s))

    def fetch_statements(self, ticker: str, provider_symbol: str) -> Optional[FinancialStatementsDTO]:
        try:
            return self._fetch(ticker, provider_symbol)
        except Exception as e:
            log.warning("yfinance fetch error for %s: %s", provider_symbol, e)
            return None

    def _fetch(self, ticker: str, provider_symbol: str) -> Optional[FinancialStatementsDTO]:
        source = self._ticker_factory(provider_symbol)
        quarterly_tables = dict(zip(_KINDS, (
            with_total_revenue(getattr(source, "quarterly_income_stmt", None)),
            getattr(source, "quarterly_balance_sheet", None),
            getattr(source, "quarterly_cashflow", None),
        )))
        annual_tables = dict(zip(_KINDS, (
            with_total_revenue(getattr(source, "income_stmt", None)),
            getattr(source, "balance_sheet", None),
            getattr(source, "cashflow", None),
        )))
        if all(tables["income"] is None or tables["income"].empty for tables in (quarterly_tables, annual_tables)):
            log.warning("yfinance returned empty financials for %s", provider_symbol)
            return None
        if self._market == "US":
            for tables in (quarterly_tables, annual_tables):
                tables["income"] = with_operating_income_as_filed(tables["income"])

        any_annual = next((table for table in annual_tables.values() if table is not None and not table.empty), None)
        columns = any_annual.columns if any_annual is not None else []
        year_ends = [end for column in columns if (end := parse_period_date(column)) is not None]
        currencies = (self._currency_source(provider_symbol) if self._currency_source else None) or {}

        quarterly = {kind: _read_periods(kind, table, True, year_ends) for kind, table in quarterly_tables.items()}
        annual = {kind: _read_periods(kind, table, False, year_ends) for kind, table in annual_tables.items()}
        complete_oldest_year(ticker, annual, self._older_year_source)
        self._add_missing_eps(ticker, annual["income"])
        _add_growth(quarterly, 4, currencies)
        _add_growth(annual, 1, currencies)
        return self._make_answer(ticker, provider_symbol, annual, quarterly, currencies)

    def _add_missing_eps(self, ticker: str, years: list[FinancialPeriodDTO]) -> None:
        if not self._eps_source or any(p.items["eps_diluted"].value for p in years):
            return
        incomes = {p.period_end_date: v for p in years if (v := p.items["net_income"].value) is not None}
        eps = self._eps_source(ticker, incomes) if incomes else {}
        for period in years:
            period.items.update(eps.get(period.period_end_date, {}))

    def _make_answer(
        self, ticker: str, provider_symbol: str, annual: ByKind, quarterly: ByKind, currencies: dict[str, str],
    ) -> FinancialStatementsDTO:
        currency, warnings = resolve_reporting_currency(currencies, "THB" if self._market == "TH" else "USD")
        annual_categories = [category(kind, periods) for kind, periods in annual.items()]
        quarterly_categories = [category(kind, periods) for kind, periods in quarterly.items()]
        core_pct, expanded_pct, missing, missing_expanded = compute_coverage_metrics(annual_categories + quarterly_categories)
        core_status = "complete" if core_pct >= 85.0 else "partial"
        expanded_status = "complete" if expanded_pct >= 70.0 else "partial"
        chart_annual, ratios_annual = compute_ratios_and_charts(*annual.values())
        chart_quarterly, ratios_quarterly = compute_ratios_and_charts(*quarterly.values())
        return FinancialStatementsDTO(
            schema_version=FINANCIALS_SCHEMA_VERSION,
            ticker=ticker.upper(),
            market=self._market,
            currency=currency,
            provider="yfinance",
            provider_symbol=provider_symbol.upper(),
            data_status="ok" if core_status == "complete" else "partial",
            coverage_status=core_status,
            core_coverage_status=core_status,
            expanded_coverage_status=expanded_status,
            expanded_data_status=expanded_status,
            core_coverage_pct=core_pct,
            expanded_coverage_pct=expanded_pct,
            missing_required_items=missing,
            missing_expanded_items=missing_expanded,
            validation_warnings=[],
            expanded_validation_warnings=[],
            expanded_error_count=0,
            warnings=warnings,
            annual=annual_categories,
            quarterly=quarterly_categories,
            summary_chart_annual=chart_annual,
            summary_chart_quarterly=chart_quarterly,
            ratios_annual=ratios_annual,
            ratios_quarterly=ratios_quarterly,
            synced_at=datetime.now(timezone.utc).isoformat(),
        )
