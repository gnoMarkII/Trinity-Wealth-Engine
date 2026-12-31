"""What one load passes from part to part: the filings, the company's press releases and the periods read so far."""
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from tools.market.financials.adapters.edgar_subclient import FiledStatements
from tools.market.financials.adapters.sec_8k_subclient import ExhibitCache, Sec8KSubclient
from tools.market.financials.domain.cells import StatementKind
from tools.market.financials.domain.fiscal_calendar import parse_period_date
from tools.market.financials.domain.models import FinancialPeriodDTO
from tools.market.financials.domain.normalizer import validate_sec_url
from tools.market.financials.domain.stock_splits import StockSplit


def end_of(filing: Any) -> str:
    return str(getattr(filing, "period_of_report", ""))[:10]


@dataclass(frozen=True)
class Filed:
    """The chosen reports, their statements in the same order, and what to say about each by its period end."""

    annual: list[Any]
    quarterly: list[Any]
    statements: list[FiledStatements]

    def of_the_years(self) -> list[tuple[Any, FiledStatements]]:
        return list(zip(self.annual, self.statements))

    def of_the_quarters(self) -> list[tuple[Any, FiledStatements]]:
        return list(zip(self.quarterly, self.statements[len(self.annual):]))

    def sources(self) -> dict[str, tuple[Optional[str], str]]:
        """(address, form) by period end. A quarterly report wins over an annual one of the same day."""
        return {
            end: (
                validate_sec_url(getattr(f, "url", None) or getattr(f, "filing_url", None)),
                str(getattr(f, "form", "") or getattr(f, "form_type", "")),
            )
            for f in self.annual + self.quarterly
            if (end := end_of(f))
        }

    def year_ends(self) -> list[date]:
        return [
            end for f in self.annual if (end := parse_period_date(getattr(f, "period_of_report", ""))) is not None
        ]


@dataclass(frozen=True)
class Releases:
    """The company's earnings releases, each downloaded and parsed once."""

    client: Sec8KSubclient
    filings: list[Any]
    exhibits: ExhibitCache = field(default_factory=dict)

    def free_cash_flow(
        self, period_end: str, operating: Optional[float], calculated: Optional[float], continuing: Optional[float],
    ) -> tuple:
        return self.client.extract_fcf_reconciliation(
            self.filings, period_end, operating, calculated, exhibits=self.exhibits, continuing_cash_flow=continuing,
        )

    def fourth_quarter_eps(self, year: int, period_end: str) -> tuple:
        return self.client.extract_q4_eps(self.filings, year, period_end, exhibits=self.exhibits)


@dataclass(frozen=True)
class Notes:
    """Filled while the reports are read."""

    splits: list[StockSplit]
    sources: dict[str, tuple[Optional[str], str]]
    warnings: list[str] = field(default_factory=list)
    currencies: dict[str, str] = field(default_factory=dict)  # by period end
    # Operating cash flow of continuing operations since the start of the year, by (year, quarter); 4 is the full year
    continuing_to_date: dict[tuple[int, int], Optional[float]] = field(default_factory=dict)

    def continuing_in_quarter(self, year: int, quarter: int) -> Optional[float]:
        to_date = self.continuing_to_date.get((year, quarter))
        if quarter == 1 or to_date is None:
            return to_date
        before = self.continuing_to_date.get((year, quarter - 1))
        return None if before is None else round(to_date - before, 2)


@dataclass(frozen=True)
class Periods:
    """The three statements by period key, either of the years or of the quarters."""

    income: dict[str, FinancialPeriodDTO] = field(default_factory=dict)
    balance_sheet: dict[str, FinancialPeriodDTO] = field(default_factory=dict)
    cash_flow: dict[str, FinancialPeriodDTO] = field(default_factory=dict)

    def newest(self, count: int) -> tuple[list[FinancialPeriodDTO], list[FinancialPeriodDTO], list[FinancialPeriodDTO]]:
        keys = sorted(self.income, reverse=True)[:count]
        return (
            [self.income[k] for k in keys],
            [self.balance_sheet[k] for k in keys if k in self.balance_sheet],
            [self.cash_flow[k] for k in keys if k in self.cash_flow],
        )


def empty_period(
    kind: StatementKind, year: int, quarter: Optional[int], end: str, form: str, url: Optional[str], is_derived: bool = False,
) -> FinancialPeriodDTO:
    is_instant = kind == "balance_sheet"
    return FinancialPeriodDTO(
        period_key=f"{year}-FY" if quarter is None else f"{year}-Q{quarter}",
        fiscal_year=year,
        fiscal_quarter=quarter,
        period_end_date=end,
        period_kind="instant" if is_instant else "duration",
        duration_days=None if is_instant else 365 if quarter is None else 91,
        form_type=form,
        filing_url=url,
        is_derived=is_derived,
    )
