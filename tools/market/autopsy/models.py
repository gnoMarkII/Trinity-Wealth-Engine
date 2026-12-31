"""What the accounts of a company over the last years look like, and the answer that carries them."""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, model_validator

from tools.market.asset_resolver import ResolvedAsset


class FinancialAutopsyPeriod(BaseModel):
    fiscal_period_end: str
    free_cash_flow: Optional[float] = None
    operating_cash_flow: Optional[float] = None
    capital_expenditure: Optional[float] = None
    depreciation: Optional[float] = None
    total_debt: Optional[float] = None
    total_debt_with_leases: Optional[float] = None  # newest year only: the table leaves leases out for some companies
    total_revenue: Optional[float] = None
    net_income: Optional[float] = None
    dividends_paid: Optional[float] = None
    payout_ratio_pct: Optional[float] = None
    ebit: Optional[float] = None
    operating_income: Optional[float] = None
    operating_income_is_filed: bool = False  # False: the company reports none, or the source does not say
    operating_income_before_special_items: Optional[float] = None  # without lawsuits, restructuring and the like
    interest_expense: Optional[float] = None
    tax_expense: Optional[float] = None
    income_before_tax: Optional[float] = None
    # Additive fields for Piotroski 9 Criteria & Quality of Earnings
    gross_profit: Optional[float] = None
    research_and_development: Optional[float] = None
    selling_general_admin: Optional[float] = None
    total_assets: Optional[float] = None
    current_assets: Optional[float] = None
    current_liabilities: Optional[float] = None
    long_term_debt: Optional[float] = None
    stockholders_equity: Optional[float] = None
    cash_and_equivalents: Optional[float] = None  # cash + short-term investments (Damodaran invested-capital convention)
    inventory: Optional[float] = None
    minority_interest: Optional[float] = None  # book value of non-controlling interests (claim on consolidated cash flow)
    goodwill: Optional[float] = None  # acquisition premium; excluded from capital that organic growth must earn on
    other_intangible_assets: Optional[float] = None  # acquired intangibles net of amortisation (balance sheet)
    stock_based_compensation: Optional[float] = None  # non-cash in OCF, so reported FCF is before this expense
    amortization_of_intangibles: Optional[float] = None  # acquired-intangible amortisation inside EBIT
    acquisitions: Optional[float] = None  # cash paid for businesses (positive number); not in capex
    shares_outstanding: Optional[float] = None
    source_tier: Optional[Literal["filing_authoritative", "primary_best_effort", "fallback", "unknown"]] = None
    period_type: Optional[Literal["annual", "quarterly", "ttm", "unknown"]] = None
    source: Literal["yahoo", "sec"] = "yahoo"


class OneOffGainItem(BaseModel):
    """A gain such as from the sale of a business, in the operating profit of the last four quarters."""

    reported: float
    taken_out: Optional[float] = None  # None: how much of it is in the operating profit cannot be told
    period_end: str
    filed_on: str
    report: str


class FinancialAutopsySnapshot(BaseModel):
    ticker: str
    provider_symbol: str
    market: Literal["TH", "US"]
    currency: str  # the share trades in this: market_cap only
    statement_currency: Optional[str] = None  # every figure of the periods; None when it could not be confirmed
    unit: str = "raw"
    source: str = "Yahoo Finance (yfinance)"
    source_tier: Optional[Literal["filing_authoritative", "primary_best_effort", "fallback", "unknown"]] = None
    retrieval_timestamp: str
    data_ids: Dict[str, str] = {}  # the kept answers that this was made from; those of the SEC say so
    filed_on: Optional[str] = None  # the day of the report, where the last four quarters are from the SEC
    one_off_gain: Optional[OneOffGainItem] = None  # in the currency of the accounts
    common_equity: Optional[float] = None  # by the newest balance sheet, without perpetual bonds that count as equity
    common_equity_day: Optional[str] = None
    common_return_pct: Optional[float] = None  # of the last four quarters on that equity
    common_return_average_pct: Optional[float] = None  # of the last three business years
    old_parts: Dict[str, str] = {}  # those of an earlier day, because nothing newer could be fetched, with that day
    may_judge_price: bool = True  # False when they are too old to say whether the stock is cheap
    periods: List[FinancialAutopsyPeriod]
    ttm_period: Optional[FinancialAutopsyPeriod] = None
    current_pe: Optional[float] = None
    forward_pe: Optional[float] = None
    market_cap: Optional[float] = None
    health_summary: Optional[str] = None
    # Latest k quarters vs the same k quarters a year earlier (k = 2-4): fresher than annual YoY.
    trailing_quarters_growth: Optional[Dict[str, Any]] = None

    def _statement_amount(self, value: Optional[float]) -> str:
        return "N/A" if value is None else f"{value:,.2f} {self.statement_currency or 'reported currency'}"

    @property
    def market_cap_formatted(self) -> str:
        if self.market_cap is None:
            return "N/A"
        return f"{self.market_cap:,.2f} {self.currency}"

    @property
    def fcf_formatted(self) -> str:
        return self._statement_amount(self.periods[0].free_cash_flow if self.periods else None)

    @property
    def total_debt_formatted(self) -> str:
        return self._statement_amount(self.periods[0].total_debt if self.periods else None)

    @property
    def revenue_formatted(self) -> str:
        return self._statement_amount(self.periods[0].total_revenue if self.periods else None)

    @property
    def net_income_formatted(self) -> str:
        return self._statement_amount(self.periods[0].net_income if self.periods else None)


class FinancialAutopsyFetchResult(BaseModel):
    asset: ResolvedAsset
    status: Literal["success", "unavailable", "error"]
    snapshot: Optional[FinancialAutopsySnapshot] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    @property
    def availability_block(self) -> bool:
        return self.status != "success"

    @model_validator(mode="after")
    def validate_state(self):
        if self.status == "success" and self.snapshot is None:
            raise ValueError("Successful result requires snapshot")
        if self.status != "success" and self.snapshot is not None:
            raise ValueError("Failed result must not contain snapshot")
        if self.status == "error" and not self.error_message:
            raise ValueError("Error result requires error_message")
        return self
