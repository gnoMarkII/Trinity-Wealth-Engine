"""Portfolio, Positions, Transactions, and Goals API Schemas."""
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import date
from decimal import Decimal

from tools.portfolio.domain.trade_rows import with_lowercase_copies


class CoopDividendYearDTO(BaseModel):
    year_end: str
    rate_percent: float
    pay_date: str


class CoopDividendYearRequestDTO(BaseModel):
    """The dividend rate of one accounting year of cooperative shares."""

    rate_percent: float = Field(gt=0, le=100)
    pay_date: date


class DividendRoundDTO(BaseModel):
    symbol: str
    ex_date: str
    pay_date: Optional[str] = None
    dps: float
    currency: str
    units_held: float
    status: Literal["received", "upcoming"] = "received"
    gross_native: float = 0.0
    net_native: float = 0.0
    gross_thb: float = 0.0
    tax_rate: float = 0.0
    net_thb: float = 0.0
    fx_rate: float = 1.0
    fx_source: Optional[Literal["native", "historical", "live", "portfolio_current"]] = None
    origin: Optional[Literal["synced", "recorded"]] = None
    income_id: Optional[str] = None
    coop_year: Optional[CoopDividendYearDTO] = None  # its amounts are an estimate while "upcoming"


class PvdHoldingValuationDTO(BaseModel):
    payload_version: int = 1
    fund_code: str
    sub_fund_code: str
    units: Decimal
    statement_nav: Decimal
    statement_market_value: Decimal
    reconciliation_adjustment: Decimal = Decimal("0.00")
    cost_basis: Decimal
    as_of_date: date
    statement_fingerprint: str
    archive_id: str


class PvdStatementMetadataDTO(BaseModel):
    payload_version: int = 1
    fund_code: str
    masked_member_id: str = ""
    as_of_date: date
    period_start: Optional[date] = None
    period_end: Optional[date] = None
    total_contribution: Decimal
    total_nav: Decimal
    member_principal: Decimal
    member_benefit: Decimal
    employer_principal: Decimal
    employer_benefit: Decimal
    employer_vesting_percent: Decimal
    member_vested_amount: Decimal
    employer_vested_amount: Decimal
    source_pdf_sha256: str
    semantic_fingerprint: str
    archive_id: str
    reconciliation_adjustment: Decimal = Decimal("0.00")


class ActualHoldingDTO(BaseModel):
    """12-Column Holding schema matching Frontend Holdings Table & Backend Holding Model"""
    symbol: str
    asset_type: str
    units: float
    status: str = "active"
    archived_at: Optional[str] = None
    bucket_id: Optional[str] = None
    avg_cost_usd: Optional[float] = None
    avg_cost_thb: Optional[float] = None
    current_price_usd: Optional[float] = None
    current_price_thb: Optional[float] = None
    fx_rate: Optional[float] = None
    cost_basis_thb: Optional[float] = None
    cost_basis_source: Optional[Literal["CURRENT_FX"]] = None
    market_value_thb: float = 0.0
    unrealized_pnl_percent: Optional[float] = None
    valuation_status: Optional[Literal["MISSING_PRICE"]] = None
    unrealized_pnl_value: Optional[float] = None
    market_cap_tier: Optional[str] = None  # 'Mega', 'Large', 'Mid', 'Small', 'N/A'
    yield_on_cost: Optional[float] = None
    company_name: Optional[str] = None
    pe_ratio: Optional[float] = None
    eps: Optional[float] = None
    payout_ratio: Optional[float] = None
    market_cap_value: Optional[float] = None
    dividend_per_share: Optional[float] = None
    dividend_yield: Optional[float] = None
    accumulated_dividend_thb: Optional[float] = None
    accumulated_dividend_native: Optional[float] = None
    upcoming_dividend_thb: Optional[float] = None
    upcoming_dividend_native: Optional[float] = None
    dividend_rounds: list[DividendRoundDTO] = Field(default_factory=list)
    dividend_source: Optional[Literal["synced", "manual"]] = None
    dividend_withholding_rate: Optional[float] = None
    market: Optional[Literal["TH", "US"]] = None
    fundamentals_updated_at: Optional[float] = None
    price_as_of: Optional[str] = None  # day (Bangkok) the current price is from
    pvd_valuation: Optional[PvdHoldingValuationDTO] = None


class ActualSummaryDTO(BaseModel):
    total_value_thb: float = 0.0
    total_cost_basis_thb: float = 0.0
    total_unrealized_profit: float = 0.0
    total_realized_profit_ytd: float = 0.0
    passive_income_ytd: float = 0.0
    total_accumulated_dividend: float = 0.0
    missing_price_symbols: list[str] = Field(default_factory=list)


class AllocationTargetDTO(BaseModel):
    bucket_id: str
    name: str
    target_percent: float = Field(ge=0, le=100)
    color: Optional[str] = None


class EditIncomeRequestDTO(BaseModel):
    """Correct a recorded income; omitted fields keep their value."""

    amount_thb: Optional[float] = Field(default=None, gt=0)
    date: Optional[str] = None
    notes: Optional[str] = None


class ConfirmDividendRequestDTO(BaseModel):
    """A dividend past its pay date has arrived; ``amount`` is in the currency it was paid in."""

    symbol: str
    ex_date: str
    amount: Optional[float] = Field(default=None, gt=0)
    already_in_cash: bool = False


class IncomeRecordDTO(BaseModel):
    income_id: str
    income_type: Literal["Dividend", "Interest", "Rental", "Other"]
    amount_thb: float
    date: str
    source_symbol: Optional[str] = None
    notes: str = ""
    recorded_at: Optional[str] = None
    cash_currency: Optional[Literal["THB", "USD"]] = None
    cash_amount: Optional[float] = None


class ActualPortfolioStateDTO(BaseModel):
    name: Optional[str] = None
    last_updated: Optional[str] = None
    fx_rates: dict[str, float] = {}
    summary: ActualSummaryDTO
    allocation_targets: list[AllocationTargetDTO] = []
    holdings: list[ActualHoldingDTO] = []
    income_records: list[IncomeRecordDTO] = []
    # Dividends of shares since sold in full; part of the dividend totals in summary.
    closed_dividend_rounds: list[DividendRoundDTO] = []
    price_refresh_info: Optional[dict[str, str]] = None
    allocation_policy: Optional[dict[str, Any]] = None
    allocation_plan_origin: Optional[dict[str, Any]] = None
    pvd_statements: list[PvdStatementMetadataDTO] = []
    pvd_import_epoch: Optional[str] = None



class BucketAllocationSummaryDTO(BaseModel):
    bucket_id: str
    name: str
    target_percent: float
    actual_value_thb: float
    actual_percent: float
    variance: float
    color: Optional[str] = None


class BucketAllocationResponseDTO(BaseModel):
    warning: Optional[str] = None
    summaries: list[BucketAllocationSummaryDTO] = []


class ActualWatchlistItemDTO(BaseModel):
    symbol: str
    asset_type: str
    target_price: Optional[float] = None
    added_date: str
    notes: Optional[str] = None
    suggested_bucket_id: Optional[str] = None
    applied_bucket_name: Optional[str] = None
    target_price_basis: Optional[str] = None
    target_currency: Optional[str] = None
    evaluation_ref: Optional[str] = None
    source_refs: Optional[list[str]] = None


class ActualWatchlistStateDTO(BaseModel):
    last_updated: Optional[str] = None
    items: list[ActualWatchlistItemDTO] = []


class PortfolioMetaDTO(BaseModel):
    id: str
    name: str
    is_default: bool = False
    created_at: Optional[str] = None


class CreatePortfolioRequestDTO(BaseModel):
    name: str
    portfolio_id: Optional[str] = None


class RenamePortfolioRequestDTO(BaseModel):
    name: str



class ActualGoalItemDTO(BaseModel):
    name: str
    target_amount_thb: float
    goal_type: str  # 'nav_target', 'cash_target', 'passive_income_ytd', 'bucket_target'
    current_amount_thb: float = 0.0
    progress_pct: float = 0.0
    deadline: Optional[str] = None
    deadline_days_left: Optional[int] = None
    notes: Optional[str] = None
    portfolio_id: Optional[str] = "default"
    bucket_id: Optional[str] = None
    priority_tier: Optional[Literal["needs", "wants", "wishes"]] = "wants"
    flexibility: Optional[Literal["none", "timeline_flexible", "amount_flexible", "fully_flexible"]] = "none"
    monthly_savings_thb: float = 0.0
    required_return_pct: Optional[float] = None
    tension_level: Optional[Literal["BALANCED", "MODERATE_TENSION", "CRITICAL_TENSION", "INSUFFICIENT_DATA"]] = "BALANCED"
    adjustment_levers: Optional[dict[str, Any]] = None




class ActualGoalsResponseDTO(BaseModel):
    n_goals: int
    goals: list[ActualGoalItemDTO] = []
    generated_at: Optional[str] = None


class PerformanceSnapshotDTO(BaseModel):
    Date: str
    Total_NAV: float
    Total_Cost: float
    Unrealized_PnL: float
    Cash_Balance: float
    realized_pnl_ytd: Optional[float] = None
    passive_income_ytd: Optional[float] = None
    Total_NAV_THB: Optional[float] = None
    Accrued_Dividend_Receivable_THB: Optional[float] = None
    Economic_NAV_THB: Optional[float] = None
    Realized_PnL_Total: Optional[float] = None
    Asset_Class_Values_THB: Optional[dict[str, float]] = None
    coverage_warning: Optional[str] = None

    @model_validator(mode="after")
    def check_coverage(self) -> "PerformanceSnapshotDTO":
        if self.Asset_Class_Values_THB is not None:
            bd_sum = sum(self.Asset_Class_Values_THB.values())
            if abs(bd_sum - self.Total_NAV) > 1.0:
                self.coverage_warning = f"Asset class breakdown sum ({bd_sum:,.2f} THB) differs from NAV ({self.Total_NAV:,.2f} THB)"
        return self


class PeriodPointDTO(BaseModel):
    """Returns in percent and profit in THB since the start of the period, and the value of the day."""

    day: str
    portfolio_pct: float
    index_pct: float
    held_pct: Optional[float] = None
    profit: float
    value: float  # with the cash known that day


class MonthReturnDTO(BaseModel):
    month: str
    portfolio_pct: float
    index_pct: float


class AssetProfitDTO(BaseModel):
    symbol: str
    profit: float


class BuyResultDTO(BaseModel):
    """One purchase in THB: what its units were sold for, or are worth on the latest day."""

    symbol: str
    day: str
    paid: float
    profit: float
    pct: float
    held: bool


class TradedAssetDTO(BaseModel):
    """An asset held or traded in the period."""

    symbol: str
    buys: int
    sells: int
    bought: float
    sold: float
    days_held: int  # since its first purchase up to the end of the period
    held: bool


class TradingSummaryDTO(BaseModel):
    buys: int
    sells: int
    bought: float
    sold: float
    sold_after_days: Optional[int] = None  # average, by the money paid; not given without a sale
    sold_after_min: Optional[int] = None
    sold_after_max: Optional[int] = None
    best_buys: list[BuyResultDTO]
    worst_buys: list[BuyResultDTO]
    assets: list[TradedAssetDTO]


class SymbolAmountDTO(BaseModel):
    symbol: str
    amount: float


class MoneyMovesDTO(BaseModel):
    """Dividends by pay date and money paid in or taken out, in THB; not part of any return."""

    dividends: float
    dividends_waiting: float
    dividends_by_symbol: list[SymbolAmountDTO]
    deposited: Optional[float] = None  # not given when none was ever recorded
    withdrawn: Optional[float] = None


class PeriodResultDTO(BaseModel):
    """One period in THB, without cash and dividends."""

    measured_from: str
    last_day: str
    start_value: float
    net_bought: float
    profit: float
    end_value: float
    realized: float
    unrealized_change: float
    portfolio_pct: float
    index_pct: float  # in THB: the two below together
    index_usd_pct: float
    usd_thb_pct: float
    held_pct: Optional[float] = None  # the assets of the start left alone
    index_profit: Optional[float] = None  # the same money put into the index on the same days
    assets: list[AssetProfitDTO]
    estimated_trades: list[str]
    points: list[PeriodPointDTO]
    months: list[MonthReturnDTO]
    trading: TradingSummaryDTO
    money: MoneyMovesDTO


class YearResultDTO(PeriodResultDTO):
    year: int


class YearlyProblemDTO(BaseModel):
    reason: Literal["no_trades", "statement", "holdings", "prices", "split", "totals", "failed"]
    symbols: list[str] = []


class LateNavDTO(BaseModel):
    """A fund that counts at the NAV of an earlier day, because there is none for the last day."""

    symbol: str
    day: str


class YearlyReportDTO(BaseModel):
    refreshing: bool
    problem: Optional[YearlyProblemDTO] = None  # why there are no years, or why they are not up to date
    built_at: Optional[str] = None  # Bangkok time the prices were read
    late_navs: list[LateNavDTO] = []  # in every period that ends on the latest day
    not_counted: list[str] = []  # cooperative shares: they have no market price to measure
    cash_from: Optional[str] = None  # first day with cash on record; the values before it are without
    recent: Optional[PeriodResultDTO] = None  # the last 30 days
    years: list[YearResultDTO]  # latest first
    since_start: Optional[PeriodResultDTO] = None  # from the first trade; not given when it is the only year


class JournalEntryDTO(BaseModel):
    timestamp: str
    content: str


class UpsertAllocationTargetsRequestDTO(BaseModel):
    targets: list[AllocationTargetDTO] = []


class AssignBucketRequestDTO(BaseModel):
    bucket_id: Optional[str] = None


class BatchAssignBucketRequestDTO(BaseModel):
    symbols: list[str] = []
    bucket_id: Optional[str] = None


class HoldingBucketAssignmentItemDTO(BaseModel):
    symbol: str
    bucket_id: Optional[str] = None


class BatchReassignHoldingsRequestDTO(BaseModel):
    assignments: list[HoldingBucketAssignmentItemDTO] = []


class HoldingBucketRecommendationItemDTO(BaseModel):
    symbol: str
    asset_type: str
    current_bucket_id: Optional[str] = None
    recommended_bucket_id: Optional[str] = None
    is_changed: bool
    reason: str
    is_evaluated: bool = True
    weight_percent: float = 0.0


class HoldingsBucketRecommendationResponseDTO(BaseModel):
    recommendations: list[HoldingBucketRecommendationItemDTO] = []
    summary: str = ""
    total_unassigned: int = 0
    total_mismatched: int = 0


class BatchRemoveHoldingsRequestDTO(BaseModel):
    symbols: list[str] = []


class TradeRequestDTO(BaseModel):
    symbol: str
    asset_type: str
    action: Literal["buy", "sell"]
    units: float
    price: float
    currency: Literal["THB", "USD"] = "THB"
    exchange_rate: Optional[float] = None
    date: Optional[str] = None
    notes: str = ""
    bucket_id: Optional[str] = None
    # Cooperative shares paid from a salary or held from before: cash stays, the amount is recorded as a deposit
    paid_outside_cash: bool = False


class TransactionItemDTO(BaseModel):
    transaction_id: str
    timestamp: str
    symbol: str
    action: str
    units: float
    price: float
    currency: str
    fx_rate: Optional[float] = None
    cost_thb: float = 0.0
    realized_pnl_thb: Optional[float] = None
    # Currency part of realized_pnl_thb for USD sells (buy-date vs sell-date FX).
    realized_fx_pnl_thb: Optional[float] = None
    notes: str = ""
    gross_amount: Optional[str] = None
    commission: Optional[str] = None
    vat: Optional[str] = None
    other_fees: Optional[str] = None
    net_amount: Optional[str] = None
    fee_currency: Optional[str] = None
    confirmation_no: Optional[str] = None
    settlement_date: Optional[str] = None
    source: Optional[str] = None
    fingerprint: Optional[str] = None
    cash_adjusted: Optional[str] = None
    related_transaction_id: Optional[str] = None
    asset_type: Optional[str] = None
    bucket_id: Optional[str] = None
    pvd_metadata_json: Optional[str] = None
    reconciliation_adjustment: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return with_lowercase_copies(data)
        return data

    @field_validator("action", mode="before")
    @classmethod
    def _coerce_action(cls, v):
        if isinstance(v, str):
            return v.upper()
        return v

    @field_validator("fx_rate", "realized_pnl_thb", "realized_fx_pnl_thb", mode="before")
    @classmethod
    def _coerce_opt_float(cls, v):
        if v is None or v == "":
            return None
        if isinstance(v, str) and v.startswith("'"):
            v = v[1:]
        return float(v)

    @field_validator("cost_thb", "units", "price", mode="before")
    @classmethod
    def _coerce_req_float(cls, v):
        if v is None or v == "":
            return 0.0
        if isinstance(v, str) and v.startswith("'"):
            v = v[1:]
        return float(v)


class TransactionSummaryDTO(BaseModel):
    total_buy_count: int = 0
    total_sell_count: int = 0
    total_buy_thb: float = 0.0
    total_sell_thb: float = 0.0
    total_realized_pnl_thb: float = 0.0


class TransactionListResponseDTO(BaseModel):
    portfolio_id: str
    transactions: list[TransactionItemDTO] = []
    summary: TransactionSummaryDTO = Field(default_factory=TransactionSummaryDTO)


class UpdateTransactionNoteRequestDTO(BaseModel):
    notes: str = ""


class EditTransactionRequestDTO(BaseModel):
    timestamp: Optional[str] = None
    units: Optional[float] = None
    price: Optional[float] = None
    fx_rate: Optional[float] = None
    notes: Optional[str] = None
    adjust_cash: bool = True


class DeleteTransactionRequestDTO(BaseModel):
    adjust_cash: bool = True


class FXRateResponseDTO(BaseModel):
    date: str
    currency_pair: str = "USDTHB"
    rate: float
    source: Literal["historical", "live", "fallback"]


class SyncDividendsResponseDTO(BaseModel):
    synced_symbols: int
    total_rounds: int
    total_received_rounds: int = 0
    total_upcoming_rounds: int = 0
    total_dividend_thb: float
    total_upcoming_thb: float = 0.0
    skipped_manual: list[str] = Field(default_factory=list)
    # Listed holdings whose exchange could not be resolved (no market, no cost currency).
    skipped_no_market: list[str] = Field(default_factory=list)
    # "SYMBOL ex-date" of USD rounds valued at the portfolio's current FX (no dated rate).
    fx_estimated_rounds: list[str] = Field(default_factory=list)
    # "SYMBOL ex-date" of synced rounds replaced by a payout the user recorded.
    replaced_by_recorded: list[str] = Field(default_factory=list)
    # Symbols the provider gave nothing for; their earlier rounds were kept.
    fetch_failed: list[str] = Field(default_factory=list)
    details: dict[str, list[DividendRoundDTO]]


class CashFlowRequestDTO(BaseModel):
    amount: float
    action: Literal["deposit", "withdraw"]
    currency: Literal["THB", "USD"] = "THB"
    exchange_rate: Optional[float] = None
    date: Optional[str] = None
    notes: str = ""
    idempotency_key: Optional[str] = None
    # Already in today's figures: kept on record without changing cash
    history_only: bool = False


class CashFlowItemDTO(BaseModel):
    """One recorded deposit or withdrawal; amount is always positive."""

    event_id: str
    action: Literal["deposit", "withdraw"]
    amount: float
    currency: Literal["THB", "USD"]
    date: str
    notes: str = ""
    history_only: bool = False
    # Set when this entry cancels an earlier one.
    reverses_event_id: Optional[str] = None
    can_undo: bool = False
    # Paid for cooperative shares: follows its trade, and is cancelled there. Left out once that is done.
    with_trade: bool = False


class IncomeRequestDTO(BaseModel):
    income_type: Literal["Dividend", "Interest", "Rental", "Other"]
    amount_thb: float
    source_symbol: Optional[str] = None
    date: Optional[str] = None
    notes: str = ""


class EditHoldingRequestDTO(BaseModel):
    units: Optional[float] = None
    avg_cost: Optional[float] = None
    accumulated_dividend_thb: Optional[float] = None
    asset_type: Optional[str] = None
    reason: str = ""
    bucket_id: Optional[str] = None
    # True takes the holding out of its bucket; a null bucket_id means "leave as it is".
    reset_bucket: bool = False
    dividend_withholding_rate: Optional[float] = Field(default=None, ge=0, le=1)
    # True clears a per-holding override back to the currency default (THB 10% / USD 15%).
    reset_dividend_withholding_rate: bool = False
    # Listing exchange override; reset_market=True returns to automatic (from cost currency).
    market: Optional[Literal["TH", "US"]] = None
    reset_market: bool = False
    # Leave manual dividend mode: totals come from dividend rounds / sync again.
    resume_dividend_sync: bool = False


class UpsertWatchlistItemRequestDTO(BaseModel):
    asset_type: str
    target_price: Optional[float] = None
    notes: str = ""
    suggested_bucket_id: Optional[str] = None
    applied_bucket_name: Optional[str] = None
    target_currency: Optional[str] = None
    evaluation_ref: Optional[str] = None
    source_refs: Optional[list[str]] = None
    target_price_basis: Optional[str] = None


class UpsertGoalRequestDTO(BaseModel):
    goal_type: Literal["nav_target", "cash_target", "passive_income_ytd", "bucket_target"]
    target_amount_thb: float
    deadline: Optional[str] = None
    years_from_now: Optional[int] = None
    notes: Optional[str] = None
    portfolio_id: Optional[str] = "default"
    bucket_id: Optional[str] = None
    new_name: Optional[str] = None
    priority_tier: Optional[Literal["needs", "wants", "wishes"]] = "wants"
    flexibility: Optional[Literal["none", "timeline_flexible", "amount_flexible", "fully_flexible"]] = "none"
    monthly_savings_thb: Optional[float] = 0.0



class AppendJournalRequestDTO(BaseModel):
    entry: str




class CalendarEventDTO(BaseModel):
    ticker: str
    company_name: Optional[str] = None
    event_type: Literal["earnings", "ex_dividend"]
    event_date: str           # ISO date "2026-10-30"
    days_until: int           # -N = past, 0 = today, N = future
    bucket: Literal["holding", "watchlist"]
    eps_estimate: Optional[float] = None
    eps_low: Optional[float] = None
    eps_high: Optional[float] = None


class PortfolioCalendarDTO(BaseModel):
    generated_at: str
    events: list[CalendarEventDTO] = []
    tickers_fetched: int = 0
    tickers_failed: list[str] = []




class FactorExposureSnapshotDTO(BaseModel):
    gross_market_value: float
    net_market_value: float
    long_market_value: float
    short_market_value: float
    long_exposure_pct: float
    short_exposure_pct: float
    net_exposure_pct: float
    eligible_positions_count: int
    portfolio_beta: Optional[float] = None
    beta_benchmark: Optional[str] = None
    factor_observations_count: Optional[int] = None
    status: str = "REVIEW_REQUIRED"
    missing_price_symbols: list[str] = []
