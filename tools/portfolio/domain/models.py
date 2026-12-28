from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal, Optional, List, Dict, Union, Tuple
from typing_extensions import Annotated
from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator, model_validator

from .constants import CASH_THB_SYMBOL, CASH_USD_SYMBOL, CASH_SYMBOL

UNITS_QUANTUM = Decimal("0.000001")   # 6 decimal places for fractional shares
PRICE_QUANTUM = Decimal("0.0001")     # 4 decimal places for share prices
MONEY_QUANTUM = Decimal("0.01")       # 2 decimal places for gross, fees, net, cash
FX_QUANTUM = Decimal("0.0001")        # 4 decimal places for FX rate


# B2 (§5.3): financial quantities are Decimal inside the domain and become float only at the
# JSON wire (state files, API), so persisted files and the OpenAPI contract stay unchanged.
Money = Annotated[Decimal, PlainSerializer(float, return_type=float, when_used="json")]


def to_decimal(val: Union[Decimal, float, str, int, None]) -> Decimal:
    """Exact Decimal of a numeric value (floats go through ``str`` to avoid binary drift); None -> 0."""
    if val is None:
        return Decimal("0")
    return val if isinstance(val, Decimal) else Decimal(str(val))


def quantize_decimal(val: Union[Decimal, float, str, int], quantum: Decimal = MONEY_QUANTUM) -> Decimal:
    """Quantize a value to standard financial decimal precision."""
    if val is None:
        return Decimal("0.00").quantize(quantum, rounding=ROUND_HALF_UP)
    d = Decimal(str(val)) if not isinstance(val, Decimal) else val
    return d.quantize(quantum, rounding=ROUND_HALF_UP)


class TradeFeeBreakdown(BaseModel):
    model_config = ConfigDict(extra="allow")

    commission: Decimal = Decimal("0.00")
    vat: Decimal = Decimal("0.00")
    other_fees: Decimal = Decimal("0.00")
    fee_currency: str = "THB"

    @property
    def total_fees(self) -> Decimal:
        return quantize_decimal(self.commission + self.vat + self.other_fees, MONEY_QUANTUM)


class TradeImportItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    item_id: str
    trade_date: str
    settlement_date: Optional[str] = None
    symbol: str
    action: Literal["BUY", "SELL", "PVD_SNAPSHOT"]
    units: Decimal
    price: Decimal
    gross_amount: Decimal
    fees: TradeFeeBreakdown = Field(default_factory=TradeFeeBreakdown)
    net_amount: Decimal
    currency: str = "THB"
    exchange_rate: Optional[Decimal] = None
    confirmation_no: str
    order_id: Optional[str] = None
    source: str = "DIME"
    fingerprint: str
    line_index: int = 0
    cash_adjusted: bool = True
    asset_type: str = "Stock"
    bucket_id: Optional[str] = None
    pvd_metadata_json: Optional[str] = None

    @model_validator(mode="after")
    def validate_pvd_snapshot(self):
        if self.action == "PVD_SNAPSHOT":
            if self.source != "BBLAM_PVD" or self.asset_type != "PVD":
                raise ValueError("PVD_SNAPSHOT is reserved for BBLAM_PVD assets")
            if self.currency.upper() != "THB" or self.cash_adjusted:
                raise ValueError("PVD_SNAPSHOT must use THB and must not adjust cash")
            if not self.pvd_metadata_json:
                raise ValueError("PVD_SNAPSHOT requires PVD metadata")
        return self

    @property
    def transaction_identity(self) -> Tuple[str, str]:
        """Unique identity across Dime trades: (confirmation_no, order_id)."""
        if not self.order_id:
            raise ValueError(f"รายการ {self.symbol} ขาด order_id ไม่สามารถระบุตัวตนของธุรกรรมได้")
        return (self.confirmation_no.strip(), self.order_id.strip())


def _coerce_iso_string(v):
    """PyYAML implicit-types ISO 8601 strings -> datetime; coerce back to str."""
    if hasattr(v, "isoformat"):
        return v.isoformat(timespec="seconds") if hasattr(v, "hour") else v.isoformat()
    return v


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class AllocationTarget(BaseModel):
    model_config = ConfigDict(extra="allow")

    bucket_id: str
    name: str
    target_percent: float = Field(ge=0, le=100)
    color: Optional[str] = None


def default_allocation_targets() -> List[AllocationTarget]:
    return [
        AllocationTarget(bucket_id="core_equities", name="Core Equities", target_percent=60.0, color="#3B82F6"),
        AllocationTarget(bucket_id="defensive", name="Defensive Assets", target_percent=20.0, color="#A855F7"),
        AllocationTarget(bucket_id="cash", name="💰 Cash & Equivalents", target_percent=20.0, color="#06B6D4"),
    ]


class CoopDividendYear(BaseModel):
    """What the user knows of one accounting year of a cooperative; its dividend is estimated from it."""

    year_end: str
    rate_percent: float
    pay_date: str


class DividendRound(BaseModel):
    model_config = ConfigDict(extra="allow")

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
    # Where fx_rate came from; "portfolio_current" = no dated market rate, current rate used.
    fx_source: Optional[Literal["native", "historical", "live", "portfolio_current"]] = None
    # "recorded" = cash actually received, entered by the user (record_income); it survives
    # a sync and replaces the matching synced round. None (legacy) means "synced".
    origin: Optional[Literal["synced", "recorded"]] = None
    # Links a recorded round to its IncomeRecord so deleting the income removes the round.
    income_id: Optional[str] = None
    # Cooperative shares: the year this round is for. While it is "upcoming" its amounts are an estimate.
    coop_year: Optional[CoopDividendYear] = None


class Holding(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True, validate_default=True)

    schema_version: int = 1
    symbol: str
    asset_type: str
    units: Money
    status: Literal["active", "archived"] = "active"
    archived_at: Optional[str] = None

    avg_cost_thb: Optional[Money] = None
    avg_cost_usd: Optional[Money] = None
    current_price_thb: Optional[Money] = None
    current_price_usd: Optional[Money] = None
    fx_rate: Optional[Money] = None
    # Bangkok day (YYYY-MM-DD) the current price is from, as dated by its source; a failed
    # refresh keeps the old day. None = unknown, which advice treats as too old to act on.
    price_as_of: Optional[str] = None
    # THB cost of the units still held, at each BUY's own FX (from ledger replay; C2).
    # None for USD holdings not backed by ledger rows -> valued at current FX and flagged.
    cost_basis_thb: Optional[Money] = None
    cost_basis_source: Optional[Literal["CURRENT_FX"]] = None

    market_value_thb: Money = 0.0
    unrealized_pnl_percent: Optional[float] = None
    # Set by recalc_holding: "MISSING_PRICE" means market_value_thb is 0 only because no
    # current price exists — the holding is NOT included in NAV/cost totals. None = valued.
    valuation_status: Optional[Literal["MISSING_PRICE"]] = None
    accumulated_dividend_thb: Optional[Money] = None
    accumulated_dividend_native: Optional[Money] = None
    upcoming_dividend_thb: Optional[Money] = None
    upcoming_dividend_native: Optional[Money] = None
    dividend_rounds: List[DividendRound] = Field(default_factory=list)
    dividend_source: Optional[Literal["synced", "manual"]] = None
    # Override of the default withholding tax (0..1) applied when syncing dividends; None = default by currency.
    dividend_withholding_rate: Optional[float] = None
    # Exchange the security is listed on. None = derive from cost currency (see
    # resolve_listing_market); never inferred from ticker suffixes such as ".BK".
    market: Optional[Literal["TH", "US"]] = None
    bucket_id: Optional[str] = None
    fundamentals_updated_at: Optional[float] = None
    pvd_valuation: Optional["PvdHoldingValuation"] = None

    company_name: Optional[str] = None
    pe_ratio: Optional[float] = None
    eps: Optional[float] = None
    payout_ratio: Optional[float] = None
    market_cap_value: Optional[float] = None
    dividend_per_share: Optional[float] = None
    dividend_yield: Optional[float] = None

    @property
    def units_decimal(self) -> Decimal:
        return quantize_decimal(Decimal(str(self.units)), UNITS_QUANTUM)

    @property
    def units_str(self) -> str:
        d = Decimal(str(self.units))
        return f"{d:f}".rstrip("0").rstrip(".") if "." in f"{d:f}" else f"{d:f}"

    @property
    def avg_cost_thb_decimal(self) -> Optional[Decimal]:
        return quantize_decimal(Decimal(str(self.avg_cost_thb)), PRICE_QUANTUM) if self.avg_cost_thb is not None else None

    @property
    def avg_cost_usd_decimal(self) -> Optional[Decimal]:
        return quantize_decimal(Decimal(str(self.avg_cost_usd)), PRICE_QUANTUM) if self.avg_cost_usd is not None else None


class Summary(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True, validate_default=True)

    total_value_thb: Money = 0.0
    total_cost_basis_thb: Money = 0.0
    total_unrealized_profit: Money = 0.0
    total_realized_profit_ytd: Money = 0.0
    # Symbols excluded from NAV / cost because they have no current price (see Holding.valuation_status).
    missing_price_symbols: List[str] = Field(default_factory=list)
    passive_income_ytd: Money = 0.0
    total_accumulated_dividend: Money = 0.0


class IncomeRecord(BaseModel):
    """One passive-income entry the user recorded (record_income); deletable by income_id."""

    model_config = ConfigDict(extra="allow")

    income_id: str
    income_type: Literal["Dividend", "Interest", "Rental", "Other"]
    amount_thb: Money
    date: str  # YYYY-MM-DD the cash was received
    source_symbol: Optional[str] = None
    notes: str = ""
    recorded_at: Optional[str] = None
    # A confirmed dividend: what it added to which cash (0 = it was in the balance already).
    # None = income typed in by the user, which adds amount_thb to THB cash.
    cash_currency: Optional[Literal["THB", "USD"]] = None
    cash_amount: Optional[Money] = None


class FxToConfirm(BaseModel):
    """A USD/THB rate too far from the saved one to be used before another day confirms it."""

    rate: float
    first_seen: date


class PortfolioState(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    doc_type: Literal["portfolio_master"] = "portfolio_master"
    name: Optional[str] = None
    last_updated: str

    base_currency: str = "THB"
    summary: Summary = Field(default_factory=Summary)
    # No default FX: a USD/THB rate must come from the market or the user (fail-closed, see A1).
    fx_rates: Dict[str, float] = Field(default_factory=dict)
    fx_to_confirm: Optional[FxToConfirm] = None
    allocation_targets: List[AllocationTarget] = Field(default_factory=default_allocation_targets)
    holdings: List[Holding] = Field(default_factory=list)
    # User-recorded passive income, newest last; cash and YTD totals already include them.
    income_records: List[IncomeRecord] = Field(default_factory=list)
    # Dividends of shares since sold in full: their holding is gone but the money was received.
    closed_dividend_rounds: List[DividendRound] = Field(default_factory=list)
    allocation_policy: Optional[Dict[str, Any]] = None
    allocation_plan_origin: Optional[Dict[str, Any]] = None
    price_refresh_info: Optional[Dict[str, str]] = None
    pvd_statements: List["PvdStatementMetadata"] = Field(default_factory=list)
    pvd_import_epoch: Optional[str] = None
    pvd_plan_config: Optional["PvdPlanConfig"] = None

    @field_validator("last_updated", mode="before")
    @classmethod
    def _validate_last_updated(cls, v):
        return _coerce_iso_string(v)


class WatchlistItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    symbol: str
    asset_type: str
    target_price: Optional[float] = None
    notes: Optional[str] = None
    added_date: str
    suggested_bucket_id: Optional[str] = None
    applied_bucket_name: Optional[str] = None
    target_price_basis: Optional[str] = None
    target_currency: Optional[str] = None
    evaluation_ref: Optional[str] = None
    source_refs: List[str] = Field(default_factory=list)


class WatchlistState(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    doc_type: Literal["watchlist"] = "watchlist"
    last_updated: str
    items: List[WatchlistItem] = Field(default_factory=list)

    @field_validator("last_updated", mode="before")
    @classmethod
    def _validate_last_updated(cls, v):
        return _coerce_iso_string(v)


class PortfolioMeta(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    is_default: bool = False
    created_at: str = Field(default_factory=_now_iso)

    @field_validator("created_at", mode="before")
    @classmethod
    def _validate_created_at(cls, v):
        if v is None:
            return _now_iso()
        return _coerce_iso_string(v)


class GoalItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    name: str
    goal_type: Literal["nav_target", "cash_target", "passive_income_ytd", "bucket_target"]
    target_amount_thb: float
    deadline: Optional[str] = None
    years_from_now: Optional[int] = None
    notes: Optional[str] = None
    created_date: str
    portfolio_id: str = "default"
    bucket_id: Optional[str] = None
    priority_tier: Optional[Literal["needs", "wants", "wishes"]] = "wants"
    flexibility: Optional[Literal["none", "timeline_flexible", "amount_flexible", "fully_flexible"]] = "none"
    monthly_savings_thb: float = 0.0


class GoalsState(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int = 1
    doc_type: Literal["goals"] = "goals"
    last_updated: str
    goals: List[GoalItem] = Field(default_factory=list)

    @field_validator("last_updated", mode="before")
    @classmethod
    def _validate_last_updated(cls, v):
        return _coerce_iso_string(v)


class PerformanceSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: str
    total_nav: float
    total_cost: float
    unrealized_pnl: float
    cash_balance: float
    realized_pnl_ytd: float = 0.0
    passive_income_ytd: float = 0.0


class PerformanceState(BaseModel):
    model_config = ConfigDict(extra="allow")

    snapshots: List[PerformanceSnapshot] = Field(default_factory=list)


class JournalEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Optional[str] = None
    date: str
    content: str
    portfolio_id: str = "default"


# Late binding keeps the PVD value objects independent from the general
# portfolio contracts while still giving persisted state typed metadata.
from .pvd_models import PvdHoldingValuation, PvdStatementMetadata  # noqa: E402
from .pvd_plan_models import PvdPlanConfig  # noqa: E402

Holding.model_rebuild()
PortfolioState.model_rebuild()

