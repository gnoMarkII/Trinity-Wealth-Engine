"""Opportunity Finder Domain Models.

Architecture Layer: core/opportunity_finder/ (Pure Domain)
Value objects and dataclasses for 3-Dimensional Opportunity Evaluation:
1. Macro / Sector Alignment
2. Investor Principles / Axis Fit
3. Portfolio Look-Through / Capacity
Strictly adheres to Pure Domain: no frameworks, Pydantic, HTTP, or DB imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional

PolicyFitStatus = Literal["pass", "fail", "needs_review"]
EvidenceReadiness = Literal["sufficient", "partial", "stale", "unavailable"]
MacroAlignment = Literal["tailwind", "neutral", "headwind", "unavailable"]
CapacityStatus = Literal["available", "constrained", "unknown", "not_applicable"]
LiquidityStatus = Literal[
    "verified",
    "constrained",
    "unverified_missing_adtv",
    "unverified_stale_adtv",
    "unverified_invalid_adtv",
    "unverified_missing_fx",
    "not_applicable",
]
ReportReadiness = Literal["ready", "degraded", "not_ready"]
CandidatePool = Literal["POOL_A_FUND_LOOK_THROUGH", "POOL_B_EQUITY_SIDECAR"]


@dataclass
class OpportunityCandidate:
    """Investable security candidate merged from Pool A (fund constituents) and Pool B (sidecars)."""
    security_id: str                          # e.g. "US:MSFT", "TH:CPALL"
    issuer_id: str                            # e.g. "MSFT", "CPALL"
    symbol: str                               # e.g. "MSFT", "CPALL"
    market: Literal["US", "TH", "GLOBAL"]
    currency: str                             # "USD", "THB"
    asset_type: Literal["EQUITY", "REIT", "FUND", "ETF", "GOLD", "BOND", "CASH", "UNKNOWN"]
    company_name: str
    sector_name: str                          # GICS English
    sector_name_th: str
    source_pools: List[CandidatePool] = field(default_factory=list)
    source_refs: List[str] = field(default_factory=list)   # e.g. ["fund:SCBS&P500E", "sidecar:AAPL"]
    already_directly_held: bool = False
    already_watchlisted: bool = False
    current_direct_value_thb: Decimal = Decimal("0")
    current_indirect_value_thb: Decimal = Decimal("0")
    current_total_exposure_thb: Decimal = Decimal("0")
    current_total_weight_pct: Decimal = Decimal("0")


@dataclass
class CandidateEvaluationResult:
    """Deterministic 3-Dimensional evaluation result for a candidate."""
    candidate: OpportunityCandidate
    # Dimension 1: Investor Principles / Axis
    policy_fit: PolicyFitStatus
    policy_reasons: List[str] = field(default_factory=list)
    suggested_bucket_id: Optional[str] = None
    applied_bucket_name: Optional[str] = None

    # Dimension 2: Equity Evidence Readiness
    evidence_readiness: EvidenceReadiness = "unavailable"
    composite_score: Optional[float] = None
    valuation_upside_pct: Optional[Decimal] = None
    target_price: Optional[Decimal] = None
    target_price_basis: Optional[str] = None
    moat_rating: Optional[str] = None
    evidence_reasons: List[str] = field(default_factory=list)

    # Dimension 3: Macro / Sector Alignment
    macro_alignment: MacroAlignment = "neutral"
    macro_stage: Optional[str] = None         # "Leading", "Improving", "Weakening", "Lagging"
    macro_reasons: List[str] = field(default_factory=list)

    # Portfolio Capacity & Exposure Guard
    capacity_status: CapacityStatus = "unknown"
    remaining_capacity_thb: Optional[Decimal] = None
    issuer_room_thb: Optional[Decimal] = None
    sector_room_thb: Optional[Decimal] = None
    capacity_reasons: List[str] = field(default_factory=list)

    # Prioritization & Actionability
    research_priority: int = 3                 # 1: High Conviction, 2: Secondary, 3: Watch/Monitor, 4: Review Needed
    priority_reasons: List[str] = field(default_factory=list)
    is_actionable: bool = False                # True if pass, tailwind/neutral, and capacity available
    liquidity_status: LiquidityStatus = "unverified_missing_adtv"
    adtv_thb: Optional[Decimal] = None
    liquidity_room_thb: Optional[Decimal] = None


@dataclass
class OpportunityReport:
    """Consolidated Opportunity Finder evaluation report."""
    portfolio_id: str
    evaluation_id: str
    evaluated_at: str
    readiness: ReportReadiness
    candidates: List[CandidateEvaluationResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_requirements: List[str] = field(default_factory=list)
    total_candidates_scanned: int = 0
    passed_candidates_count: int = 0
    snapshot_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ListedStock:
    """A US stock found outside the portfolio, to be checked against it."""
    symbol: str
    name: str
    sector: str


@dataclass(frozen=True)
class StockFit:
    """How one stock would sit in a portfolio. Fund holdings are partly disclosed, so values are minimums."""
    symbol: str
    policy_fit: PolicyFitStatus
    policy_reasons: List[str]
    capacity_status: CapacityStatus
    issuer_room_thb: Optional[Decimal]
    sector_room_thb: Optional[Decimal]
    direct_value_thb: Decimal
    indirect_value_thb: Decimal
    weight_pct: Decimal
    through_funds: List[str]


@dataclass(frozen=True)
class FundStock:
    """A stock that funds of the portfolio disclose, under the name and ticker the funds give it."""
    symbol: str
    name: str
    through_funds: List[str]


@dataclass(frozen=True)
class FundHeldStocks:
    """Which of the given stocks the portfolio's funds hold, and what else the funds hold."""
    has_funds: bool
    funds_read_pct: Decimal             # Share of fund money whose fund data could be fetched
    fund_holdings_known_pct: Decimal    # Share of fund money whose stocks are disclosed
    listed: Dict[str, FundStock]        # By the symbol that was asked for
    others: List[FundStock]


@dataclass(frozen=True)
class PortfolioFit:
    portfolio_id: str
    has_confirmed_policy: bool
    written_exclusions: List[str]              # Free text; only names and sectors in it can be checked by code
    fund_holdings_known_pct: Optional[Decimal]  # Share of the money in funds whose stocks are disclosed
    single_stock_cap_pct: Decimal
    cap_is_investors_own: bool                 # False: the system default, because no written rule sets a lower one
    sector_cap_pct: Decimal
    stocks: List[StockFit]
