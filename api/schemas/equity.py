"""Equity Intel, Technicals, Targets, and Filings API Schemas."""
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from schemas.micro_quant_schemas import PortfolioHoldingContext, QuantSignals, ThesisDeltaSummary


class DataQualityFlagLabelDTO(BaseModel):
    label: str
    subtext: Optional[str] = None
    category: Literal["critical_fallback", "model_methodology", "market_warning", "low_impact_fallback"]

class EquitySummaryDTO(BaseModel):
    ticker: str
    market: Literal["TH", "US"]
    company_name: Optional[str] = None
    analysis_date: str
    evaluated_at: str
    market_sentiment: Literal["bullish", "neutral", "bearish"]
    composite_score: Optional[float] = None
    action_stance: Optional[str] = None
    data_quality_flags: list[str] = []
    source_file: Optional[str] = None
    sidecar_file: Optional[str] = None


class EquitySentimentContextDTO(BaseModel):
    evaluated_at: str
    market_sentiment: Literal["bullish", "neutral", "bearish"]
    key_themes: list[str] = []
    tail_risks: list[str] = []
    sources_summary: str
    report_references: list[dict[str, Any]] = []


class EquityDetailDTO(EquitySummaryDTO):
    quant_signals: QuantSignals
    sentiment_context: EquitySentimentContextDTO
    narrative_analysis: str
    base_case_summary: str
    generated_by: str = "equity_intel"
    portfolio_context: Optional[PortfolioHoldingContext] = None
    thesis_delta: Optional[ThesisDeltaSummary] = None
    data_quality_flag_labels: dict[str, DataQualityFlagLabelDTO] = Field(default_factory=dict)
    no_value_note: Optional[str] = None
    things_to_know: list[str] = Field(default_factory=list)
    text_notes: list[str] = Field(default_factory=list)


class EquityYouTubeMentionDTO(BaseModel):
    video_id: str
    title: str
    thai_title: Optional[str] = None
    channel: str
    link: str
    published_at: Optional[str] = None
    key_takeaways: list[str] = Field(default_factory=list)
    alignment_with_news: Optional[str] = None
    alignment_note: Optional[str] = None


class EquityNewsItemDTO(BaseModel):
    title: str
    source: str
    link: str
    published_at: Optional[str] = None
    age_hours: int
    freshness_reason: str
    is_stale: bool
    sources_count: int = 1
    summary: Optional[str] = None
    what_happened: Optional[str] = None
    why_it_matters: Optional[str] = None
    thesis_signal: Optional[str] = None
    impact_type: Optional[str] = None
    macro_impact_score: Optional[int] = None
    asset_impact_score: Optional[int] = None


class EquityNewsDTO(BaseModel):
    ticker: str
    market: Literal["TH", "US"]
    last_updated: Optional[str] = None
    news_date: Optional[str] = None
    items: list[EquityNewsItemDTO] = []
    youtube_mentions: list[EquityYouTubeMentionDTO] = []


class EquityNoteItemDTO(BaseModel):
    title: str
    folder: str
    relative_path: str
    obsidian_uri: str
    snippet: str
    modified_at: str
    matched_by: str


class EquityNotesDTO(BaseModel):
    ticker: str
    total_count: int
    items: list[EquityNoteItemDTO] = []


class EquityNoteContentDTO(BaseModel):
    title: str
    relative_path: str
    content: str
    modified_at: Optional[str] = None





from tools.market.ohlcv.domain.models import (
    OHLCVCandleDTO,
    PivotLevelsDTO,
    CorporateActionEventDTO,
    CorporateActionsMetadataDTO,
    IndicatorBurnInPolicyDTO,
    IndicatorWarmupDetailDTO,
    OHLCVResponseDTO,
)


class CorporateActionFactorDTO(BaseModel):
    event_type: Literal["split", "special_dividend", "spinoff"]
    effective_date: str
    ratio: Optional[float] = None
    amount: Optional[float] = None


class DCFScenarioLevelDTO(BaseModel):
    scenario_name: str                                          # "base", "bull", "bear"
    label: str                                                  # "DCF Base", "DCF Bull", "DCF Bear"
    target_price: float
    upside_pct: Optional[float] = None
    margin_of_safety_pct: Optional[float] = None
    color: Literal["emerald", "green", "rose", "zinc"] = "emerald"


class ValuationTargetsDTO(BaseModel):
    evaluation_id: str                                          # Immutable UUID from canonical ledger
    ticker: str
    market: Literal["TH", "US"]
    currency: Literal["USD", "THB"]
    chart_price_basis: str = "provider_proportional_adj_close_ratio"
    valuation_price_basis: str = "split_adjusted_only"
    comparability_status: Literal["comparable", "not_comparable", "unknown"] = "comparable"
    comparability_reasons: list[str] = Field(default_factory=list)
    corporate_action_factors: list[CorporateActionFactorDTO] = Field(default_factory=list)
    current_price_at_eval: Optional[float] = None
    evaluated_at: str                                           # ISO Date from Canonical Ledger
    as_of_label: str = ""                                       # "as of YYYY-MM-DD"
    model_version: str = "dcf_v1.0"
    valuation_verdict: Literal["undervalued", "fairly_valued", "overvalued", "unknown"] = "unknown"
    wacc_pct: Optional[float] = None
    macro_observable_refs: list[str] = Field(default_factory=list)
    data_quality_flags: list[str] = Field(default_factory=list)
    status: Literal["available", "unavailable", "stale"] = "available"
    scenario_order_valid: bool = True
    scenarios: list[DCFScenarioLevelDTO] = Field(default_factory=list)


class InsiderTransactionDTO(BaseModel):
    transaction_id: str
    transaction_date: str                                       # YYYY-MM-DD
    transaction_code: str                                       # P, S, A, M, F, G
    shares: float
    price_per_share: float
    acquired_or_disposed: Literal["A", "D"]
    shares_owned_following: Optional[float] = None
    ownership_nature: Optional[str] = None                      # D (Direct) or I (Indirect)
    is_derivative: bool = False
    normalized_weight: float = 1.0


class InsiderFilingDTO(BaseModel):
    accession_number: str
    issuer_cik: str
    ticker: str
    filing_url: str
    filed_at: str                                               # YYYY-MM-DD
    timestamp: int                                              # Milliseconds unix timestamp mapped to candle
    reporting_owner_cik: Optional[str] = None
    reporting_owner_name: Optional[str] = None
    is_director: bool = False
    is_officer: bool = False
    is_ten_percent_owner: bool = False
    officer_title: Optional[str] = None
    is_amendment: bool = False
    amends_accession_number: Optional[str] = None
    is_cluster_buy: bool = False
    transactions: list[InsiderTransactionDTO] = Field(default_factory=list)


class InsiderFilingsResponseDTO(BaseModel):
    ticker: str
    market: Literal["TH", "US"]
    requested_range: str = "1y"
    interval: str = "1d"
    net_shares_30d: float = 0.0
    net_shares_90d: float = 0.0
    net_shares_180d: float = 0.0
    cluster_buy_count: int = 0
    total_filings_count: int = 0
    filings: list[InsiderFilingDTO] = Field(default_factory=list)


class EarningsHistoryEntryDTO(BaseModel):
    date_str: str                                               # "YYYY-MM-DD" reported date
    eps_actual: Optional[float] = None                          # Reported EPS
    eps_estimate: Optional[float] = None                        # Estimated EPS


class AnalystContextDTO(BaseModel):
    ticker: str
    provider_symbol: str
    market: Literal["US", "TH"]
    currency: Literal["USD", "THB"]
    exchange_tz: str
    target_mean: Optional[float] = None
    target_high: Optional[float] = None
    target_low: Optional[float] = None
    num_analysts: Optional[int] = None
    next_earnings_date: Optional[str] = None                    # ISO date "YYYY-MM-DD" or None
    days_to_earnings: Optional[int] = None                      # Computed at response time in exchange_tz
    earnings_history: list[EarningsHistoryEntryDTO] = Field(default_factory=list)
    source_as_of: Optional[str] = None                          # ISO datetime
    data_status: Literal["ok", "partial", "stale", "unavailable"] = "ok"
    provider_tier: Literal["best_effort"] = "best_effort"
    synced_at: str                                              # ISO UTC datetime string


class RevenuePartDTO(BaseModel):
    kind: Literal["segment", "product", "place"]
    name: Optional[str] = Field(default=None, description="Empty for the rest that the report does not split")
    percent: float


class IncomeFlowItemDTO(BaseModel):
    kind: Optional[Literal[
        "cost", "research", "selling_admin", "selling", "admin", "depreciation", "tax", "interest", "minority", "other", "interest_income", "rest",
    ]] = Field(default=None, description="Null for a line known only by the label the company gave it")
    label: str
    amount: float = Field(description="Negative when it is taken away")
    change_pct: Optional[float] = None


class IncomeFlowStageDTO(BaseModel):
    kind: Literal["gross", "operating", "pretax", "net"]
    amount: float = Field(description="The stage before it, or the revenue, plus all items")
    margin_pct: float = Field(description="Of the revenue")
    change_pct: Optional[float] = None
    items: list[IncomeFlowItemDTO]


class IncomeFlowDTO(BaseModel):
    currency: str
    year_end: str
    revenue: float
    revenue_change_pct: Optional[float] = None
    split_fits: bool = Field(description="Whether revenue_parts are parts of this revenue")
    stages: list[IncomeFlowStageDTO]


class YearlyReturnDTO(BaseModel):
    end: str
    fiscal_year: int = Field(description="As the company calls it")
    return_pct: float = Field(description="Operating profit on assets less current liabilities, before tax")


class AdvantageOpinionDTO(BaseModel):
    origins: list[Literal["brand", "switching", "network", "cost", "licence"]] = Field(description="Empty when it is unclear")
    reason_th: str = Field(description="Empty together with the origins")


class AdvantageDTO(BaseModel):
    level: Literal["clear", "some", "not_seen", "few_years", "no_measure"] = Field(description="How often the return was high")
    high_pct: float = Field(description="The least that counts as a high return")
    high_years: int
    high_years_without_goodwill: int = Field(description="The same count without the price paid for other companies; not part of the level")
    is_falling: bool = Field(description="The last three years are far below those before them")
    is_estimate: bool = Field(description="The company does not report an operating profit every year, so it was worked out from other lines")
    years: list[YearlyReturnDTO] = Field(description="Oldest first; the latest can be a year behind for companies abroad")
    margin_middle_pct: Optional[float] = Field(default=None, description="Operating margin")
    margin_lowest_pct: Optional[float] = None
    sector_percentile: Optional[float] = Field(default=None, description="Of operating profit on assets over five years, among US stocks")
    opinion: Optional[AdvantageOpinionDTO] = Field(default=None, description="Of an AI that read only the company's own description; it never changes the level")


class CompanyProfileDTO(BaseModel):
    ticker: str
    industry: str
    summary_th: str = Field(description="Written by AI from the company's own description; empty when there is none")
    business: str = Field(description="The company's own description, in English")
    revenue_year: Optional[str] = Field(default=None, description="Last day (YYYY-MM-DD) of the year the parts are of")
    revenue_parts: list[RevenuePartDTO] = Field(description="Each kind is a view of the same revenue")
    income_flow: Optional[IncomeFlowDTO] = Field(default=None, description="From revenue to net profit; null when the report does not add up")
    advantage: Optional[AdvantageDTO] = Field(default=None, description="What past figures say; never part of a score or advice")
    missing: list[Literal["business", "summary", "revenue", "advantage", "opinion"]] = Field(description="Sources that did not answer")
    checked_at: str


class QuarterMarginDTO(BaseModel):
    end: str
    pct: float
    after_gap: bool = Field(description="Quarters before it are missing, so no line leads to it")


class MonthCloseDTO(BaseModel):
    month: str = Field(description="YYYY-MM")
    close: float = Field(description="Adjusted for splits, not for dividends")


class MarginFallDTO(BaseModel):
    high_end: str
    high_pct: float
    known_on: Optional[str] = Field(default=None, description="The day the highest margin was announced")
    low_end: str
    low_pct: float
    is_over: bool = Field(description="Half of the fall has been regained")
    price_after_year_pct: Optional[float] = Field(default=None, description="From the month of the announcement")
    price_lowest_pct: Optional[float] = Field(default=None, description="The lowest month-end close on the way")


class NormalEarningsDTO(BaseModel):
    pe_now: Optional[float] = Field(default=None, description="On the profit of the last four quarters; null for a loss")
    pe_at_average_profit: Optional[float] = Field(default=None, description="On the average yearly profit of five years")
    pe_at_usual_margin: Optional[float] = Field(default=None, description="On today's revenue at the middle net margin of ten years")
    profit_now: Optional[Literal["above_usual", "near_usual", "below_usual", "loss"]] = Field(
        default=None, description="The last four quarters against both; far means that the two prices differ by half or more",
    )


class BookValueDTO(BaseModel):
    """Price to book value; each past quarter at the close of the month of its announcement."""
    now: float
    usual: float = Field(description="The middle one")
    lowest: float
    highest: float
    beats_pct: float = Field(description="Percent of the past quarters with a lower one than now")
    since: str


class DebtLoadDTO(BaseModel):
    """Net debt in years of profit before interest, taxes and depreciation; null years for a loss."""
    net_debt: float = Field(description="With every lease; below zero there is more cash than debt")
    years_now: Optional[float] = Field(default=None, description="At the profit of the last twelve months")
    years_at_average: Optional[float] = Field(default=None, description="At the average of five years")
    weakest_profit: float = Field(description="Of the weakest of those five years")


class MarginCycleDTO(BaseModel):
    """A record of the past, never part of a score or advice."""
    ticker: str
    status: Literal["ok", "not_us", "no_gross_profit", "too_few_quarters"]
    basis: Literal["gross", "operating"] = Field(description="Gross margin of each quarter, or for companies without one the operating margin of four quarters")
    margins: list[QuarterMarginDTO] = Field(description="Oldest first")
    beats_pct: Optional[float] = Field(default=None, description="Percent of the earlier quarters with a lower margin than the newest")
    is_cyclical: bool = Field(description="The margin has fallen far at least twice")
    falls: list[MarginFallDTO]
    prices: list[MonthCloseDTO]
    earnings: Optional[NormalEarningsDTO] = None
    book_value: Optional[BookValueDTO] = Field(default=None, description="Only for a cyclical company")
    debt: Optional[DebtLoadDTO] = Field(default=None, description="Only for a cyclical company")
    missing: list[Literal["prices", "market_value"]] = Field(description="Sources that did not answer")
    checked_at: str
    is_old: bool = Field(description="The source did not answer today, so this is what it said at checked_at")


class EarningsCallSummarizeRequest(BaseModel):
    period: str = Field(..., min_length=2, max_length=20, description="Earnings period, e.g. 'Q4 2024'")
    transcript: str = Field(..., min_length=20, max_length=120000, description="Raw earnings call transcript text")


class EarningsCallRunResponse(BaseModel):
    run_id: str
    ticker: str
    period: str
    status: str
    kanban_status: str
    highlights: Optional[str] = None
    vault_path: Optional[str] = None
    kanban_card_id: Optional[str] = None
    reused_existing_run: bool = False
    is_idempotent_replay: bool = False
    last_error_code: Optional[str] = None
    created_at: float
    updated_at: float


class EarningsCallSummarizeResponse(BaseModel):
    run_id: str
    ticker: str
    period: str
    status: str
    kanban_status: str
    highlights: Optional[str] = None
    vault_path: Optional[str] = None
    kanban_card_id: Optional[str] = None
    reused_existing_run: bool = False
    is_idempotent_replay: bool = False


class EarningsCallNoteItem(BaseModel):
    title: str
    ticker: str
    period: str
    vault_path: str
    highlights: str
    date: str
    last_updated: str
    has_full_transcript: bool = True


class EarningsCallListResponse(BaseModel):
    ticker: str
    total_count: int
    items: list[EarningsCallNoteItem]




class EarningsSurpriseDTO(BaseModel):
    metric_name: str
    reported: str
    consensus: str
    delta: str
    surprise_pct: str
    direction: str
    unit: str = "USD"


class EarningsDriverDTO(BaseModel):
    name: str
    category: str
    impact_value: str
    unit: str = "USD"
    narrative: str = ""


class EarningsBridgeDTO(BaseModel):
    ticker: str
    period: str
    as_of_date: str
    revenue_surprise: EarningsSurpriseDTO
    eps_surprise: EarningsSurpriseDTO
    ebit_margin_reported: Optional[str] = None
    ebit_margin_consensus: Optional[str] = None
    revenue_drivers: list[EarningsDriverDTO] = []
    sum_drivers: str
    unallocated_delta: str
    is_mathematically_balanced: bool
    thesis_reconciliation_verdict: str
    thesis_reconciliation_narrative: str


class VariantPerceptionSnapshotDTO(BaseModel):
    """Three-way surprise and variant alpha realization (Chapter 2 & 5)."""
    ticker: str
    period: str
    metric_name: str
    reported_value: str
    consensus_value: str
    fund_thesis_value: str
    street_surprise: str
    street_surprise_pct: str
    variant_spread: str
    variant_spread_pct: str
    variant_realization: str
    variant_realization_pct: str
    alpha_verdict: str
    unit: str = "USD_M"
