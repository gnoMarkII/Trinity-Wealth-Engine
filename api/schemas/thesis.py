"""Structured Theses, Falsifiers, Catalyst Exception Queue & Earnings Bridge API Schemas."""
from datetime import date
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class CatalystExceptionDTO(BaseModel):
    """Factual catalyst exception item awaiting human PM review."""
    exception_id: str
    catalyst_id: str
    entity_id: str
    classification: str
    source_id: str
    observed_fact: str
    prior_date: Optional[str] = None
    new_date: Optional[str] = None
    analyst_field: str = "materiality_assessment"
    human_assessment: Optional[str] = None
    status: str = "REVIEW_REQUIRED"
    detected_utc: str = ""


class ReviewCatalystRequestDTO(BaseModel):
    """Payload submitted by PM to acknowledge and assess a catalyst exception."""
    human_assessment: str = Field(..., min_length=1, description="Materiality assessment entered by PM")


class FalsifierRuleDTO(BaseModel):
    falsifier_id: str
    metric_name: str
    operator: str
    threshold_value: str
    unit: str = "USD"
    period_basis: str = "QUARTERLY"
    invalidation_impact: str = "BREAKS_BUY_CASE"
    narrative_explanation: str = ""


class CatalystEventDTO(BaseModel):
    catalyst_id: str
    event_name: str
    expected_date_str: str
    confidence_window_days: int = 7
    source_locator: str = ""
    status: str = "PENDING"
    observed_date_str: Optional[str] = None
    moved_from_str: Optional[str] = None


class ThesisClaimDTO(BaseModel):
    claim_id: str
    ticker: str
    version: int
    prior_claim_id: Optional[str] = None
    as_of_utc: str
    claim_statement: str
    falsifiers: List[FalsifierRuleDTO]
    linked_catalysts: List[CatalystEventDTO]
    status: str
    evidence_tier: str
    author_role: str
    checksum_sha256: str


class RuleReadingDTO(BaseModel):
    """What one thesis rule is checked against today."""
    falsifier_id: str
    metric_name: str
    state: Literal["ok", "breached", "unchecked"]
    value: Optional[str] = None
    unit: str
    period: Optional[str] = None
    period_end: Optional[str] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    note: str = ""
    can_enter: bool = False


class EnterFigureRequestDTO(BaseModel):
    """A figure the company published, typed in by the user."""
    metric_name: str = Field(..., min_length=1, max_length=60)
    value: Decimal
    in_billions: bool = Field(default=False, description="The value is in billions of the rule's currency")
    period: str = Field(..., min_length=1, max_length=20)
    period_end: date
    source_url: str = Field(..., max_length=500, pattern=r"^https?://\S+$")


class CreateThesisRequestDTO(BaseModel):
    claim_statement: str = Field(..., min_length=5, description="Core thesis statement")
    falsifiers: List[FalsifierRuleDTO] = Field(default_factory=list)
    catalysts: List[CatalystEventDTO] = Field(default_factory=list)
    evidence_tier: str = Field(default="DOCUMENTED")
    author_role: str = Field(default="HUMAN_PM")
    prior_claim_id: Optional[str] = Field(default=None, description="Set for revisions")
    as_of_utc: Optional[str] = None


class WatchdogScanResponseDTO(BaseModel):
    exceptions_detected: int
    exceptions: List[Dict[str, Any]]


class SynthesizeThesisRequestDTO(BaseModel):
    dry_run: bool = Field(default=False)
    custom_stop_loss: Optional[float] = None
    custom_growth_floor: Optional[float] = None
    custom_margin_floor: Optional[float] = None
    author_role: str = Field(default="HERMES_ADVISOR")


class BatchSynthesizeRequestDTO(BaseModel):
    portfolio_id: str = Field(default="default")
    dry_run: bool = Field(default=False)


class EarningsBridgeDriverDTO(BaseModel):
    name: str
    category: str
    impact_value: str
    unit: str = "USD"
    narrative: str = ""


class EarningsBridgeRequestDTO(BaseModel):
    ticker: str
    period: str
    as_of_date: Optional[str] = None
    revenue_reported: str
    revenue_consensus: str
    eps_reported: str
    eps_consensus: str
    revenue_unit: str = "USD_M"
    eps_unit: str = "USD"
    ebit_margin_reported: Optional[str] = None
    ebit_margin_consensus: Optional[str] = None
    revenue_drivers: Optional[List[EarningsBridgeDriverDTO]] = None
