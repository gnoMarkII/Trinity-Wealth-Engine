"""Management credibility (earnings-call promise ledger) as a scorecard input: penalty only.

Architecture Layer: core/equity_analytics (pure domain).

Broken or quietly dropped promises are informative; kept promises mostly reflect conservative
guidance (INTC kept 23 lowered targets), so a high score adds nothing. Only a score with enough
resolved promises (confidence Medium or High) from a recent call is used, and only below the
threshold, where it becomes a management-guidance item that pulls the expectations pillar down.
"""
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Optional

PENALTY_THRESHOLD = Decimal("70")
PENALTY_SLOPE = Decimal("2")
NEUTRAL_SCORE = Decimal("50")
USABLE_CONFIDENCE = frozenset({"Medium", "High"})
MAX_LATEST_CALL_AGE_DAYS = 200  # two quarterly calls missed -> the ledger no longer describes today


@dataclass(frozen=True)
class CredibilityAssessment:
    credibility: Optional[float]
    confidence: Optional[str]
    penalty_score: Optional[float]  # management-guidance item (0-100), None when not applied
    status: str  # "penalty" | "no_penalty" | "low_confidence" | "stale" | "unavailable"


def assess_management_credibility(
    credibility: Optional[float],
    confidence: Optional[str],
    latest_call_date: Optional[date],
    today: date,
) -> CredibilityAssessment:
    """Score below 70 with Medium+ confidence -> item = 50 - 2 x (70 - score), floored at 0."""
    if credibility is None:
        return CredibilityAssessment(None, confidence, None, "unavailable")
    if latest_call_date is None or (today - latest_call_date).days > MAX_LATEST_CALL_AGE_DAYS:
        return CredibilityAssessment(credibility, confidence, None, "stale")
    if confidence not in USABLE_CONFIDENCE:
        return CredibilityAssessment(credibility, confidence, None, "low_confidence")
    cred = Decimal(str(credibility))
    if cred >= PENALTY_THRESHOLD:
        return CredibilityAssessment(credibility, confidence, None, "no_penalty")
    item = max(Decimal("0"), NEUTRAL_SCORE - PENALTY_SLOPE * (PENALTY_THRESHOLD - cred))
    return CredibilityAssessment(
        credibility, confidence, float(item.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)), "penalty",
    )
