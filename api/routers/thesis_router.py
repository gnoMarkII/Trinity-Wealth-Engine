"""REST Router for Structured Theses, Falsifiers & As-Of Research Queries."""
from __future__ import annotations

from decimal import Decimal
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status

from api.auth import require_session
from api.dependencies import get_thesis_service
from api.schemas.thesis import (
    CreateThesisRequestDTO,
    EnterFigureRequestDTO,
    RuleReadingDTO,
    ThesisClaimDTO,
)
from application.thesis.thesis_service import ThesisApplicationService
from core.logger import get_logger
from core.security import validate_ticker
from core.thesis.evidence_taxonomy import EvidenceTier
from core.thesis.metrics import QuarterFigure, RuleReading
from core.thesis.models import CatalystEvent, FalsifierRule
from api.routers.thesis.router_catalyst import router as catalyst_router

logger = get_logger(__name__)

router = APIRouter(prefix="/api/thesis", tags=["thesis"], dependencies=[Depends(require_session)])
router.include_router(catalyst_router)


@router.get("/{ticker}", response_model=Optional[ThesisClaimDTO])
def get_active_thesis(
    ticker: str,
    service: ThesisApplicationService = Depends(get_thesis_service),
) -> Optional[ThesisClaimDTO]:
    """Retrieves the current active thesis claim for a ticker."""
    try:
        clean = validate_ticker(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))
    claim = service.get_active_thesis(clean)
    if not claim:
        return None
    return ThesisClaimDTO(**claim.to_dict())


def _reading_dto(reading: RuleReading) -> RuleReadingDTO:
    figure = reading.figure
    return RuleReadingDTO(
        falsifier_id=reading.falsifier.falsifier_id,
        metric_name=reading.falsifier.metric_name,
        state="unchecked" if reading.breached is None else "breached" if reading.breached else "ok",
        value=None if reading.value is None else f"{reading.value:f}",
        unit=reading.falsifier.unit,
        period=figure.period if figure else None,
        period_end=figure.period_end.isoformat() if figure else None,
        source=figure.source if figure else None,
        source_url=figure.source_url if figure else None,
        note=reading.note,
        can_enter=reading.can_enter,
    )


@router.get("/{ticker}/readings", response_model=List[RuleReadingDTO])
def get_rule_readings(
    ticker: str,
    service: ThesisApplicationService = Depends(get_thesis_service),
) -> List[RuleReadingDTO]:
    """What each rule of the active thesis is checked against; raises no alerts."""
    try:
        return [_reading_dto(r) for r in service.read_rules(validate_ticker(ticker))]
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))


@router.post("/{ticker}/figures", response_model=List[RuleReadingDTO])
def enter_company_figure(
    ticker: str,
    req: EnterFigureRequestDTO,
    service: ThesisApplicationService = Depends(get_thesis_service),
) -> List[RuleReadingDTO]:
    """Saves a figure the company published and returns the rules as they now read."""
    try:
        clean = validate_ticker(ticker)
        value = req.value * (10**9 if req.in_billions else 1)
        figure = QuarterFigure(value, req.period.strip(), req.period_end, "กรอกเอง", req.source_url)
        service.record_figure(clean, req.metric_name, figure)
        return [_reading_dto(r) for r in service.read_rules(clean)]
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))


@router.post("/{ticker}", response_model=ThesisClaimDTO)
def record_or_revise_thesis(
    ticker: str,
    req: CreateThesisRequestDTO,
    service: ThesisApplicationService = Depends(get_thesis_service),
) -> ThesisClaimDTO:
    """Records a new thesis or appends a revision to the append-only ledger."""
    try:
        falsifiers = [
            FalsifierRule(
                falsifier_id=f.falsifier_id,
                metric_name=f.metric_name,
                operator=f.operator,
                threshold_value=Decimal(f.threshold_value),
                unit=f.unit,
                period_basis=f.period_basis,
                invalidation_impact=f.invalidation_impact,
                narrative_explanation=f.narrative_explanation,
            )
            for f in req.falsifiers
        ]
        catalysts = [
            CatalystEvent(
                catalyst_id=c.catalyst_id,
                event_name=c.event_name,
                expected_date_str=c.expected_date_str,
                confidence_window_days=c.confidence_window_days,
                source_locator=c.source_locator,
                status=c.status,
                observed_date_str=c.observed_date_str,
            )
            for c in req.catalysts
        ]
        tier = EvidenceTier(req.evidence_tier.upper()) if req.evidence_tier.upper() in EvidenceTier.__members__ else EvidenceTier.DOCUMENTED

        if req.prior_claim_id:
            record = service.revise_thesis(
                ticker=ticker,
                claim_statement=req.claim_statement,
                falsifiers=falsifiers,
                catalysts=catalysts,
                evidence_tier=tier,
                author_role=req.author_role,
                prior_claim_id=req.prior_claim_id,
                as_of_utc=req.as_of_utc,
            )
        else:
            record = service.record_new_thesis(
                ticker=ticker,
                claim_statement=req.claim_statement,
                falsifiers=falsifiers,
                catalysts=catalysts,
                evidence_tier=tier,
                author_role=req.author_role,
                as_of_utc=req.as_of_utc,
            )
        return ThesisClaimDTO(**record.to_dict())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Failed to record thesis for %s: %s", ticker, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to record thesis due to an internal error.",
        )

