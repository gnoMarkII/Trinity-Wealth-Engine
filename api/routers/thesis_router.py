"""REST Router for Structured Theses, Falsifiers & As-Of Research Queries."""
from __future__ import annotations

from decimal import Decimal
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Body, Depends, HTTPException, Query, status

from api.auth import require_session
from api.dependencies import get_thesis_service, get_thesis_synthesis_service
from api.schemas.thesis import (
    BatchSynthesizeRequestDTO,
    CatalystEventDTO,
    CreateThesisRequestDTO,
    EarningsBridgeDriverDTO,
    EarningsBridgeRequestDTO,
    FalsifierRuleDTO,
    SynthesizeThesisRequestDTO,
    ThesisClaimDTO,
    WatchdogScanResponseDTO,
)
from application.thesis.thesis_service import ThesisApplicationService
from application.thesis.thesis_synthesis_service import ThesisSynthesisApplicationService
from core.equity_analytics.earnings_bridge import DriverCategory, EarningsBridgeEngine, EarningsDriver
from core.logger import get_logger
from core.security import validate_ticker
from core.thesis.evidence_taxonomy import EvidenceTier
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


@router.get("/{ticker}/as-of", response_model=Optional[ThesisClaimDTO])
def get_thesis_as_of(
    ticker: str,
    as_of_utc: str = Query(..., description="Historical ISO-8601 UTC timestamp"),
    service: ThesisApplicationService = Depends(get_thesis_service),
) -> Optional[ThesisClaimDTO]:
    """Time-travel query: returns the active thesis in effect at a historical point in time."""
    try:
        clean = validate_ticker(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))
    claim = service.get_thesis_as_of(ticker=clean, as_of_utc=as_of_utc)
    if not claim:
        return None
    return ThesisClaimDTO(**claim.to_dict())


@router.post("/evaluate", response_model=WatchdogScanResponseDTO)
def evaluate_watchdog_scan(
    ticker: Optional[str] = Query(default=None),
    service: ThesisApplicationService = Depends(get_thesis_service),
) -> WatchdogScanResponseDTO:
    """Manually triggers watchdog evaluation for active theses."""
    try:
        exceptions = service.run_watchdog_scan(ticker=ticker)
        return WatchdogScanResponseDTO(
            exceptions_detected=len(exceptions),
            exceptions=[e.to_dict() for e in exceptions],
        )
    except Exception as exc:
        logger.exception("Watchdog evaluation failed for ticker=%s: %s", ticker, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Watchdog evaluation failed due to an internal error.",
        )


@router.post("/synthesize/{ticker}")
def synthesize_thesis_for_ticker(
    ticker: str,
    req: SynthesizeThesisRequestDTO = Body(default_factory=SynthesizeThesisRequestDTO),
    service: ThesisSynthesisApplicationService = Depends(get_thesis_synthesis_service),
) -> Dict[str, Any]:
    """Synthesizes structured thesis and 3-pillar falsifiers for a ticker."""
    try:
        return service.synthesize_thesis_for_ticker(
            ticker=ticker,
            dry_run=req.dry_run,
            custom_stop_loss=req.custom_stop_loss,
            custom_growth_floor=req.custom_growth_floor,
            custom_margin_floor=req.custom_margin_floor,
            author_role=req.author_role,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Failed to synthesize thesis for %s: %s", ticker, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to synthesize thesis due to an internal error.",
        )


@router.post("/batch-synthesize")
def batch_synthesize_portfolio_theses(
    req: BatchSynthesizeRequestDTO = Body(default_factory=BatchSynthesizeRequestDTO),
    service: ThesisSynthesisApplicationService = Depends(get_thesis_synthesis_service),
) -> Dict[str, Any]:
    """Batch-synthesizes theses for all uncovered assets in the portfolio."""
    try:
        return service.batch_synthesize_portfolio_theses(
            portfolio_id=req.portfolio_id,
            dry_run=req.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Batch thesis synthesis failed for portfolio=%s: %s", req.portfolio_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch thesis synthesis failed due to an internal error.",
        )


@router.post("/earnings-bridge")
def generate_earnings_bridge(
    req: EarningsBridgeRequestDTO = Body(...),
) -> Dict[str, Any]:
    """Calculates deterministic reported-vs-expected driver bridge with math invariant validation."""
    try:
        now_date = req.as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        drivers = []
        if req.revenue_drivers:
            for d in req.revenue_drivers:
                cat = DriverCategory(d.category.upper()) if d.category.upper() in DriverCategory.__members__ else DriverCategory.ONE_OFF_OTHER
                drivers.append(
                    EarningsDriver(
                        name=d.name,
                        category=cat,
                        impact_value=Decimal(str(d.impact_value)),
                        unit=d.unit,
                        narrative=d.narrative,
                    )
                )

        bridge = EarningsBridgeEngine.build_earnings_bridge(
            ticker=req.ticker,
            period=req.period,
            as_of_date=now_date,
            revenue_reported=Decimal(str(req.revenue_reported)),
            revenue_consensus=Decimal(str(req.revenue_consensus)),
            eps_reported=Decimal(str(req.eps_reported)),
            eps_consensus=Decimal(str(req.eps_consensus)),
            revenue_unit=req.revenue_unit,
            eps_unit=req.eps_unit,
            ebit_margin_reported=Decimal(str(req.ebit_margin_reported)) if req.ebit_margin_reported is not None else None,
            ebit_margin_consensus=Decimal(str(req.ebit_margin_consensus)) if req.ebit_margin_consensus is not None else None,
            revenue_drivers=drivers,
        )
        return bridge.to_dict()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Failed to generate earnings bridge for %s: %s", req.ticker, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate earnings bridge due to an internal error.",
        )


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

