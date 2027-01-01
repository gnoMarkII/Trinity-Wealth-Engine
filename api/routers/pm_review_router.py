"""REST Router for Institutional Morning PM Review & Daily Delta Briefings."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.auth import require_session
from api.dependencies import get_pm_review_service
from api.schemas.pm_review import (
    MorningReviewPacketDTO,
    PMSignoffRequestDTO,
    PMSignoffResponseDTO,
)
from core.logger import get_logger
from core.security import AuthenticatedPrincipal
from application.manager.pm_review_service import (
    PMReviewApplicationService,
    SignoffPersistenceUnavailable,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/manager/pm-review", tags=["pm-review"], dependencies=[Depends(require_session)])


@router.get("/today", response_model=MorningReviewPacketDTO)
def get_today_morning_packet(
    portfolio_id: str = Query(default="default"),
    service: PMReviewApplicationService = Depends(get_pm_review_service),
) -> MorningReviewPacketDTO:
    """Retrieves the 2-minute morning delta briefing packet for today."""
    try:
        packet = service.build_morning_packet(portfolio_id=portfolio_id)
        return MorningReviewPacketDTO(**packet.to_dict())
    except Exception as exc:
        logger.exception("Failed to assemble morning review packet for portfolio=%s: %s", portfolio_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to assemble morning review packet due to an internal error.",
        )


@router.post("/sign-off", response_model=PMSignoffResponseDTO)
def sign_off_morning_review(
    req: PMSignoffRequestDTO,
    user: AuthenticatedPrincipal = Depends(require_session),
    service: PMReviewApplicationService = Depends(get_pm_review_service),
) -> PMSignoffResponseDTO:
    """Records human PM sign-off and acknowledges exceptions with tamper-proof checksum."""
    principal_id = getattr(user, "subject_id", None)
    if not principal_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated principal is required for PM sign-off.",
        )
    try:
        result = service.sign_off(
            review_date=req.review_date,
            signed_off_by=str(principal_id),
            notes=req.notes,
            packet_sha256=req.packet_sha256,
            verified_sample_ids=req.verified_sample_ids,
            acknowledged_exception_ids=req.acknowledged_exception_ids,
            portfolio_id=req.portfolio_id,
        )
        return PMSignoffResponseDTO(**result)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(val_err),
        )
    except SignoffPersistenceUnavailable as persistence_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(persistence_err),
        )
    except Exception as exc:
        logger.exception("Failed to record PM review sign-off: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to record PM review sign-off due to an internal error.",
        )
