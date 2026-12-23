"""HTTP routes for the US stock screener."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from api.auth import require_session
from api.dependencies import get_equity_screener_service
from application.equity.screener_service import EquityScreenerService, ScreenerUnavailableError
from schemas.screener_schemas import RecipeName, ScreenerRankingDTO, ScreenerRefreshDTO

router = APIRouter(prefix="/api/screener", tags=["screener"], dependencies=[Depends(require_session)])


@router.get(
    "/us",
    response_model=ScreenerRankingDTO,
    responses={202: {"model": ScreenerRankingDTO, "description": "The first ranking is still being built"}},
)
def get_us_ranking(
    response: Response,
    recipe: RecipeName = Query("quality"),
    sector: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=50),
    service: EquityScreenerService = Depends(get_equity_screener_service),
) -> ScreenerRankingDTO:
    """จัดอันดับหุ้นสหรัฐตามสูตรที่เลือก เทียบภายใน sector เดียวกัน"""
    try:
        ranking = service.get_ranking(recipe, sector=sector, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ScreenerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if ranking["status"] == "building":
        response.status_code = status.HTTP_202_ACCEPTED
    return ScreenerRankingDTO.model_validate(ranking)


@router.post("/us/refresh", response_model=ScreenerRefreshDTO, status_code=status.HTTP_202_ACCEPTED)
def refresh_us_ranking(
    service: EquityScreenerService = Depends(get_equity_screener_service),
) -> ScreenerRefreshDTO:
    """สร้างอันดับใหม่เบื้องหลัง"""
    return ScreenerRefreshDTO(started=service.start_refresh())
