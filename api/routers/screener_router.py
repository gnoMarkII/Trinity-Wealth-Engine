"""HTTP routes for the US stock screener."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status

from api.auth import require_session
from api.dependencies import get_equity_screener_service, get_screener_follow_up_service, get_stock_buzz_service
from api.error_mapping import handle_domain_exceptions
from application.equity.screener_follow_up import AccountsUnavailableError, ScreenerFollowUpService
from application.equity.screener_service import EquityScreenerService, ScreenerUnavailableError
from application.equity.stock_buzz_service import BuzzUnavailableError, StockBuzzService
from application.portfolio.opportunity_service import FundHoldingsUnavailableError
from schemas.screener_schemas import (
    AccountsCheckDTO,
    FundHeldRankingDTO,
    PortfolioFitDTO,
    RecipeName,
    ScreenerRankingDTO,
    ScreenerRefreshDTO,
    StockBuzzDTO,
    WatchlistChangesDTO,
)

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


@router.get(
    "/us/fund-held",
    response_model=FundHeldRankingDTO,
    responses={202: {"model": FundHeldRankingDTO, "description": "The first ranking is still being built"}},
)
def get_fund_held_ranking(
    response: Response,
    recipe: RecipeName = Query("quality"),
    sector: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=50),
    portfolio_id: str = Query("default"),
    service: ScreenerFollowUpService = Depends(get_screener_follow_up_service),
) -> FundHeldRankingDTO:
    """อันดับเดิมของทั้งตลาด เฉพาะหุ้นที่กองทุนในพอร์ตถืออยู่ พร้อมหุ้นในกองทุนที่ไม่มีอันดับและเหตุผล"""
    try:
        with handle_domain_exceptions():
            ranking = service.fund_held_ranking(recipe, sector=sector, limit=limit, portfolio_id=portfolio_id)
    except (ScreenerUnavailableError, FundHoldingsUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if ranking["status"] == "building":
        response.status_code = status.HTTP_202_ACCEPTED
    return FundHeldRankingDTO.model_validate(ranking)


@router.get("/us/buzz", response_model=StockBuzzDTO)
def get_stock_buzz(service: StockBuzzService = Depends(get_stock_buzz_service)) -> StockBuzzDTO:
    """หุ้นสหรัฐที่คนพูดถึงมากบน Reddit ใน 24 ชั่วโมงล่าสุด ไม่เกี่ยวกับคะแนนของตัวสแกน"""
    try:
        return StockBuzzDTO.model_validate(service.current())
    except BuzzUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/us/portfolio-fit", response_model=PortfolioFitDTO)
def get_portfolio_fit(
    symbols: str = Query(..., max_length=600, description="Up to 50 symbols from the ranking, separated by commas"),
    portfolio_id: str = Query("default"),
    service: ScreenerFollowUpService = Depends(get_screener_follow_up_service),
) -> PortfolioFitDTO:
    """เทียบหุ้นในอันดับกับหลักลงทุน เพดานการถือ และสิ่งที่พอร์ตถืออยู่แล้วทั้งทางตรงและผ่านกองทุน"""
    with handle_domain_exceptions():
        return PortfolioFitDTO.model_validate(service.portfolio_fit(symbols.split(","), portfolio_id=portfolio_id))


@router.get("/us/watchlist-changes", response_model=WatchlistChangesDTO)
def get_watchlist_changes(
    portfolio_id: str = Query("default"),
    service: ScreenerFollowUpService = Depends(get_screener_follow_up_service),
) -> WatchlistChangesDTO:
    """หุ้นใน Watchlist ที่คัดมาจากสูตร เปลี่ยนไปอย่างไรนับจากวันที่เพิ่ม"""
    try:
        with handle_domain_exceptions():
            return WatchlistChangesDTO.model_validate(service.watchlist_changes(portfolio_id=portfolio_id))
    except ScreenerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/us/{symbol}/verify", response_model=AccountsCheckDTO)
def check_accounts(
    symbol: str = Path(..., pattern=r"^[A-Z0-9.\-]{1,12}$"),
    service: ScreenerFollowUpService = Depends(get_screener_follow_up_service),
) -> AccountsCheckDTO:
    """เทียบงบที่ใช้จัดอันดับกับงบที่บริษัทยื่นต่อ SEC (ครั้งแรกของแต่ละบริษัทอาจใช้เวลานาน)"""
    try:
        return AccountsCheckDTO.model_validate(service.check_accounts(symbol))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AccountsUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
