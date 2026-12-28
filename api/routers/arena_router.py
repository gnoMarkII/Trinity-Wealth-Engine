"""HTTP routes for the simulated stock league."""
from fastapi import APIRouter, Depends, HTTPException, Path, Response, status

from api.auth import require_session
from api.dependencies import get_arena_service
from application.arena.ports import SeasonConflictError
from application.arena.service import ArenaService
from schemas.arena_schemas import (
    ArenaContestantDTO,
    ArenaGuessedDTO,
    ArenaGuessRequest,
    ArenaOverviewDTO,
    ArenaSettlementDTO,
    ArenaSettlementRequest,
    ArenaStartedDTO,
    ArenaStartRequest,
    ArenaTalkDTO,
)

router = APIRouter(prefix="/api/arena", tags=["arena"], dependencies=[Depends(require_session)])


@router.get("", response_model=ArenaOverviewDTO)
def get_arena(service: ArenaService = Depends(get_arena_service)) -> ArenaOverviewDTO:
    """ฤดูกาลล่าสุด อันดับ และกราฟของสนามแข่งพอร์ตจำลอง"""
    return ArenaOverviewDTO.model_validate(service.overview())


@router.get("/contestants/{contestant_id}", response_model=ArenaContestantDTO)
def get_contestant(
    contestant_id: str = Path(..., pattern=r"^[a-z\-]{1,40}$"),
    service: ArenaService = Depends(get_arena_service),
) -> ArenaContestantDTO:
    """หุ้นที่ถือ เหตุผล และรายการซื้อขายจำลองของผู้แข่งหนึ่งราย"""
    try:
        return ArenaContestantDTO.model_validate(service.contestant(contestant_id))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/rounds/{number}/talk", response_model=ArenaTalkDTO)
def get_talk(
    number: int = Path(..., ge=1, le=100), service: ArenaService = Depends(get_arena_service)
) -> ArenaTalkDTO:
    """วงถกของผู้แข่ง AI ในรอบหนึ่ง ความเห็น และพอร์ตที่เปลี่ยนหลังถก"""
    try:
        return ArenaTalkDTO.model_validate(service.talk(number))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/predictions", response_model=ArenaGuessedDTO, status_code=status.HTTP_201_CREATED)
def add_prediction(request: ArenaGuessRequest, service: ArenaService = Depends(get_arena_service)) -> ArenaGuessedDTO:
    """ทายแชมป์ของรอบและคนที่จะแพ้ลิง ทายได้ครั้งเดียวก่อน 20:00 น. ของวันเริ่มรอบ"""
    try:
        guess = service.predict(request.round_number, request.champion, request.below_monkey)
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ArenaGuessedDTO(round_number=guess.round_number, champion=guess.champion, below_monkey=guess.below_monkey)


@router.post("/season", response_model=ArenaStartedDTO, status_code=status.HTTP_202_ACCEPTED)
def start_season(request: ArenaStartRequest, service: ArenaService = Depends(get_arena_service)) -> ArenaStartedDTO:
    """เริ่มฤดูกาล งานตั้งเวลาเป็นผู้เปิดรอบแรก"""
    try:
        season = service.start_season(request.practice)
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ArenaStartedDTO(season_id=season.id, practice=season.practice, first_month=season.first_month)


@router.post("/season/stop", status_code=status.HTTP_204_NO_CONTENT)
def stop_season(service: ArenaService = Depends(get_arena_service)) -> Response:
    """หยุดฤดูกาลทันที แข่งต่อไม่ได้อีก แต่ผลเดิมยังดูได้"""
    try:
        service.stop_season()
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/settlements", response_model=ArenaSettlementDTO, status_code=status.HTTP_202_ACCEPTED)
def settle_stock(
    request: ArenaSettlementRequest, service: ArenaService = Depends(get_arena_service)
) -> ArenaSettlementDTO:
    """ยืนยันราคาปิดบัญชีของหุ้นที่ไม่มีราคาแล้ว มีผลในวันทำการถัดไป"""
    try:
        settlement = service.settle(request.symbol, request.price, request.source.strip())
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ArenaSettlementDTO(symbol=settlement.symbol, effective_on=settlement.effective_on)
