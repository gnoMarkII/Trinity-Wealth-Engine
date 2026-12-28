"""HTTP routes for the simulated stock league."""
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status

from api.auth import require_session
from api.dependencies import get_arena_service
from application.arena.ports import SeasonConflictError
from application.arena.service import ArenaService
from schemas.arena_schemas import (
    ArenaCalendarDTO,
    ArenaContestantDTO,
    ArenaEventsDTO,
    ArenaGuessedDTO,
    ArenaGuessRequest,
    ArenaHistoryDTO,
    ArenaNewsDTO,
    ArenaNewsRequest,
    ArenaOverviewDTO,
    ArenaReadinessRequest,
    ArenaReviewDTO,
    ArenaSettlementDTO,
    ArenaSettlementRequest,
    ArenaStartedDTO,
    ArenaStartRequest,
    ArenaStockTrailDTO,
    ArenaTalkDTO,
    ArenaTrailDTO,
)

router = APIRouter(prefix="/api/arena", tags=["arena"], dependencies=[Depends(require_session)])


def _wake_worker(request: Request) -> None:
    """There is none when the league is switched off or left to the Windows task."""
    worker = getattr(request.app.state, "arena_worker", None)
    if worker is not None:
        worker.wake()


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


@router.get("/history", response_model=ArenaHistoryDTO)
def get_history(service: ArenaService = Depends(get_arena_service)) -> ArenaHistoryDTO:
    """ฤดูกาล รอบ และผู้แข่งที่เปิดดูการตัดสินใจย้อนหลังได้"""
    return ArenaHistoryDTO.model_validate(service.history())


@router.get("/history/{season_id}/rounds/{number}/{contestant_id}", response_model=ArenaTrailDTO)
def get_decision_trail(
    season_id: int = Path(..., ge=1),
    number: int = Path(..., ge=1, le=100),
    contestant_id: str = Path(..., pattern=r"^[a-z\-]{1,40}$"),
    service: ArenaService = Depends(get_arena_service),
) -> ArenaTrailDTO:
    """ผู้แข่งหนึ่งรายเลือกพอร์ตของรอบหนึ่งอย่างไร ตั้งแต่ข้อมูลที่เห็นจนถึงผล"""
    try:
        return ArenaTrailDTO.model_validate(service.decision_trail(season_id, number, contestant_id))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/history/{season_id}/stocks/{contestant_id}/{symbol}", response_model=ArenaStockTrailDTO)
def get_stock_trail(
    season_id: int = Path(..., ge=1),
    contestant_id: str = Path(..., pattern=r"^[a-z\-]{1,40}$"),
    symbol: str = Path(..., pattern=r"^[A-Z0-9.\-]{1,12}$"),
    service: ArenaService = Depends(get_arena_service),
) -> ArenaStockTrailDTO:
    """เรื่องของหุ้นหนึ่งตัวกับผู้แข่งหนึ่งราย ทุกรอบของฤดูกาล"""
    try:
        return ArenaStockTrailDTO.model_validate(service.stock_trail(season_id, contestant_id, symbol))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/review", response_model=ArenaReviewDTO)
def get_review(service: ArenaService = Depends(get_arena_service)) -> ArenaReviewDTO:
    """สรุปรอบที่จบแล้ว เหรียญ ที่มาของผลตอบแทน ข้อมูลเล่นย้อนหลัง และหอเกียรติยศ"""
    return ArenaReviewDTO.model_validate(service.review())


@router.get("/calendar", response_model=ArenaCalendarDTO)
def get_calendar(
    month: str | None = Query(None, pattern=r"^20[2-9]\d-(0[1-9]|1[0-2])$"), service: ArenaService = Depends(get_arena_service)
) -> ArenaCalendarDTO:
    """วันเริ่มและจบรอบ วันหยุดตลาด และวันที่ควรเปิด backend ไว้ของเดือนหนึ่ง"""
    return ArenaCalendarDTO.model_validate(service.calendar(month))


@router.post("/run", status_code=status.HTTP_202_ACCEPTED)
def run_now(http: Request, service: ArenaService = Depends(get_arena_service)) -> Response:
    """ให้งานเบื้องหลังตรวจสนามทันที ไม่ต้องรอรอบถัดไป"""
    if not service.is_playing():
        raise HTTPException(status_code=409, detail="ไม่มีฤดูกาลที่กำลังแข่ง")
    _wake_worker(http)
    return Response(status_code=status.HTTP_202_ACCEPTED)


@router.post("/readiness", status_code=status.HTTP_202_ACCEPTED)
def see_to_data(request: ArenaReadinessRequest, http: Request, service: ArenaService = Depends(get_arena_service)) -> Response:
    """เมื่อข้อมูลก่อนเลือกหุ้นไม่ครบ สั่งดึงใหม่เฉพาะส่วน หรือให้ผู้แข่งไปต่อด้วยข้อมูลเท่าที่มี"""
    try:
        service.see_to_data(request.step, request.fetch_again)
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    _wake_worker(http)
    return Response(status_code=status.HTTP_202_ACCEPTED)


@router.get("/events", response_model=ArenaEventsDTO)
def get_events(service: ArenaService = Depends(get_arena_service)) -> ArenaEventsDTO:
    """เหตุการณ์ระหว่างเดือน ใครปรับพอร์ตอย่างไร ผลที่ตามมา และสรุปสัปดาห์ล่าสุด"""
    return ArenaEventsDTO.model_validate(service.events())


@router.post("/events", response_model=ArenaNewsDTO, status_code=status.HTTP_202_ACCEPTED)
def announce_event(
    request: ArenaNewsRequest, http: Request, service: ArenaService = Depends(get_arena_service)
) -> ArenaNewsDTO:
    """ประกาศข่าวให้ผู้แข่งทุกราย งานเบื้องหลังเป็นผู้ให้ตอบ"""
    try:
        made = service.announce(request.title.strip(), request.detail.strip(), request.link)
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _wake_worker(http)
    return ArenaNewsDTO(title=made.title, made_at=made.made_at)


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
def start_season(
    request: ArenaStartRequest, http: Request, service: ArenaService = Depends(get_arena_service)
) -> ArenaStartedDTO:
    """เริ่มฤดูกาล งานเบื้องหลังเป็นผู้เปิดรอบแรก"""
    try:
        season = service.start_season(request.practice)
    except SeasonConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    _wake_worker(http)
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
