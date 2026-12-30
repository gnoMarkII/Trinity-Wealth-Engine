"""HTTP routes of the net worth page. Every change answers with the new totals."""
from contextlib import contextmanager
from datetime import date
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException, status

from api.auth import require_session
from api.dependencies import get_net_worth_service
from api.error_mapping import handle_domain_exceptions
from api.schemas.net_worth import (
    AddGoldDTO,
    AddNetWorthItemDTO,
    CloseNetWorthItemDTO,
    DescribeNetWorthItemDTO,
    GoldWeightDTO,
    NetWorthDTO,
    NetWorthItemAmountDTO,
    NetWorthItemDTO,
)
from application.net_worth.ports import GoldPriceUnavailableError
from application.net_worth.service import ItemNotFoundError, NetWorthReport, NetWorthService
from core.portfolio.net_worth import ItemLine

router = APIRouter(prefix="/api/net-worth", tags=["net-worth"], dependencies=[Depends(require_session)])


@contextmanager
def _errors() -> Iterator[None]:
    with handle_domain_exceptions():
        try:
            yield
        except ItemNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except GoldPriceUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="ดึงราคารับซื้อทองไม่ได้ตอนนี้ ลองใหม่อีกครั้ง"
            ) from exc


def _item(line: ItemLine) -> NetWorthItemDTO:
    item = line.item
    return NetWorthItemDTO(
        item_id=item.item_id, kind=item.kind, name=item.name, category=item.category,
        amounts=list(item.amounts), latest=item.latest, closed_on=item.closed_on, out_of_date=line.out_of_date,
    )


def _dto(report: NetWorthReport) -> NetWorthDTO:
    worth, history = report.worth, report.history
    return NetWorthDTO(
        net_thb=worth.net_thb, assets_thb=worth.assets_thb, debts_thb=worth.debts_thb,
        is_complete=worth.is_complete, unreadable=worth.unreadable,
        portfolios=worth.portfolios, access=worth.access, items=[_item(line) for line in worth.items],
        gold_price=report.gold_price,
        months=history.points if history else None,
        change_thb=history.change_thb if history and worth.is_complete else None,
    )


@router.get("", response_model=NetWorthDTO)
def get_net_worth(service: NetWorthService = Depends(get_net_worth_service)) -> NetWorthDTO:
    """ยอดรวมของทุกพอร์ตกับรายการที่กรอกเอง จากยอดที่บันทึกไว้ ไม่ดึงราคาใหม่"""
    with _errors():
        return _dto(service.get())


@router.post("/items", response_model=NetWorthDTO)
def add_item(payload: AddNetWorthItemDTO, service: NetWorthService = Depends(get_net_worth_service)) -> NetWorthDTO:
    with _errors():
        return _dto(service.add_item(payload.kind, payload.name, payload.category, payload.amount_thb, payload.day))


@router.post("/gold", response_model=NetWorthDTO)
def add_gold(payload: AddGoldDTO, service: NetWorthService = Depends(get_net_worth_service)) -> NetWorthDTO:
    """ทองรูปพรรณ 96.5% ใส่เป็นน้ำหนัก มูลค่าคิดจากราคารับซื้อของสมาคมค้าทองคำ"""
    with _errors():
        return _dto(service.add_gold(payload.name, payload.gold_baht))


@router.put("/items/{item_id}/gold", response_model=NetWorthDTO)
def set_gold(
    item_id: str, payload: GoldWeightDTO, service: NetWorthService = Depends(get_net_worth_service)
) -> NetWorthDTO:
    with _errors():
        return _dto(service.set_gold(item_id, payload.gold_baht))


@router.put("/items/{item_id}", response_model=NetWorthDTO)
def describe_item(
    item_id: str, payload: DescribeNetWorthItemDTO, service: NetWorthService = Depends(get_net_worth_service)
) -> NetWorthDTO:
    with _errors():
        return _dto(service.describe_item(item_id, payload.name, payload.category))


@router.delete("/items/{item_id}", response_model=NetWorthDTO)
def delete_item(item_id: str, service: NetWorthService = Depends(get_net_worth_service)) -> NetWorthDTO:
    with _errors():
        return _dto(service.delete_item(item_id))


@router.put("/items/{item_id}/closed", response_model=NetWorthDTO)
def close_item(
    item_id: str, payload: CloseNetWorthItemDTO, service: NetWorthService = Depends(get_net_worth_service)
) -> NetWorthDTO:
    with _errors():
        return _dto(service.set_closed(item_id, payload.closed_on))


@router.put("/items/{item_id}/amounts/{day}", response_model=NetWorthDTO)
def set_amount(
    item_id: str, day: date, payload: NetWorthItemAmountDTO, service: NetWorthService = Depends(get_net_worth_service)
) -> NetWorthDTO:
    with _errors():
        return _dto(service.set_amount(item_id, day, payload.amount_thb))


@router.delete("/items/{item_id}/amounts/{day}", response_model=NetWorthDTO)
def remove_amount(item_id: str, day: date, service: NetWorthService = Depends(get_net_worth_service)) -> NetWorthDTO:
    with _errors():
        return _dto(service.remove_amount(item_id, day))
