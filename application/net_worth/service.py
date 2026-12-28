"""Adds up every portfolio as saved with the assets and debts typed in. It never changes a portfolio."""
from __future__ import annotations

import logging
import uuid
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable, Optional

from application.net_worth.ports import NetWorthItemsPort, PortfoliosReaderPort
from core.market_calendar import BANGKOK_TZ
from core.portfolio.net_worth import (
    ASSET_CATEGORIES,
    DEBT_CATEGORIES,
    DatedAmount,
    ItemKind,
    NetWorth,
    NetWorthItem,
    OwnedAsset,
    OwnedPortfolio,
    add_up,
)
from core.portfolio.price_age import bangkok_day

log = logging.getLogger(__name__)


_LONGEST_NAME = 80
_LARGEST_AMOUNT = Decimal("1000000000000")


class ItemNotFoundError(LookupError):
    """No such asset or debt, or no amount on that day."""


def _today() -> date:
    return datetime.now(BANGKOK_TZ).date()


def _asset(holding: Any) -> OwnedAsset:
    statement = holding.pvd_valuation
    in_dollars = holding.current_price_usd is not None or holding.avg_cost_usd is not None
    return OwnedAsset(
        symbol=holding.symbol,
        asset_type=holding.asset_type,
        value_thb=Decimal(str(holding.market_value_thb)),
        currency="USD" if in_dollars else "THB",
        valued_on=statement.as_of_date if statement else bangkok_day(holding.price_as_of),
        has_price=holding.valuation_status != "MISSING_PRICE",
    )


class NetWorthService:
    def __init__(self, portfolios: PortfoliosReaderPort, items: NetWorthItemsPort, today: Callable[[], date] = _today) -> None:
        self._portfolios = portfolios
        self._items = items
        self._today = today

    def get(self) -> NetWorth:
        read: list[OwnedPortfolio] = []
        unreadable: list[str] = []
        for meta in self._portfolios.list_portfolios():
            try:
                state = self._portfolios.get_structured_portfolio_state(refresh_prices=False, portfolio_id=meta.id)
                held = [_asset(h) for h in state.holdings if h.status == "active" and h.units]
            except Exception:
                log.exception("[NET WORTH] | portfolio %s not read | total is short of it", meta.id)
                unreadable.append(meta.name)
                continue
            read.append(OwnedPortfolio(portfolio_id=meta.id, name=meta.name, assets=held))
        return add_up(read, self._today(), unreadable, self._items.items())

    def add_item(self, kind: ItemKind, name: str, category: str, amount_thb: Decimal, day: date) -> NetWorth:
        first = DatedAmount(self._past_day(day), _money(amount_thb))
        self._items.add(NetWorthItem(uuid.uuid4().hex, kind, self._free_name(name), _category(kind, category), (first,)))
        return self.get()

    def describe_item(self, item_id: str, name: str, category: str) -> NetWorth:
        item = self._find(item_id)
        self._items.describe(item_id, self._free_name(name, besides=item_id), _category(item.kind, category))
        return self.get()

    def set_amount(self, item_id: str, day: date, amount_thb: Decimal) -> NetWorth:
        """The amount as of a day; a second one for the same day corrects the first."""
        if self._find(item_id).closed_on is not None:
            raise ValueError("รายการนี้ปิดแล้ว เปิดใหม่ก่อนจึงใส่ยอดได้")
        self._items.set_amount(item_id, self._past_day(day), _money(amount_thb))
        return self.get()

    def remove_amount(self, item_id: str, day: date) -> NetWorth:
        amounts = self._find(item_id).amounts
        if all(a.day != day for a in amounts):
            raise ItemNotFoundError("ไม่มียอดของวันนั้น")
        if len(amounts) == 1:
            raise ValueError("เหลือยอดเดียว ลบไม่ได้ ถ้าใส่ผิดให้แก้ยอดหรือลบทั้งรายการ")
        self._items.remove_amount(item_id, day)
        return self.get()

    def set_closed(self, item_id: str, day: Optional[date]) -> NetWorth:
        """Stop counting an item from a day on, such as a car sold or a debt paid off; None opens it again."""
        item = self._find(item_id)
        if day is None:
            self._free_name(item.name, besides=item_id)
        elif self._past_day(day) < item.latest.day:
            raise ValueError("วันที่ปิดต้องไม่ก่อนวันที่ของยอดล่าสุด")
        self._items.set_closed(item_id, day)
        return self.get()

    def delete_item(self, item_id: str) -> NetWorth:
        """Take away an item entered by mistake, with every amount it had."""
        self._find(item_id)
        self._items.delete(item_id)
        return self.get()

    def _find(self, item_id: str) -> NetWorthItem:
        for item in self._items.items():
            if item.item_id == item_id:
                return item
        raise ItemNotFoundError("ไม่พบรายการนี้")

    def _free_name(self, name: str, besides: Optional[str] = None) -> str:
        clean = " ".join(name.split())
        if not clean or len(clean) > _LONGEST_NAME:
            raise ValueError(f"ชื่อต้องมี 1-{_LONGEST_NAME} ตัวอักษร")
        for item in self._items.items():
            if item.item_id != besides and item.closed_on is None and item.name.casefold() == clean.casefold():
                raise ValueError(f"มีรายการชื่อ '{clean}' อยู่แล้ว")
        return clean

    def _past_day(self, day: date) -> date:
        if day > self._today():
            raise ValueError("วันที่ต้องไม่อยู่ในอนาคต")
        return day


def _money(amount: Decimal) -> Decimal:
    if not amount.is_finite() or not 0 <= amount < _LARGEST_AMOUNT:
        raise ValueError("ยอดเงินต้องเป็นศูนย์ขึ้นไป")
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _category(kind: ItemKind, category: str) -> str:
    if category not in (ASSET_CATEGORIES if kind == "asset" else DEBT_CATEGORIES):
        raise ValueError("ประเภทไม่ตรงกับชนิดของรายการ")
    return category
