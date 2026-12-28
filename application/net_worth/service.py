"""Adds up every portfolio as saved with the assets and debts typed in. It never changes a portfolio."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable, Optional, Sequence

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
from core.portfolio.net_worth_history import MonthlyWorth, Track, by_month, coop_amounts, item_track
from core.portfolio.price_age import bangkok_day
from core.portfolio.security_identity import is_coop
from tools.portfolio.domain.calculations import active_trade_rows
from tools.portfolio.domain.history_rebuild import REBUILT_ID_PREFIX

log = logging.getLogger(__name__)


_LONGEST_NAME = 80
_LARGEST_AMOUNT = Decimal("1000000000000")


class ItemNotFoundError(LookupError):
    """No such asset or debt, or no amount on that day."""


@dataclass(frozen=True)
class NetWorthReport:
    worth: NetWorth
    # None when the past could not be read, or today's total is short of a portfolio
    history: Optional[MonthlyWorth]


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

    def get(self) -> NetWorthReport:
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
        today, items = self._today(), self._items.items()
        worth = add_up(read, today, unreadable, items)
        return NetWorthReport(worth, None if unreadable else self._history(worth, items, today))

    def _history(self, worth: NetWorth, items: Sequence[NetWorthItem], today: date) -> Optional[MonthlyWorth]:
        tracks = [item_track(item) for item in items]
        # Every portfolio is recorded daily since then; earlier values were worked out for some of them only
        start = today
        try:
            for line in worth.portfolios:
                recorded, since = self._recorded(line.portfolio_id, today)
                tracks.append(Track(line.name, "asset", [*recorded, DatedAmount(today, line.value_thb)]))
                start = min(start, since)
        except Exception:
            log.exception("[NET WORTH] | past values not read | no monthly chart")
            return None
        return by_month(tracks, start, today)

    def _recorded(self, portfolio_id: str, today: date) -> tuple[list[DatedAmount], date]:
        """A portfolio's worth on each day before today, and the first day it was recorded as it happened."""
        rows = sorted(
            self._portfolios.get_structured_performance_history(portfolio_id=portfolio_id),
            key=lambda row: (row["Date"], int(row["Revision"] or 0)),
        )
        by_day = {date.fromisoformat(row["Date"]): Decimal(str(row["Total_NAV_THB"])) for row in rows}
        since = min(
            (date.fromisoformat(r["Date"]) for r in rows if not str(r["Snapshot_ID"] or "").startswith(REBUILT_ID_PREFIX)),
            default=today,
        )
        amounts = [DatedAmount(day, value) for day, value in by_day.items() if day < today]
        first = amounts[0].day if amounts else today
        return self._before_records(portfolio_id, first) + amounts, since

    def _before_records(self, portfolio_id: str, first: date) -> list[DatedAmount]:
        """Cooperative shares can be valued before the first record; a portfolio with anything else cannot."""
        trades = active_trade_rows(list(self._portfolios.get_structured_trades_log(portfolio_id=portfolio_id)))
        if not all(is_coop(t.get("Asset_Type")) for t in trades):
            return []
        return coop_amounts(
            (
                (
                    date.fromisoformat(str(t["Timestamp"])[:10]),
                    t["Symbol"],
                    Decimal(str(t["Units"])) * (-1 if str(t["Action"]).upper() == "SELL" else 1),
                    Decimal(str(t["Price"])),
                )
                for t in trades
            ),
            before=first,
        )

    def add_item(self, kind: ItemKind, name: str, category: str, amount_thb: Decimal, day: date) -> NetWorthReport:
        first = DatedAmount(self._past_day(day), _money(amount_thb))
        self._items.add(NetWorthItem(uuid.uuid4().hex, kind, self._free_name(name), _category(kind, category), (first,)))
        return self.get()

    def describe_item(self, item_id: str, name: str, category: str) -> NetWorthReport:
        item = self._find(item_id)
        self._items.describe(item_id, self._free_name(name, besides=item_id), _category(item.kind, category))
        return self.get()

    def set_amount(self, item_id: str, day: date, amount_thb: Decimal) -> NetWorthReport:
        """The amount as of a day; a second one for the same day corrects the first."""
        if self._find(item_id).closed_on is not None:
            raise ValueError("รายการนี้ปิดแล้ว เปิดใหม่ก่อนจึงใส่ยอดได้")
        self._items.set_amount(item_id, self._past_day(day), _money(amount_thb))
        return self.get()

    def remove_amount(self, item_id: str, day: date) -> NetWorthReport:
        amounts = self._find(item_id).amounts
        if all(a.day != day for a in amounts):
            raise ItemNotFoundError("ไม่มียอดของวันนั้น")
        if len(amounts) == 1:
            raise ValueError("เหลือยอดเดียว ลบไม่ได้ ถ้าใส่ผิดให้แก้ยอดหรือลบทั้งรายการ")
        self._items.remove_amount(item_id, day)
        return self.get()

    def set_closed(self, item_id: str, day: Optional[date]) -> NetWorthReport:
        """Stop counting an item from a day on, such as a car sold or a debt paid off; None opens it again."""
        item = self._find(item_id)
        if day is None:
            self._free_name(item.name, besides=item_id)
        elif self._past_day(day) < item.latest.day:
            raise ValueError("วันที่ปิดต้องไม่ก่อนวันที่ของยอดล่าสุด")
        self._items.set_closed(item_id, day)
        return self.get()

    def delete_item(self, item_id: str) -> NetWorthReport:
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
