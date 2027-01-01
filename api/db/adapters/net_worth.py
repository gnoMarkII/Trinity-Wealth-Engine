"""Items of the Net Worth page."""
from datetime import date
from decimal import Decimal
import sqlite3
from typing import Dict, List, Optional

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.net_worth_repository as net_worth_repo_dao
from application.net_worth.ports import NetWorthItemsPort
from core.portfolio.net_worth import DatedAmount, GoldPrice, NetWorthItem


class SqliteNetWorthItemsAdapter(_SqliteAdapterBase, NetWorthItemsPort):
    """Assets and debts typed in by the user. Each call is one transaction."""

    def items(self) -> List[NetWorthItem]:
        amounts: Dict[str, List[DatedAmount]] = {}
        with self._connection() as conn:
            for row in net_worth_repo_dao.amounts(conn):
                weight = Decimal(row["gold_baht"]) if row["gold_baht"] is not None else None
                amount = DatedAmount(date.fromisoformat(row["day"]), Decimal(row["amount_thb"]), weight)
                amounts.setdefault(row["item_id"], []).append(amount)
            rows = net_worth_repo_dao.items(conn)
        return [
            NetWorthItem(
                item_id=r["item_id"], kind=r["kind"], name=r["name"], category=r["category"],
                amounts=tuple(amounts[r["item_id"]]),
                closed_on=date.fromisoformat(r["closed_on"]) if r["closed_on"] else None,
            )
            for r in rows if r["item_id"] in amounts  # one added between the two reads waits for the next
        ]

    def add(self, item: NetWorthItem) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.insert_item(conn, item.item_id, item.kind, item.name, item.category)
            for amount in item.amounts:
                self._put(conn, item.item_id, amount)

    def describe(self, item_id: str, name: str, category: str) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.describe(conn, item_id, name, category)

    @staticmethod
    def _put(conn: sqlite3.Connection, item_id: str, amount: DatedAmount) -> None:
        weight = None if amount.gold_baht is None else str(amount.gold_baht)
        net_worth_repo_dao.put_amount(conn, item_id, amount.day.isoformat(), str(amount.amount_thb), weight)

    def set_amount(self, item_id: str, amount: DatedAmount) -> None:
        with self._connection(write=True) as conn:
            self._put(conn, item_id, amount)

    def gold_prices(self) -> List[GoldPrice]:
        with self._connection() as conn:
            return [GoldPrice(date.fromisoformat(r["day"]), Decimal(r["buy_thb"])) for r in net_worth_repo_dao.gold_prices(conn)]

    def record_gold_price(self, price: GoldPrice) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.put_gold_price(conn, price.day.isoformat(), str(price.buy_thb))

    def remove_amount(self, item_id: str, day: date) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.delete_amount(conn, item_id, day.isoformat())

    def set_closed(self, item_id: str, day: Optional[date]) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.set_closed(conn, item_id, day.isoformat() if day else None)

    def delete(self, item_id: str) -> None:
        with self._connection(write=True) as conn:
            net_worth_repo_dao.delete_item(conn, item_id)
