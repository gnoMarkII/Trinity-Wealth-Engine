"""SQL for typed-in assets and debts. The caller owns the transaction. Amounts are kept as text."""
from __future__ import annotations

import sqlite3
from typing import List, Optional


def items(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return conn.execute("SELECT * FROM net_worth_items").fetchall()


def amounts(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return conn.execute("SELECT * FROM net_worth_amounts ORDER BY item_id, day").fetchall()


def insert_item(conn: sqlite3.Connection, item_id: str, kind: str, name: str, category: str) -> None:
    conn.execute(
        "INSERT INTO net_worth_items(item_id, kind, name, category) VALUES (?, ?, ?, ?)", (item_id, kind, name, category)
    )


def describe(conn: sqlite3.Connection, item_id: str, name: str, category: str) -> None:
    conn.execute("UPDATE net_worth_items SET name = ?, category = ? WHERE item_id = ?", (name, category, item_id))


def put_amount(conn: sqlite3.Connection, item_id: str, day: str, amount_thb: str, gold_baht: Optional[str]) -> None:
    conn.execute(
        "INSERT INTO net_worth_amounts(item_id, day, amount_thb, gold_baht) VALUES (?, ?, ?, ?)"
        " ON CONFLICT(item_id, day) DO UPDATE SET amount_thb = excluded.amount_thb, gold_baht = excluded.gold_baht",
        (item_id, day, amount_thb, gold_baht),
    )


def gold_prices(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    return conn.execute("SELECT day, buy_thb FROM net_worth_gold_prices ORDER BY day").fetchall()


def put_gold_price(conn: sqlite3.Connection, day: str, buy_thb: str) -> None:
    conn.execute(
        "INSERT INTO net_worth_gold_prices(day, buy_thb) VALUES (?, ?)"
        " ON CONFLICT(day) DO UPDATE SET buy_thb = excluded.buy_thb",
        (day, buy_thb),
    )


def delete_amount(conn: sqlite3.Connection, item_id: str, day: str) -> None:
    conn.execute("DELETE FROM net_worth_amounts WHERE item_id = ? AND day = ?", (item_id, day))


def set_closed(conn: sqlite3.Connection, item_id: str, day: Optional[str]) -> None:
    conn.execute("UPDATE net_worth_items SET closed_on = ? WHERE item_id = ?", (day, item_id))


def delete_item(conn: sqlite3.Connection, item_id: str) -> None:
    conn.execute("DELETE FROM net_worth_amounts WHERE item_id = ?", (item_id,))
    conn.execute("DELETE FROM net_worth_items WHERE item_id = ?", (item_id,))
