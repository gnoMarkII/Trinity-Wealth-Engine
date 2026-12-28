"""Shares paid for without the portfolio's cash, such as from a salary: the deposit kept on record with the trade.

The trade itself never moves cash, and neither does its deposit, so the two cannot leave cash wrong.
"""
from __future__ import annotations

import hashlib
import uuid
from decimal import Decimal
from typing import Any, Callable, Mapping, Optional

from tools.portfolio.domain.constants import HISTORY_ONLY_FLOW
from tools.portfolio.ports.repository_port import PortfolioRepositoryPort


def paid_in_event(trade: Mapping[str, Any], reverses: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The deposit that paid for a baht purchase, or the entry that cancels an earlier one."""
    trade_id = str(trade["Transaction_ID"])
    day = str(trade["Timestamp"])[:10]
    amount = Decimal(str(trade["Net_Amount"]))
    key = f"trade-{trade_id}-{uuid.uuid4().hex}"
    if reverses is not None:
        day = str(reverses["payload"]["occurred_on"])
        amount = -Decimal(reverses["amount_native_decimal"])
        key = f"undo-{reverses['event_id']}"
    return {
        "event_type": "cash_flow_recorded",
        "payload": {
            "event_id": f"cashflow_{uuid.uuid4().hex}",
            "idempotency_key": key,
            "request_digest": hashlib.sha256(f"{key}|{day}|{amount}".encode("utf-8")).hexdigest(),
            "action": "deposit" if amount > 0 else "withdraw",
            "amount_native_decimal": str(amount),
            "currency": "THB",
            "fx_rate_to_thb_decimal": "1",
            "fx_source_id": "CURRENCY_IDENTITY",
            "amount_thb_decimal": str(amount),
            "occurred_at_utc": f"{day}T00:00:00Z",
            "occurred_on": day,
            "notes": f"หักจากเงินเดือน / ยอดยกมา: {trade['Symbol']}",
            "trade_id": trade_id,
            "reverses_event_id": reverses["event_id"] if reverses is not None else None,
            # The day's profit already counts the trade as money from outside; as a second flow it would count twice
            "flow_kind": HISTORY_ONLY_FLOW,
            "flow_coverage_status": "COMPLETE",
        },
    }


def paid_in_changes(
    repo: PortfolioRepositoryPort,
    portfolio_id: str,
    trades: list[dict],
    is_changed: Callable[[str], bool],
    corrected: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Events that cancel the deposits of the changed trades and record the one of a corrected trade anew.

    Args:
        trades: The ledger, for the names of the trades.
        is_changed: Whether the trade of this ID was cancelled, removed or corrected.
        corrected: The trade as it is now; left out when it no longer counts.
    """
    reader = getattr(repo, "cash_flow_events_since_reset", None)
    flows = reader(portfolio_id) if callable(reader) else []
    undone = {flow["payload"].get("reverses_event_id") for flow in flows}
    by_id = {str(row.get("Transaction_ID")): row for row in trades}
    events = []
    for flow in flows:
        trade_id = flow["payload"].get("trade_id")
        counts = flow["event_id"] not in undone and not flow["payload"].get("reverses_event_id")
        if counts and trade_id in by_id and is_changed(trade_id):
            events.append(paid_in_event(by_id[trade_id], reverses=flow))
            if corrected is not None:
                events.append(paid_in_event(corrected))
    return events
