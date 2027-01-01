from decimal import Decimal
import pytest

from tools.portfolio.domain.calculations import (
    validate_reconciliation_invariant,
    _replay_symbol_trades,
)
from tools.portfolio.domain.models import TradeFeeBreakdown


def test_reconciliation_happy_path_buy():
    # Buy 10.5 shares @ 150.25 = 1577.625 -> rounded gross = 1577.63
    # Commission: 1.50, VAT: 0.11, Other: 0.05 -> Total fees: 1.66
    # Net: 1577.63 + 1.66 = 1579.29
    fees = TradeFeeBreakdown(
        commission=Decimal("1.50"),
        vat=Decimal("0.11"),
        other_fees=Decimal("0.05"),
        fee_currency="USD",
    )
    ok, msg = validate_reconciliation_invariant(
        units=Decimal("10.5"),
        price=Decimal("150.25"),
        gross_amount=Decimal("1577.63"),
        fees=fees,
        net_amount=Decimal("1579.29"),
        action="BUY",
    )
    assert ok is True, msg


def test_reconciliation_happy_path_sell():
    # Sell 5 shares @ 200.00 = 1000.00
    # Fees: 2.00
    # Net: 1000.00 - 2.00 = 998.00
    fees = TradeFeeBreakdown(
        commission=Decimal("2.00"),
        vat=Decimal("0.00"),
        other_fees=Decimal("0.00"),
        fee_currency="THB",
    )
    ok, msg = validate_reconciliation_invariant(
        units=Decimal("5"),
        price=Decimal("200.00"),
        gross_amount=Decimal("1000.00"),
        fees=fees,
        net_amount=Decimal("998.00"),
        action="SELL",
    )
    assert ok is True, msg


def test_reconciliation_line_item_mismatch_fails():
    # Units * price = 100, but gross reported is 110
    ok, msg = validate_reconciliation_invariant(
        units=Decimal("10"),
        price=Decimal("10.00"),
        gross_amount=Decimal("110.00"),
        fees=Decimal("0.00"),
        net_amount=Decimal("110.00"),
        action="BUY",
    )
    assert ok is False
    assert "Line-item mismatch" in msg


def test_reconciliation_statement_fee_mismatch_fails():
    # Gross = 100, fees = 5, but net reported is 108 instead of 105
    ok, msg = validate_reconciliation_invariant(
        units=Decimal("10"),
        price=Decimal("10.00"),
        gross_amount=Decimal("100.00"),
        fees=Decimal("5.00"),
        net_amount=Decimal("108.00"),
        action="BUY",
    )
    assert ok is False
    assert "Statement mismatch" in msg


def test_replay_with_net_amount_includes_fees():
    # BUY AAPL: 10 units @ 150.00, Gross = 1500.00, Net_Amount = 1515.00 (with $15 fees)
    trades = [
        {
            "Transaction_ID": "tx_1",
            "Timestamp": "2026-09-01 10:00:00",
            "Symbol": "AAPL",
            "Action": "BUY",
            "Units": "10",
            "Price": "150.00",
            "Currency": "USD",
            "FX_Rate": "35.00",
            "Gross_Amount": "1500.00",
            "Net_Amount": "1515.00",
        }
    ]
    updated, units_held, avg_cost, pnl = _replay_symbol_trades(trades, "AAPL", "USD")
    assert units_held == 10.0
    # Avg cost should reflect 1515.00 / 10 = 151.50
    assert avg_cost == 151.50


def test_replay_non_destructive_void_nets_to_zero():
    # BUY 10 units @ 100, then VOID_BUY referencing tx_1
    trades = [
        {
            "Transaction_ID": "tx_1",
            "Timestamp": "2026-09-01 10:00:00",
            "Symbol": "MSFT",
            "Action": "BUY",
            "Units": "10",
            "Price": "100.00",
            "Net_Amount": "1005.00",
        },
        {
            "Transaction_ID": "tx_2",
            "Timestamp": "2026-09-01 11:00:00",
            "Symbol": "MSFT",
            "Action": "VOID_BUY",
            "Units": "10",
            "Price": "100.00",
            "Net_Amount": "1005.00",
            "Related_Transaction_ID": "tx_1",
        },
    ]
    updated, units_held, avg_cost, pnl = _replay_symbol_trades(trades, "MSFT", "USD")
    assert units_held == 0.0
    assert avg_cost == 0.0
    assert len(updated) == 2
    assert updated[0]["Cost_THB"] == "0.00"
    assert updated[1]["Cost_THB"] == "0.00"
