"""Regression (review 2026-12-16, A4): USD ledger rows must carry a market FX rate."""
from __future__ import annotations

import importlib.util
from decimal import Decimal
from pathlib import Path

import pytest

from tools.portfolio.domain.calculations import _replay_symbol_trades
from tools.portfolio.domain.models import TradeFeeBreakdown, TradeImportItem
from tools.portfolio.services.batch_trade_import_service import BatchTradeImportService


def _rows(buy_fx="30", sell_fx="36"):
    return [
        {"Transaction_ID": "a", "Timestamp": "2025-01-01", "Action": "BUY", "Units": "10", "Price": "100", "FX_Rate": buy_fx},
        {"Transaction_ID": "b", "Timestamp": "2025-02-01", "Action": "SELL", "Units": "5", "Price": "120", "FX_Rate": sell_fx},
    ]


def test_usd_replay_without_fx_fails_closed():
    with pytest.raises(ValueError, match="no valid FX_Rate"):
        _replay_symbol_trades(_rows(buy_fx=""), "X", "USD")
    with pytest.raises(ValueError, match="no valid FX_Rate"):
        _replay_symbol_trades(_rows(sell_fx="0"), "X", "USD")


def test_usd_replay_with_fx_records_thb_cost():
    rows, units, avg, realized = _replay_symbol_trades(_rows(), "X", "USD")
    assert rows[0]["Cost_THB"] == "30000.00"
    assert units == 5.0 and avg == 100.0
    # C1: THB cost at buy FX 30 -> sale at FX 36 includes the currency gain.
    # price part (120-100)*5*36 = 3,600 + FX part 100*5*(36-30) = 3,000 = 6,600
    assert realized == 6600.0
    sell = next(r for r in rows if r["Action"] == "SELL")
    assert sell["Realized_PnL_THB"] == "6600.00"
    assert sell["Realized_FX_PnL_THB"] == "3000.00"
    assert sell["Cost_THB"] == "15000.00"


def test_voided_usd_row_without_fx_is_ignored():
    rows = _rows() + [
        {"Transaction_ID": "c", "Timestamp": "2025-03-01", "Action": "BUY", "Units": "1", "Price": "1"},
        {"Transaction_ID": "d", "Timestamp": "2025-03-02", "Action": "VOID_BUY", "Related_Transaction_ID": "c"},
    ]
    _, units, _, _ = _replay_symbol_trades(rows, "X", "USD")
    assert units == 5.0


def test_thb_replay_needs_no_fx():
    rows = [{"Transaction_ID": "a", "Timestamp": "2025-01-01", "Action": "BUY", "Units": "100", "Price": "30"}]
    _, units, _, _ = _replay_symbol_trades(rows, "PTT", "THB")
    assert units == 100.0


# --- batch import enrichment --------------------------------------------------

class _Fx:
    def __init__(self, rate=33.43, source="historical"):
        self.rate, self.source, self.calls = rate, source, []

    def fetch_fx_rate(self, date_str=None, fallback_rate=None):
        self.calls.append(date_str)
        return self.rate, self.source


def _item(exchange_rate=None):
    return TradeImportItem(
        item_id="i1",
        trade_date="2025-04-30",
        symbol="GOLD-99.99",
        action="BUY",
        units=Decimal("0.5"),
        price=Decimal("2641.54"),
        gross_amount=Decimal("1320.77"),
        fees=TradeFeeBreakdown(fee_currency="USD"),
        net_amount=Decimal("1320.77"),
        currency="USD",
        exchange_rate=exchange_rate,
        confirmation_no="R1",
        order_id="R1",
        source="ARR_GOLD",
        fingerprint="fp1",
        cash_adjusted=False,
    )


def test_batch_import_fills_historical_fx_for_usd_items():
    fx = _Fx()
    svc = BatchTradeImportService(repo=None, price_provider=fx)
    item = _item()
    svc._ensure_usd_exchange_rates([item])
    assert item.exchange_rate == Decimal("33.43")
    assert fx.calls == ["2025-04-30"]


def test_batch_import_keeps_supplied_fx():
    fx = _Fx()
    svc = BatchTradeImportService(repo=None, price_provider=fx)
    item = _item(exchange_rate=Decimal("34.1"))
    svc._ensure_usd_exchange_rates([item])
    assert item.exchange_rate == Decimal("34.1") and fx.calls == []


@pytest.mark.parametrize("provider", [_Fx(source="fallback"), None])
def test_batch_import_rejects_usd_items_without_market_fx(provider):
    svc = BatchTradeImportService(repo=None, price_provider=provider)
    with pytest.raises(ValueError, match="USDTHB"):
        svc._ensure_usd_exchange_rates([_item()])


# --- backfill script selection ------------------------------------------------

def _backfill_module():
    path = Path("scripts/backfill_usd_fx_rates.py").resolve()
    spec = importlib.util.spec_from_file_location("backfill_usd_fx_rates", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_backfill_selects_only_active_usd_trades_missing_fx():
    rows = [
        {"Transaction_ID": "a", "Currency": "USD", "Action": "BUY", "FX_Rate": ""},
        {"Transaction_ID": "b", "Currency": "USD", "Action": "SELL", "FX_Rate": "32.1"},
        {"Transaction_ID": "c", "Currency": "USD", "Action": "BUY", "FX_Rate": ""},
        {"Transaction_ID": "d", "Currency": "USD", "Action": "VOID_BUY", "Related_Transaction_ID": "c"},
        {"Transaction_ID": "e", "Currency": "THB", "Action": "BUY", "FX_Rate": ""},
        {"Transaction_ID": "f", "Currency": "USD", "Action": "BUY", "FX_Rate": "0"},
    ]
    assert [r["Transaction_ID"] for r in _backfill_module().find_rows_missing_fx(rows)] == ["a", "f"]
