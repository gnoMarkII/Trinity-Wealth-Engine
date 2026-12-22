"""The review dates a holding by its real purchases and pairs the P/E paid with the average cost."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from application.equity.position_review_service import PositionReviewApplicationService
from core.equity_analytics.trailing_pe import ReportedEpsHistory
from core.portfolio.open_position import OpenPurchase, open_purchases


def _trade(day, action, units, symbol="ACME"):
    return {"Timestamp": f"{day} 12:00:00", "Action": action, "Units": str(units), "Symbol": symbol}


def _open(trades, held):
    return [(p.day.isoformat(), p.units) for p in open_purchases(trades, "ACME", Decimal(str(held)))]


def test_a_closed_position_does_not_date_the_current_one():
    trades = [_trade("2026-11-12", "BUY", 2), _trade("2025-01-30", "BUY", 1), _trade("2025-05-13", "SELL", 1),
              _trade("2024-01-01", "BUY", 9, symbol="OTHER")]
    assert _open(trades, 2) == [("2026-11-12", Decimal("2"))]


def test_partial_sale_reduces_every_purchase_in_proportion():
    trades = [_trade("2025-01-01", "BUY", 3), _trade("2025-02-01", "BUY", 1), _trade("2025-03-01", "SELL", 2)]
    assert _open(trades, 2) == [("2025-01-01", Decimal("1.5")), ("2025-02-01", Decimal("0.5"))]


@pytest.mark.parametrize("trades", [
    [], [_trade("2025-01-01", "BUY", 1)], [_trade("not a date", "BUY", 5)], [_trade("2025-01-01", "BUY", "x")],
])
def test_log_that_does_not_explain_the_holding_gives_no_dates(trades):
    assert _open(trades, 5) == []


def _eps_history():
    # Trailing EPS is 4 before 2025-06-01 and 8 once four later quarters are out.
    days = [date(2024, 1, 15) + timedelta(days=91 * i) for i in range(11)]
    return [(day, 1.0 if day < date(2025, 6, 1) else 2.0) for day in days]


def test_purchase_pe_weights_eps_by_units():
    history = ReportedEpsHistory([(day, Decimal(str(eps))) for day, eps in _eps_history()])
    early, late = date(2025, 2, 1), date(2026, 6, 1)
    assert (history.trailing_eps(early), history.trailing_eps(late)) == (Decimal("4"), Decimal("8"))
    buys = [OpenPurchase(early, Decimal("3")), OpenPurchase(late, Decimal("1"))]
    assert history.purchase_pe(buys, Decimal("100")) == Decimal("20")  # 100 / ((3*4 + 1*8) / 4)
    assert history.purchase_pe([OpenPurchase(date(2020, 1, 1), Decimal("1"))], Decimal("100")) is None


def _review(trades, units=4):
    start = datetime(2025, 9, 1, tzinfo=timezone.utc)
    candles = [SimpleNamespace(timestamp=(start + timedelta(days=i)).timestamp() * 1000, close=200.0) for i in range(300)]
    holding = SimpleNamespace(symbol="ACME", units=units, avg_cost_usd=100.0, unrealized_pnl_percent=100.0, market_value_thb=1.0)
    state = SimpleNamespace(summary=SimpleNamespace(total_value_thb=100.0), holdings=[holding])
    return PositionReviewApplicationService(
        ohlcv_service=SimpleNamespace(get_ohlcv=lambda *a, **k: SimpleNamespace(candles=candles)),
        fundamentals_provider=SimpleNamespace(get_stock_profile=lambda _s: {"reported_eps": _eps_history()}),
        portfolio_reader=lambda portfolio_id, refresh_prices: state,
        trade_reader=lambda portfolio_id: trades,
    ).run_position_review("ACME")


def test_review_shows_purchase_dates_and_the_pe_paid():
    report = _review([_trade("2025-02-01", "BUY", 3), _trade("2026-06-01", "BUY", 1)])
    then = report.then_vs_now
    assert report.holding_summary["entry_date"] == "2025-02-01"
    assert (then.then_date, then.then_price, then.then_pe) == ("2 purchases since 2025-02-01", 100.0, 20.0)
    assert then.what_was_true_then.startswith("Bought at an average of $100.00 at 20.0x P/E")

    single = _review([_trade("2025-02-01", "BUY", 4)]).then_vs_now
    assert (single.then_date, single.period_label) == ("2025-02-01", "Purchase (2025-02-01)")


def test_review_says_when_the_purchase_date_is_unknown():
    report = _review([_trade("2025-02-01", "BUY", 1)])
    assert report.holding_summary["entry_date"] is None
    assert report.then_vs_now.then_date == "Purchase date unknown"
    assert report.then_vs_now.then_price == 100.0 and report.then_vs_now.then_pe is None
    assert any("purchase date is unknown" in gap for gap in report.honest_gaps)
