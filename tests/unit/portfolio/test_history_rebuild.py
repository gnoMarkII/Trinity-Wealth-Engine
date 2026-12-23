"""Rebuilding the performance history from trades and closing prices."""
import csv
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.portfolio.adapters.markdown.paths import _PERFORMANCE_LOG_HEADER, get_performance_filepath
from tools.portfolio.adapters.markdown.performance_adapter import MarkdownPerformanceAdapter
from tools.portfolio.domain.calculations import compute_realized_pnl_total
from tools.portfolio.domain.history_rebuild import PriceHistory, rebuild_history
from tools.portfolio.services.history_rebuild_service import HistoryRebuildService

FX = (("2026-01-01", D("30")), ("2026-01-07", D("32")))


def _trade(day, action, units, price, symbol="AAA", currency="THB", fx="", realized="", tx="", related=""):
    return {
        "Transaction_ID": tx or f"{symbol}-{day}-{action}", "Timestamp": f"{day}T12:00:00", "Symbol": symbol,
        "Action": action, "Units": units, "Price": price, "Currency": currency, "FX_Rate": fx,
        "Net_Amount": "", "Realized_PnL_THB": realized, "Related_Transaction_ID": related,
    }


def _closes(*pairs, kind="Stock", splits=()):
    return PriceHistory(kind, tuple((day, D(price)) for day, price in pairs), splits)


AAA = _closes(("2026-01-05", "10"), ("2026-01-06", "12"), ("2026-01-07", "15"), ("2026-01-08", "20"))
BUY = _trade("2026-01-05", "BUY", "100", "10")


def _by_day(result):
    return {row["Date"]: row for row in result.rows}


def test_a_day_counts_only_the_trades_and_closes_of_the_days_before():
    rows = _by_day(rebuild_history([BUY], {"AAA": AAA}, FX, date(2026, 1, 8)))

    assert list(rows) == ["2026-01-06", "2026-01-07", "2026-01-08"]
    assert [rows[d]["Total_NAV_THB"] for d in rows] == [D("1000"), D("1200"), D("1500")]
    assert rows["2026-01-06"]["Cutoff_UTC"] == "2026-01-05T23:00:00+00:00"


def test_selling_moves_profit_from_unsold_to_sold():
    sell = _trade("2026-01-07", "SELL", "40", "15", realized="200.00")
    rows = _by_day(rebuild_history([BUY, sell], {"AAA": AAA}, FX, date(2026, 1, 8)))

    before, after = rows["2026-01-07"], rows["2026-01-08"]
    assert (before["Unrealized_PnL"], before["Realized_PnL_Total"]) == (D("200"), D("0"))
    assert (after["Total_NAV_THB"], after["Total_Cost"]) == (D("900"), D("600"))
    assert (after["Unrealized_PnL"], after["Realized_PnL_Total"]) == (D("300"), D("200"))


def test_dollar_assets_use_the_rate_of_the_day_and_keep_the_cost_rate():
    buy = _trade("2026-01-05", "BUY", "2", "100", currency="USD", fx="31")
    prices = {"AAA": _closes(("2026-01-05", "100"))}
    rows = _by_day(rebuild_history([buy], prices, FX, date(2026, 1, 8)))

    assert rows["2026-01-06"]["Total_NAV_THB"] == D("6000")
    assert rows["2026-01-08"]["Total_NAV_THB"] == D("6400")
    assert rows["2026-01-08"]["Total_Cost"] == D("6200")


def test_reversed_trades_never_happened():
    phantom = _trade("2026-01-06", "BUY", "5000", "10", tx="P1")
    void = _trade("2026-01-08", "VOID_BUY", "5000", "10", tx="V1", related="P1")
    rows = _by_day(rebuild_history([BUY, phantom, void], {"AAA": AAA}, FX, date(2026, 1, 8)))
    assert rows["2026-01-08"]["Total_Cost"] == D("1000")


def test_known_cash_counts_from_the_day_after_it_was_recorded():
    rows = _by_day(rebuild_history([BUY], {"AAA": AAA}, FX, date(2026, 1, 8), {"2026-01-06": D("50")}))

    assert rows["2026-01-06"]["Cash_Balance"] == D("0")
    assert rows["2026-01-07"]["Cash_Balance"] == rows["2026-01-08"]["Cash_Balance"] == D("50")
    assert rows["2026-01-08"]["Total_NAV_THB"] == D("1550")
    assert rows["2026-01-08"]["Unrealized_PnL"] == D("500")
    assert rows["2026-01-08"]["Asset_Class_Values_THB"] == {"Cash": "50.00", "Stock": "1500.00"}


def test_a_new_fund_without_a_price_is_valued_at_the_trade_and_reported():
    result = rebuild_history([BUY], {"AAA": _closes(("2026-01-07", "15"))}, FX, date(2026, 1, 8))
    assert _by_day(result)["2026-01-06"]["Total_NAV_THB"] == D("1000")
    assert result.estimated == {"AAA": ["2026-01-06", "2026-01-07"]}


@pytest.mark.parametrize(
    "trades, prices, message",
    [
        ([BUY], {}, "no price history for AAA"),
        ([BUY], {"AAA": _closes(("2026-01-05", "10"), splits=("2026-01-07",))}, "split"),
        # Sold before the split: the closes of the holding period are restated all the same
        ([BUY, _trade("2026-01-06", "SELL", "100", "12")],
         {"AAA": _closes(("2026-01-05", "10"), splits=("2026-01-08",))}, "split"),
        ([_trade("2026-01-05", "PVD_SNAPSHOT", "10", "10")], {"AAA": AAA}, "statement"),
    ],
)
def test_refuses_what_prices_cannot_explain(trades, prices, message):
    with pytest.raises(ValueError, match=message):
        rebuild_history(trades, prices, FX, date(2026, 1, 9))


def test_a_split_before_the_first_purchase_is_fine():
    prices = {"AAA": _closes(("2026-01-05", "10"), splits=("2026-01-02",))}
    assert rebuild_history([BUY], prices, FX, date(2026, 1, 6)).rows


# ---------------------------------------------------------------- service and file


class _Prices:
    def fetch_closes(self, symbol, currency, start):
        return AAA

    def fetch_usd_thb(self, start):
        return FX


def _service(units=100, trades=(BUY,)):
    repo = SimpleNamespace(
        read_trade_log=lambda pid: list(trades),
        load_state=lambda pid: SimpleNamespace(
            holdings=[SimpleNamespace(symbol="AAA", units=units, asset_type="Stock", status="active")]
        ),
    )
    return HistoryRebuildService(repo, MarkdownPerformanceAdapter(), _Prices())


def _record(day, nav, cash="0.00", sequence="7"):
    MarkdownPerformanceAdapter().upsert_snapshot("default", {
        "Date": day, "Total_NAV_THB": nav, "Total_Cost": "1000.00", "Unrealized_PnL": "0.00",
        "Cash_Balance": cash, "Realized_PnL_YTD": "0.00", "Passive_Income_YTD": "0.00",
        "Cutoff_UTC": f"{day}T02:00:00Z", "Source_State_Sequence": sequence,
    })


@pytest.fixture
def recorded(tmp_vault):
    _record("2026-01-06", "9999.00", cash="25.00")
    _record("2026-01-08", "1500.00")
    path = get_performance_filepath("default")
    assert tmp_vault in path.parents
    return path


def test_preview_changes_nothing(recorded):
    before = recorded.read_bytes()
    result = _service().rebuild("default", date(2026, 1, 7), date(2026, 1, 1))
    assert result.rebuilt.rows[-1]["Total_NAV_THB"] == D("1225")
    assert result.backup is None
    assert recorded.read_bytes() == before
    assert not (recorded.parent / ".backups").exists()


def test_apply_replaces_old_days_keeps_later_ones_and_can_be_restored(recorded):
    before = recorded.read_bytes()
    result = _service().rebuild("default", date(2026, 1, 7), apply=True)

    rows = MarkdownPerformanceAdapter().read_history("default")
    assert [(r["Date"], r["Total_NAV_THB"]) for r in rows] == [
        ("2026-01-06", "1000.00"), ("2026-01-07", "1200.00"), ("2026-01-08", "1500.00"),
    ]
    assert rows[0]["Flow_Coverage_Status"] == "MISSING_FLOW_HISTORY"
    # The next snapshot continues from the kept one, and the kept one gains its realized total
    assert (rows[-1]["Source_State_Sequence"], rows[-1]["Realized_PnL_Total"]) == ("7", "0.00")
    assert max(rows, key=lambda r: r["Cutoff_UTC"])["Date"] == "2026-01-08"

    with open(result.backup, "rb") as saved:
        assert saved.read() == before
    MarkdownPerformanceAdapter().restore_history("default", Path(result.backup))
    assert recorded.read_bytes() == before


def test_apply_needs_a_later_snapshot_to_continue_from(recorded):
    before = recorded.read_bytes()
    with pytest.raises(ValueError, match="continue from"):
        _service().rebuild("default", date(2026, 1, 8), apply=True)
    assert recorded.read_bytes() == before


def test_refuses_when_trades_do_not_explain_the_holdings(recorded):
    with pytest.raises(ValueError, match="disagree on AAA"):
        _service(units=90).rebuild("default", date(2026, 1, 7))


def test_a_log_from_before_the_new_column_still_reads_and_grows(recorded):
    with recorded.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    old_header = [c for c in _PERFORMANCE_LOG_HEADER if c != "Realized_PnL_Total"]
    with recorded.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, old_header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    assert MarkdownPerformanceAdapter().read_history("default")[0]["Realized_PnL_Total"] is None
    _record("2026-01-09", "1600.00")
    assert [r["Total_NAV_THB"] for r in MarkdownPerformanceAdapter().read_history("default")] == [
        "9999.00", "1500.00", "1600.00",
    ]


def test_total_realized_adds_up_all_years_to_the_date():
    rows = [
        _trade("2025-03-01", "SELL", "1", "1", realized="100.00"),
        _trade("2026-01-05", "SELL", "1", "1", realized="-30.50"),
        _trade("2026-02-01", "SELL", "1", "1", realized="5.00"),
    ]
    assert compute_realized_pnl_total(rows, "2026-01-05") == D("69.50")
