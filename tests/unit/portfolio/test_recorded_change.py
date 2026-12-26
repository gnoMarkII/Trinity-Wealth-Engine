"""Daily profit must never count money put in or taken out as a gain or a loss."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from tools.archivist.vault_paths import VaultPaths
from tools.portfolio.domain import calculations
from tools.portfolio.domain.models import Holding, PortfolioState
from tools.portfolio.domain.recorded_change import money_from_outside_thb
from tools.portfolio.services.cash_flow_service import PortfolioCashFlowService
from tools.portfolio.services.performance_service import PortfolioPerformanceService
from tools.portfolio.transaction_store import PortfolioTransactionStore

DAY = date(2026, 3, 10)


def _payload(units: dict[str, float], rows: list[dict] = (), income: list[float] = (), price: float = 10.0) -> dict[str, Any]:
    return {
        "state": {
            "holdings": [{"symbol": s, "units": u, "current_price_thb": price} for s, u in units.items()],
            "income_records": [{"amount_thb": a} for a in income],
        },
        "ledger_rows": list(rows),
    }


def _row(tx: str, action: str, symbol: str, units: str, net: str, **extra: str) -> dict[str, str]:
    return {
        "Transaction_ID": tx, "Timestamp": "2026-03-09 12:00:00", "Action": action, "Symbol": symbol, "Units": units,
        "Price": "10", "Net_Amount": net, "Currency": "THB", "Cash_Adjusted": "YES", "FX_Rate": "", **extra,
    }


def _money(before: dict, after: dict, flows: list[dict] = ()):
    return money_from_outside_thb(before, after, recorded_on=DAY, cash_flows=flows)


OLD = _row("t0", "BUY", "FUND-A", "100", "1000")


def test_prices_notes_and_document_numbers_are_not_money():
    before = _payload({"FUND-A": 100, "CASH_THB": 500}, [OLD], price=10)
    after = _payload({"FUND-A": 100, "CASH_THB": 500}, [{**OLD, "Notes": "new", "Confirmation_No": "X1"}], price=12)
    assert _money(before, after) == 0


def test_a_trade_paid_from_the_portfolio_cash_brings_nothing_in():
    before = _payload({"CASH_THB": 500.0, "CASH_USD": 300.0})
    after = _payload(
        {"CASH_THB": 300.0, "CASH_USD": 200.0, "FUND-A": 20, "ABC": 2},
        [_row("t1", "BUY", "FUND-A", "20", "200"), _row("t2", "BUY", "ABC", "2", "100", Currency="USD")],
    )
    assert _money(before, after) == 0


def test_a_trade_paid_from_outside_is_money_in_and_a_sale_is_money_out():
    before = _payload({"FUND-A": 100, "CASH_THB": 500}, [OLD])
    outside = {"Cash_Adjusted": "NO"}
    bought = _payload({"FUND-A": 100, "FUND-B": 40, "CASH_THB": 500}, [OLD, _row("t1", "BUY", "FUND-B", "40", "40000", **outside)])
    assert _money(before, bought) == Decimal("40000.00")
    # Sold and gone from the list
    sold = _payload({"CASH_THB": 500}, [OLD, _row("t1", "SELL", "FUND-A", "100", "1250.50", **outside)])
    assert _money(before, sold) == Decimal("-1250.50")
    usd = _row("t1", "BUY", "ABC", "2", "100", Currency="USD", FX_Rate="33.5", **outside)
    assert _money(before, _payload({"FUND-A": 100, "ABC": 2, "CASH_THB": 500}, [OLD, usd])) == Decimal("3350.00")
    assert _money(before, _payload({"FUND-A": 100, "ABC": 2, "CASH_THB": 500}, [OLD, {**usd, "FX_Rate": ""}])) is None


def test_income_is_a_gain_and_a_deposit_is_left_to_its_own_record():
    before = _payload({"CASH_THB": 500}, income=[10])
    assert _money(before, _payload({"CASH_THB": 540}, income=[10, 40])) == 0
    # A confirmed dividend goes to the cash it was paid in, or nowhere when the balance had it already
    dividend = {"amount_thb": 70, "cash_currency": "USD", "cash_amount": 2}
    paid = _payload({"CASH_THB": 500, "CASH_USD": 2}, income=[10])
    paid["state"]["income_records"].append(dividend)
    assert _money(before, paid) == 0
    paid["state"]["income_records"][-1] = {**dividend, "cash_amount": 0}
    assert _money(before, paid) is None
    # ...then the money owed is gone without a gain or a loss: it came in when the balance was typed in
    paid["state"]["holdings"] = before["state"]["holdings"]
    assert _money(before, paid) == Decimal("-70.00")
    after = _payload({"CASH_THB": 1500}, income=[10])
    assert _money(before, after) is None
    assert _money(before, after, [{"currency": "THB", "amount_native_decimal": "1000.00"}]) == 0
    assert _money(before, after, [{"currency": "THB", "amount_native_decimal": "900.00"}]) is None


@pytest.mark.parametrize(
    "after",
    [
        _payload({"FUND-A": 120, "CASH_THB": 500}, [OLD]),  # units typed in by hand
        _payload({"FUND-A": 90, "CASH_THB": 500}, [{**OLD, "Units": "90"}]),  # trade corrected
        _payload({"CASH_THB": 1500}, []),  # trade removed
        _payload({"CASH_THB": 1500}, [OLD, _row("v1", "VOID_BUY", "FUND-A", "100", "1000")]),  # trade cancelled
        _payload({"FUND-A": 100, "CASH_THB": 500}, [OLD, _row("t1", "BUY", "FUND-B", "5", "50")]),  # does not add up
        _payload(  # an old round trip brings a gain that is not of these days
            {"FUND-A": 100, "CASH_THB": 500},
            [OLD, *(_row(t, a, "Z", "5", n, Cash_Adjusted="NO", Timestamp="2025-05-01") for t, a, n in [("a", "BUY", "50"), ("b", "SELL", "90")])],
        ),
        {"state": {"holdings": [{"units": 5}]}},  # unreadable
    ],
)
def test_what_is_not_explained_stays_unknown(after):
    assert _money(_payload({"FUND-A": 100, "CASH_THB": 500}, [OLD]), after) is None


class _Repo:
    """A portfolio in the real event store, without files."""

    def __init__(self, store: PortfolioTransactionStore) -> None:
        self.store = store
        self.rows: list[dict] = []
        self.state = PortfolioState(
            name="Test", last_updated="2026-03-10T00:00:00Z", fx_rates={"USDTHB": 35.0},
            holdings=[
                Holding(symbol="CASH_THB", asset_type="Cash", units=1000.0),
                Holding(symbol="FUND-A", asset_type="Fund", units=100.0, avg_cost_thb=10.0, current_price_thb=10.0),
            ],
        )
        self.list_cash_flow_events = store.list_cash_flow_events
        self.state_snapshots_between = store.state_snapshots_between

    def unit_of_work(self, _pid):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def load_state(self):
        return self.state

    def commit(self, state, _change=None, **related):
        self.store.append_state("default", state.model_dump(mode="json"), ledger_rows=self.rows, **related)

    def read_trade_log(self, portfolio_id):
        return self.rows

    def performance_provenance(self, pid):
        return {"source_state_sequence": self.store.latest_sequence(pid), "source_state_sha256": "x"}


def test_a_recorded_day_knows_its_money_after_price_updates_and_an_outside_purchase(tmp_path: Path):
    repo = _Repo(PortfolioTransactionStore(vault_paths=VaultPaths(tmp_path / "memories"), runtime_root=tmp_path / "rt"))
    saved: list[dict] = []
    history = MagicMock()
    history.read_history.side_effect = lambda **_: list(saved)
    history.upsert_snapshot.side_effect = lambda _pid, row: saved.append(row)
    service = PortfolioPerformanceService(repo, history, MagicMock())
    record = lambda: service.record_performance_snapshot(refresh_prices=False)  # noqa: E731

    record()
    assert saved[-1]["Flow_Coverage_Status"] == "MISSING_FLOW_HISTORY"  # nothing to compare with

    for price in (11.0, 12.0):  # several price updates before the next record
        repo.state.holdings[1].current_price_thb = price
        repo.commit(repo.state)
    record()
    assert (saved[-1]["Flow_Coverage_Status"], saved[-1]["Net_External_Flow_THB"]) == ("COMPLETE", "0.00")

    today = saved[-1]["Date"]
    repo.rows = [_row("t1", "BUY", "FUND-A", "50", "600", Cash_Adjusted="NO", Timestamp=today)]
    repo.state.holdings[1].units = 150.0
    repo.commit(repo.state)
    record()
    assert (saved[-1]["Flow_Coverage_Status"], saved[-1]["Net_External_Flow_THB"]) == ("COMPLETE", "600.00")
    assert Decimal(saved[-1]["Total_NAV"]) - Decimal(saved[-2]["Total_NAV"]) == 600

    repo.state.holdings[1].units = 175.0  # typed in by hand
    repo.commit(repo.state)
    record()
    assert saved[-1]["Flow_Coverage_Status"] == "MISSING_FLOW_HISTORY"
    record()
    assert saved[-1]["Flow_Coverage_Status"] == "COMPLETE"  # known again from here on


@pytest.mark.parametrize("already_in_cash", [False, True])
def test_confirming_a_dividend_is_neither_profit_nor_loss(tmp_path: Path, monkeypatch, already_in_cash):
    monkeypatch.setattr(calculations, "DIVIDENDS_CONFIRMED_FROM", "2000-01-01")
    repo = _Repo(PortfolioTransactionStore(vault_paths=VaultPaths(tmp_path / "memories"), runtime_root=tmp_path / "rt"))
    repo.state.holdings.append(Holding(
        symbol="ABC", asset_type="Stock", units=10.0, avg_cost_usd=20.0, current_price_usd=20.0, dividend_source="synced",
        dividend_rounds=[{
            "symbol": "ABC", "ex_date": "2026-01-05", "pay_date": "2026-01-20", "dps": 0.5, "currency": "USD",
            "units_held": 10, "status": "upcoming", "gross_native": 5.0, "net_native": 4.25, "gross_thb": 175.0,
            "tax_rate": 0.15, "net_thb": 148.75, "fx_rate": 35.0,
        }],
    ))
    saved: list[dict] = []
    history = MagicMock()
    history.read_history.side_effect = lambda **_: list(saved)
    history.upsert_snapshot.side_effect = lambda _pid, row: saved.append(row)
    service = PortfolioPerformanceService(repo, history, MagicMock())

    repo.commit(repo.state)
    service.record_performance_snapshot(refresh_prices=False)
    assert saved[-1]["Accrued_Dividend_Receivable_THB"] == "148.75"
    PortfolioCashFlowService(repo=repo, price_provider=None, journal_provider=None).confirm_dividend(
        "ABC", "2026-01-05", already_in_cash=already_in_cash
    )
    service.record_performance_snapshot(refresh_prices=False)
    assert (saved[-1]["Accrued_Dividend_Receivable_THB"], saved[-1]["Flow_Coverage_Status"]) == ("0.00", "COMPLETE")
    change = Decimal(saved[-1]["Economic_NAV_THB"]) - Decimal(saved[-2]["Economic_NAV_THB"])
    assert change - Decimal(saved[-1]["Net_External_Flow_THB"]) == 0
