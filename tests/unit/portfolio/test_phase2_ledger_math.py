"""Phase 2 regression tests: realized YTD, backdated replay, edit fees, voided dividends, fee rounding, Decimal cash."""
import tempfile
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.domain.calculations import (
    active_trade_rows,
    allocate_document_fees_pro_rata,
    apply_cash_delta,
    compute_realized_pnl_ytd,
)
from tools.portfolio.domain.models import TradeFeeBreakdown, TradeImportItem, _now_iso
from tools.portfolio.services.batch_trade_import_service import BatchTradeImportService
from tools.portfolio.services.cash_flow_service import PortfolioCashFlowService
from tools.portfolio.services.ledger_service import PortfolioLedgerService
from tools.portfolio.services.trading_service import PortfolioTradingService


# ---------------------------------------------------------------- A7 fee rounding


@pytest.mark.parametrize(
    "grosses, fee",
    [
        ([0, 0, 0], "0.02"),
        ([0] * 6, "0.05"),
        ([0] * 100, "0.60"),
        ([0, 0], "0.01"),
        ([0, 0, 0], "10.00"),
        ([100, 200, 300], "0.02"),
        ([1, 1, 1], "1.00"),
    ],
)
def test_fee_allocation_always_sums_to_fee_and_never_negative(grosses, fee):
    allocated = allocate_document_fees_pro_rata(grosses, fee)
    assert sum(allocated) == Decimal(fee)
    assert all(a >= Decimal("0.00") for a in allocated)


# ---------------------------------------------------------------- A2 realized YTD


def test_realized_ytd_only_counts_current_year_and_active_rows():
    rows = [
        {"Transaction_ID": "a", "Timestamp": "2025-06-01 12:00:00", "Action": "SELL", "Realized_PnL_THB": "1000.00"},
        {"Transaction_ID": "b", "Timestamp": "2026-03-01 12:00:00", "Action": "SELL", "Realized_PnL_THB": "250.10"},
        {"Transaction_ID": "c", "Timestamp": "2026-04-01 12:00:00", "Action": "SELL", "Realized_PnL_THB": "-50.05"},
        {"Transaction_ID": "d", "Timestamp": "2026-05-01 12:00:00", "Action": "SELL", "Realized_PnL_THB": "999.00"},
        {"Transaction_ID": "v", "Timestamp": "2026-05-02 12:00:00", "Action": "VOID_SELL",
         "Related_Transaction_ID": "d", "Realized_PnL_THB": "0.00"},
    ]
    assert compute_realized_pnl_ytd(rows, "2026-12-17") == Decimal("200.05")
    assert compute_realized_pnl_ytd(rows, "2025-12-31") == Decimal("1000.00")
    assert compute_realized_pnl_ytd(rows, "2027-01-01") == 0.0


def test_active_trade_rows_drops_voided_pair():
    rows = [
        {"Transaction_ID": "a", "Action": "BUY"},
        {"Transaction_ID": "b", "Action": "BUY"},
        {"Transaction_ID": "r", "Action": "VOID_BUY", "Related_Transaction_ID": "a"},
    ]
    assert [r["Transaction_ID"] for r in active_trade_rows(rows)] == ["b"]


# ---------------------------------------------------------------- B1 Decimal cash


def test_apply_cash_delta_has_no_binary_float_drift():
    assert apply_cash_delta(0.1, Decimal("0.2")) == Decimal("0.30")
    assert apply_cash_delta(1000.10, -Decimal("999.90")) == Decimal("0.20")


# ---------------------------------------------------------------- A6 dividends ignore voided rows


def test_units_held_before_ex_date_ignores_voided_buy():
    rows = [
        {"Transaction_ID": "b1", "Symbol": "PTT", "Action": "BUY", "Units": "100", "Timestamp": "2026-01-10 12:00:00"},
        {"Transaction_ID": "v1", "Symbol": "PTT", "Action": "VOID_BUY", "Units": "100",
         "Related_Transaction_ID": "b1", "Timestamp": "2026-01-11 12:00:00"},
        {"Transaction_ID": "b2", "Symbol": "PTT", "Action": "BUY", "Units": "30", "Timestamp": "2026-01-12 12:00:00"},
    ]
    held = PortfolioCashFlowService._units_held_before(rows, "PTT", date(2026, 2, 1))
    assert held == 30.0


# ---------------------------------------------------------------- service fixtures


@pytest.fixture
def repo(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(Path(tmpdir)))
        yield MarkdownVaultRepositoryAdapter()


def _rows(repo):
    with repo.unit_of_work("default") as uow:
        return uow.read_trade_log_locked()


# ---------------------------------------------------------------- A3 backdated replay + A2 live path


def test_backdated_buy_replays_later_sell_realized(repo):
    cash_svc = PortfolioCashFlowService(repo=repo, price_provider=None)
    cash_svc.structured_manage_cash_flow(amount=10000, action="deposit", currency="THB")
    trading = PortfolioTradingService(repo=repo, price_provider=None, journal_provider=None)

    today = datetime.now().date()
    d_buy1 = (today - timedelta(days=30)).isoformat()
    d_backdated = (today - timedelta(days=20)).isoformat()
    d_sell = (today - timedelta(days=10)).isoformat()

    trading.structured_execute_trade("ABC", "Stock", "buy", 10, 100, currency="THB", date=d_buy1)
    trading.structured_execute_trade("ABC", "Stock", "sell", 5, 150, currency="THB", date=d_sell)
    sell_row = next(r for r in _rows(repo) if r["Action"] == "SELL")
    assert Decimal(sell_row["Realized_PnL_THB"]) == Decimal("250.00")  # (150-100)*5

    state = trading.structured_execute_trade("ABC", "Stock", "buy", 10, 50, currency="THB", date=d_backdated)

    rows = _rows(repo)
    sell_row = next(r for r in rows if r["Action"] == "SELL")
    # avg cost at the sell date is now (10*100 + 10*50) / 20 = 75 -> realized (150-75)*5
    assert Decimal(sell_row["Realized_PnL_THB"]) == Decimal("375.00")
    abc = next(h for h in state.holdings if h.symbol == "ABC")
    assert abc.units == pytest.approx(15.0)
    assert abc.avg_cost_thb == pytest.approx(75.0)
    assert state.summary.total_realized_profit_ytd == compute_realized_pnl_ytd(rows, _now_iso())


def test_backdated_sell_exceeding_units_at_that_time_is_rejected(repo):
    cash_svc = PortfolioCashFlowService(repo=repo, price_provider=None)
    cash_svc.structured_manage_cash_flow(amount=10000, action="deposit", currency="THB")
    trading = PortfolioTradingService(repo=repo, price_provider=None, journal_provider=None)
    today = datetime.now().date()

    trading.structured_execute_trade("XYZ", "Stock", "buy", 10, 100, currency="THB",
                                     date=(today - timedelta(days=5)).isoformat())
    with pytest.raises(ValueError):
        # Units existed only after the buy, so a sell dated earlier must fail the replay.
        trading.structured_execute_trade("XYZ", "Stock", "sell", 5, 120, currency="THB",
                                         date=(today - timedelta(days=10)).isoformat())
    assert len(_rows(repo)) == 1


# ---------------------------------------------------------------- A5 edit keeps fees + precision


def _thb_item_with_commission():
    return TradeImportItem(
        item_id="item_edit_1",
        trade_date="2026-03-01",
        symbol="KFUND",
        action="BUY",
        units=Decimal("100"),
        price=Decimal("10.00"),
        gross_amount=Decimal("1000.00"),
        fees=TradeFeeBreakdown(commission=Decimal("10.00"), vat=Decimal("0.00"),
                               other_fees=Decimal("0.00"), fee_currency="THB"),
        net_amount=Decimal("1010.00"),
        currency="THB",
        confirmation_no="CONF_EDIT",
        order_id="ORD_EDIT",
        source="MANUAL",
        fingerprint="fp_edit_1",
        cash_adjusted=True,
    )


def test_edit_transaction_keeps_fees_precision_and_moves_cash_by_net_delta(repo):
    state = BatchTradeImportService(repo=repo).execute_batch_import([_thb_item_with_commission()], "default")
    cash_before = next(h for h in state.holdings if h.symbol == "CASH_THB").units
    tx_id = _rows(repo)[0]["Transaction_ID"]

    state = PortfolioLedgerService(repo=repo).edit_transaction(tx_id, price=7.2325)

    row = _rows(repo)[0]
    assert row["Price"] == "7.2325"
    assert Decimal(row["Gross_Amount"]) == Decimal("723.25")
    assert Decimal(row["Commission"]) == Decimal("10.00")
    assert Decimal(row["Net_Amount"]) == Decimal("733.25")
    cash_after = next(h for h in state.holdings if h.symbol == "CASH_THB").units
    # BUY net fell by 1010.00 - 733.25 = 276.75, so that much cash comes back.
    assert Decimal(str(cash_after)) - Decimal(str(cash_before)) == Decimal("276.75")


def test_edit_transaction_does_not_move_cash_for_non_cash_adjusted_row(repo):
    item = _thb_item_with_commission().model_copy(update={"cash_adjusted": False})
    state = BatchTradeImportService(repo=repo).execute_batch_import([item], "default")
    cash_before = next((h.units for h in state.holdings if h.symbol == "CASH_THB"), 0.0)
    tx_id = _rows(repo)[0]["Transaction_ID"]

    state = PortfolioLedgerService(repo=repo).edit_transaction(tx_id, price=8)

    cash_after = next((h.units for h in state.holdings if h.symbol == "CASH_THB"), 0.0)
    assert cash_after == cash_before
    assert Decimal(_rows(repo)[0]["Net_Amount"]) == Decimal("810.00")
