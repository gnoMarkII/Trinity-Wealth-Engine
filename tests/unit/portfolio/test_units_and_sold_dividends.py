"""Units keep every digit, an edit moves only what it changes, and sold shares can still be paid."""
from decimal import Decimal

import pytest

from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import DividendRound, Holding
from tools.portfolio.domain.trade_rows import units_text
from tools.portfolio.services.cash_flow_service import PortfolioCashFlowService
from tools.portfolio.services.ledger_service import PortfolioLedgerService
from tools.portfolio.services.trading_service import PortfolioTradingService

FUND = "SCBGVALUE(E)"


class _Fx:
    def fetch_fx_rate(self, date_str=None, fallback_rate=None):
        return 32.0, "historical"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    return MarkdownVaultRepositoryAdapter()


def _seed(repo, holdings=(), rows=(), closed=()):
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_rates["USDTHB"] = 32.0
        state.holdings = [
            Holding(symbol="CASH_THB", asset_type="Cash", units=100_000),
            Holding(symbol="CASH_USD", asset_type="Cash", units=10_000),
            *holdings,
        ]
        state.closed_dividend_rounds = list(closed)
        uow.commit(state, LedgerChange(kind="replace_all", rows=list(rows)))


def _row(tx_id, symbol, action, units, price, net, day, currency="THB", source="SCB"):
    return {
        "Transaction_ID": tx_id, "Timestamp": f"{day} 12:00:00", "Symbol": symbol, "Action": action, "Units": units,
        "Price": price, "Currency": currency, "FX_Rate": "32.0000" if currency == "USD" else "", "Notes": "",
        "Gross_Amount": net, "Commission": "0.00", "VAT": "0.00", "Other_Fees": "0.00", "Net_Amount": net,
        "Source": source, "Cash_Adjusted": "YES",
    }


def _units(repo, symbol):
    return next(h.units for h in repo.load_state("default").holdings if h.symbol == symbol)


@pytest.mark.parametrize("raw, text", [
    (4098.446771, "4098.446771"), (10.0, "10"), (100, "100"), (0.0000001, "0.0000001"), (Decimal("1.500"), "1.5"),
])
def test_units_text_keeps_every_digit(raw, text):
    assert units_text(raw) == text


@pytest.mark.parametrize("symbol, currency", [(FUND, "THB"), ("AAPL", "USD")])
def test_a_typed_trade_keeps_every_digit(repo, symbol, currency):
    _seed(repo)
    PortfolioTradingService(repo=repo, price_provider=_Fx(), journal_provider=None).structured_execute_trade(
        symbol=symbol, asset_type="Fund", action="buy", units=1234.567891, price=1.5, currency=currency,
        exchange_rate=32.0, date="2026-12-01",
    )
    assert repo.read_trade_log("default")[0]["Units"] == "1234.567891"
    assert _units(repo, symbol) == Decimal("1234.567891")


def _imported_fund(repo):
    # The fund house rounds in its own way: 4098.446771 x 18.3 = 75,001.58, and 75,000.00 was paid.
    _seed(
        repo,
        [Holding(symbol=FUND, asset_type="Fund", units=4098.446771, avg_cost_thb=18.3)],
        [_row("t1", FUND, "BUY", "4098.446771", "18.3", "75000.00", "2026-12-01")],
    )


def test_changing_only_the_date_moves_no_units_or_cash(repo):
    _imported_fund(repo)
    PortfolioLedgerService(repo=repo).edit_transaction(
        "t1", timestamp="2026-11-30T12:00:00", units=4098.446771, price=18.3, notes="", adjust_cash=True
    )
    [row] = repo.read_trade_log("default")
    assert (row["Timestamp"], row["Units"], row["Net_Amount"]) == ("2026-11-30 12:00:00", "4098.446771", "75000.00")
    assert _units(repo, "CASH_THB") == 100_000
    assert _units(repo, FUND) == Decimal("4098.446771")


def test_changing_only_the_note_does_not_replay(repo, monkeypatch):
    _imported_fund(repo)
    monkeypatch.setattr(
        "tools.portfolio.services.ledger_service.replay_symbol_ledger", lambda *a: pytest.fail("replayed")
    )
    PortfolioLedgerService(repo=repo).edit_transaction(
        "t1", timestamp="2026-12-01T12:00:00", units=4098.446771, price=18.3, notes="bonus", adjust_cash=True
    )
    [row] = repo.read_trade_log("default")
    assert (row["Notes"], row["Units"], row["Net_Amount"]) == ("bonus", "4098.446771", "75000.00")


def test_changing_the_units_keeps_every_digit(repo):
    _seed(
        repo,
        [Holding(symbol=FUND, asset_type="Fund", units=4000, avg_cost_thb=18.3)],
        [_row("t1", FUND, "BUY", "4000", "18.3", "73200.00", "2026-12-01")],
    )
    PortfolioLedgerService(repo=repo).edit_transaction("t1", units=4098.446771)
    assert repo.read_trade_log("default")[0]["Units"] == "4098.446771"
    assert _units(repo, "CASH_THB") == Decimal("98198.42")  # 73,200.00 -> 75,001.58


def _synced(symbol, ex_date, pay_date, net_thb):
    return DividendRound(
        symbol=symbol, ex_date=ex_date, pay_date=pay_date, dps=1.0, currency="USD", units_held=10, status="received",
        gross_native=10, net_native=8.5, gross_thb=320, tax_rate=0.15, net_thb=net_thb, fx_rate=32,
        fx_source="historical", origin="synced",
    )


def _cash(repo):
    return PortfolioCashFlowService(repo=repo, price_provider=_Fx())


SOLD_ROWS = [
    _row("b1", "PG", "BUY", "10", "100", "1000.00", "2026-01-05", "USD"),
    _row("s1", "PG", "SELL", "10", "110", "1100.00", "2026-06-05", "USD"),
]


def test_a_dividend_of_sold_shares_replaces_the_round_it_settles(repo):
    _seed(repo, rows=SOLD_ROWS, closed=[
        _synced("PG", "2026-04-20", "2026-05-15", 272.0), _synced("PG", "2026-01-22", "2026-02-15", 272.0),
    ])
    state = _cash(repo).structured_record_income("Dividend", 300, "PG", "2026-05-16")

    assert sorted((r.origin, r.net_thb) for r in state.closed_dividend_rounds) == [("recorded", 300), ("synced", 272)]
    recorded = next(r for r in state.closed_dividend_rounds if r.origin == "recorded")
    assert (recorded.currency, recorded.units_held, recorded.net_native) == ("USD", 10, 9.375)
    assert state.summary.total_accumulated_dividend == 572
    assert _units(repo, "CASH_THB") == 100_300

    state = _cash(repo).delete_income(state.income_records[0].income_id)
    assert [r.origin for r in state.closed_dividend_rounds] == ["synced"]
    assert _units(repo, "CASH_THB") == 100_000


def test_a_dividend_of_held_shares_is_not_counted_twice_before_the_next_sync(repo):
    held = Holding(symbol="PG", asset_type="Stock", units=10, avg_cost_usd=100, dividend_source="synced")
    held.dividend_rounds = [_synced("PG", "2026-04-20", "2026-05-15", 272.0)]
    _seed(repo, [held], SOLD_ROWS[:1])
    state = _cash(repo).structured_record_income("Dividend", 300, "PG", "2026-05-16")
    assert state.summary.total_accumulated_dividend == 300


def test_a_stock_never_traded_cannot_pay(repo):
    _seed(repo, rows=SOLD_ROWS)
    with pytest.raises(ValueError, match="KO"):
        _cash(repo).structured_record_income("Dividend", 300, "KO", "2026-05-16")
    assert _units(repo, "CASH_THB") == 100_000


def test_a_sold_fund_is_not_looked_up_on_the_stock_exchange(repo):
    _seed(repo, rows=[
        _row("b1", FUND, "BUY", "10", "10", "100.00", "2026-01-05"),
        _row("s1", FUND, "SELL", "10", "11", "110.00", "2026-06-05"),
    ])
    state = _cash(repo).structured_record_income("Dividend", 50, FUND, "2026-05-16")
    assert PortfolioCashFlowService._sold_security_markets(state, repo.read_trade_log("default")) == {}
