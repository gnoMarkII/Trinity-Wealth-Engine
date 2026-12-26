"""A dividend past its pay date stays money owed until the user says it arrived."""
from decimal import Decimal

import pytest

from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.domain import calculations
from tools.portfolio.domain.errors import InsufficientCashError
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import DividendRound, Holding
from tools.portfolio.services.cash_flow_service import PortfolioCashFlowService
from tools.portfolio.services.performance_service import build_accrued_dividend_context

PAID, LATER = "2026-11-20", "2026-11-25"


def _round(symbol="AAA", pay=PAID, **extra):
    return DividendRound(**{
        "symbol": symbol, "ex_date": "2026-11-02", "pay_date": pay, "dps": 0.5, "currency": "USD", "units_held": 10,
        "status": "upcoming", "gross_native": 5.0, "net_native": 4.25, "gross_thb": 160.0, "tax_rate": 0.15,
        "net_thb": 136.0, "fx_rate": 32.0, "origin": "synced", **extra,
    })


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    monkeypatch.setattr(calculations, "DIVIDENDS_CONFIRMED_FROM", "2026-11-10")
    return MarkdownVaultRepositoryAdapter()


def _seed(repo, rounds=(), closed=()):
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_rates["USDTHB"] = 32.0
        state.holdings = [
            Holding(symbol="CASH_THB", asset_type="Cash", units=100),
            Holding(symbol="CASH_USD", asset_type="Cash", units=50),
            Holding(
                symbol="AAA", asset_type="Stock", units=10, avg_cost_usd=20.0, current_price_usd=20.0,
                dividend_source="synced", dividend_rounds=list(rounds),
            ),
        ]
        state.closed_dividend_rounds = list(closed)
        uow.commit(state, LedgerChange(kind="unchanged"))
    return PortfolioCashFlowService(repo=repo, price_provider=None, journal_provider=None)


def _look(state):
    held = {h.symbol: h for h in state.holdings}
    owed = build_accrued_dividend_context(state, [], LATER, Decimal("32"))["accrued_receivable_thb"]
    calculations.recalc_dividends(state, LATER)
    return (held["CASH_USD"].units, held["CASH_THB"].units, owed, state.summary.total_accumulated_dividend, state.summary.passive_income_ytd)


def test_a_paid_dividend_waits_and_moves_to_usd_cash_once_confirmed(repo):
    service = _seed(repo, [_round()])
    waiting = _look(repo.load_state("default"))
    assert waiting == (50, 100, 136, 0, 0)

    state = service.confirm_dividend("aaa", "2026-11-02")
    assert _look(state) == (Decimal("54.25"), 100, 0, 136, 136)
    assert _look(repo.load_state("default")) == _look(state)
    with pytest.raises(ValueError):
        service.confirm_dividend("AAA", "2026-11-02")  # a second press adds nothing

    [record] = state.income_records
    with pytest.raises(ValueError):
        service.edit_income(record.income_id, amount_thb=1)
    assert _look(service.delete_income(record.income_id)) == waiting


def test_the_amount_that_really_came_in_is_kept_and_undone_in_full(repo):
    service = _seed(repo, [_round()])
    state = service.confirm_dividend("AAA", "2026-11-02", amount=4.2)
    assert _look(state) == (Decimal("54.20"), 100, 0, Decimal("134.40"), Decimal("134.40"))
    state = service.delete_income(state.income_records[0].income_id)
    [rnd] = next(h for h in state.holdings if h.symbol == "AAA").dividend_rounds
    assert (rnd.net_native, rnd.net_thb, rnd.status, rnd.origin, rnd.income_id) == (4.25, 136.0, "upcoming", "synced", None)


def test_money_the_balance_already_has_is_not_added_again(repo):
    service = _seed(repo, [_round()])
    state = service.confirm_dividend("AAA", "2026-11-02", already_in_cash=True)
    assert _look(state) == (50, 100, 0, 136, 136)
    assert _look(service.delete_income(state.income_records[0].income_id)) == (50, 100, 136, 0, 0)


def test_shares_since_sold_are_still_owed_their_dividend(repo):
    service = _seed(repo, closed=[_round("BBB")])
    assert _look(repo.load_state("default"))[2] == 136
    assert _look(service.confirm_dividend("BBB", "2026-11-02")) == (Decimal("54.25"), 100, 0, 136, 136)


def test_only_dividends_from_before_tracking_are_received_by_date(repo):
    _seed(repo, [_round(ex_date="2026-10-01", pay="2026-11-09"), _round()])
    state = repo.load_state("default")
    calculations.recalc_dividends(state, LATER)
    assert [r.status for r in state.holdings[2].dividend_rounds] == ["received", "upcoming"]


def test_a_dividend_cannot_be_confirmed_early_and_spent_money_cannot_be_taken_back(repo):
    service = _seed(repo, [_round(pay="2099-01-05")])
    with pytest.raises(ValueError):
        service.confirm_dividend("AAA", "2026-11-02")
    service = _seed(repo, [_round()])
    state = service.confirm_dividend("AAA", "2026-11-02")
    with repo.unit_of_work("default") as uow:
        spent = uow.load_state()
        next(h for h in spent.holdings if h.symbol == "CASH_USD").units = Decimal("1")
        uow.commit(spent, LedgerChange(kind="unchanged"))
    with pytest.raises(InsufficientCashError):
        service.delete_income(state.income_records[0].income_id)
