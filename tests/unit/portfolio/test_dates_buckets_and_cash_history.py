"""Nothing is recorded ahead of today, a holding can leave its bucket, and a deposit can be undone."""
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import AllocationTarget, Holding
from tools.portfolio.domain.trading_summary import money_moves
from tools.portfolio.domain.validator import validate_not_future
from tools.portfolio.services.cash_flow_service import PortfolioCashFlowService
from tools.portfolio.services.ledger_service import PortfolioLedgerService
from tools.portfolio.services.performance_service import PortfolioPerformanceService
from tools.portfolio.services.trading_service import PortfolioTradingService
from tools.portfolio.transaction_store import PortfolioTransactionStore
from tools.portfolio.transactional_repository import TransactionalPortfolioRepository

TODAY = date.today().isoformat()
LATER = (date.today() + timedelta(days=2)).isoformat()  # still ahead if the run crosses midnight


class _Fx:
    def __init__(self, rate=32.0, source="historical"):
        self.rate, self.source = rate, source

    def fetch_fx_rate(self, date_str=None, fallback_rate=None):
        return self.rate, self.source


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    repo = TransactionalPortfolioRepository(
        MarkdownVaultRepositoryAdapter(), store=PortfolioTransactionStore(runtime_root=tmp_path / "runtime")
    )
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_rates["USDTHB"] = 32.0
        state.allocation_targets = [AllocationTarget(bucket_id="core", name="Core", target_percent=100)]
        state.holdings = [
            Holding(symbol="CASH_THB", asset_type="Cash", units=100_000),
            Holding(symbol="CASH_USD", asset_type="Cash", units=1_000),
            Holding(symbol="AAPL", asset_type="Stock", units=2, avg_cost_usd=100, bucket_id="core"),
        ]
        uow.commit(state, LedgerChange(kind="unchanged"))
    return repo


def _trading(repo):
    return PortfolioTradingService(repo=repo, price_provider=_Fx(), journal_provider=None)


def _cash_service(repo, rate=32.0):
    return PortfolioCashFlowService(repo=repo, price_provider=_Fx(rate))


def _holding(repo, symbol):
    return next(h for h in repo.load_state("default").holdings if h.symbol == symbol)


def _buy(repo, day):
    return _trading(repo).structured_execute_trade(
        symbol="PTT", asset_type="Stock", action="buy", units=10, price=30, currency="THB", date=day
    )


def test_only_the_day_decides_what_is_in_the_future():
    validate_not_future(None, "2026-12-25T08:00:00")
    validate_not_future("2026-12-25 12:00:00", "2026-12-25T08:00:00")
    with pytest.raises(ValueError, match="ยังมาไม่ถึง"):
        validate_not_future("2026-12-26", "2026-12-25T23:59:59")
    with pytest.raises(ValueError, match="วันที่ไม่ถูกต้อง"):
        validate_not_future("25/12/2026", "2026-12-25T08:00:00")


@pytest.mark.parametrize("day", [None, TODAY, "2026-01-05"])
def test_trades_up_to_today_are_recorded(repo, day):
    _buy(repo, day)
    assert _holding(repo, "PTT").units == 10


def test_nothing_is_recorded_ahead_of_today(repo):
    _buy(repo, "2026-01-05")
    income = _cash_service(repo).structured_record_income("Interest", 50, date="2026-01-05").income_records[0]
    tx = repo.read_trade_log("default")[0]["Transaction_ID"]
    before = _holding(repo, "CASH_THB").units
    for attempt in (
        lambda: _buy(repo, LATER),
        lambda: _cash_service(repo).structured_manage_cash_flow(10, "deposit", date=LATER),
        lambda: _cash_service(repo).structured_record_income("Interest", 10, date=LATER),
        lambda: _cash_service(repo).edit_income(income.income_id, date=LATER),
        lambda: PortfolioLedgerService(repo=repo).edit_transaction(tx, timestamp=f"{LATER} 12:00:00"),
    ):
        with pytest.raises(ValueError, match="ยังมาไม่ถึง"):
            attempt()
    assert _holding(repo, "CASH_THB").units == before
    assert len(repo.read_trade_log("default")) == 1


def test_a_holding_can_leave_its_bucket(repo):
    service = _trading(repo)
    service.structured_edit_holding("AAPL", units=3)
    assert _holding(repo, "AAPL").bucket_id == "core"  # not mentioned, not touched
    service.structured_edit_holding("AAPL", reset_bucket=True)
    held = _holding(repo, "AAPL")
    assert held.bucket_id is None
    assert (held.units, held.avg_cost_usd) == (3, 100)
    with pytest.raises(ValueError, match="reset_bucket"):
        service.structured_edit_holding("AAPL", bucket_id="core", reset_bucket=True)


def test_deposits_and_withdrawals_are_listed_newest_first(repo):
    service = _cash_service(repo)
    service.structured_manage_cash_flow(500, "deposit", date="2026-12-01", notes="โบนัส")
    service.structured_manage_cash_flow(20, "withdraw", currency="USD", date="2026-12-02")
    rows = service.list_cash_flows()
    assert [(r["action"], r["amount"], r["currency"], r["date"], r["notes"], r["can_undo"]) for r in rows] == [
        ("withdraw", 20, "USD", "2026-12-02", "", True),
        ("deposit", 500, "THB", "2026-12-01", "โบนัส", True),
    ]
    assert len(service.list_cash_flows(limit=1)) == 1


def test_undo_restores_the_balance_once_and_cancels_in_baht(repo):
    _cash_service(repo, rate=32.0).structured_manage_cash_flow(100, "deposit", currency="USD", date="2026-12-01")
    service = _cash_service(repo, rate=36.0)  # the market moved since
    event_id = service.list_cash_flows()[0]["event_id"]
    service.undo_cash_flow(event_id)
    service.undo_cash_flow(event_id)  # a double click
    assert _holding(repo, "CASH_USD").units == 1_000

    events = repo.list_cash_flow_events("default")
    assert len(events) == 2
    assert sum(Decimal(e["amount_thb_decimal"]) for e in events) == 0
    assert {e["flow_kind"] for e in events} == {"EXTERNAL_CONTRIBUTION"}

    undo, original = service.list_cash_flows()
    assert undo["reverses_event_id"] == event_id
    assert (undo["can_undo"], original["can_undo"]) == (False, False)
    with pytest.raises(ValueError, match="ยกเลิกซ้ำไม่ได้"):
        service.undo_cash_flow(undo["event_id"])


def test_a_deposit_already_spent_is_not_undone(repo):
    service = _cash_service(repo)
    service.structured_manage_cash_flow(500, "deposit")
    service.structured_manage_cash_flow(100_400, "withdraw")
    with pytest.raises(ValueError, match="เงินสด THB ไม่พอ"):
        service.undo_cash_flow(service.list_cash_flows()[1]["event_id"])
    assert _holding(repo, "CASH_THB").units == 100


def test_a_reset_starts_a_new_history(repo):
    service = _cash_service(repo)
    service.structured_manage_cash_flow(500, "deposit")
    old = service.list_cash_flows()[0]["event_id"]
    repo.backup_and_reset_clean_slate("default")
    assert service.list_cash_flows() == []
    with pytest.raises(ValueError, match="ไม่พบรายการ"):
        service.undo_cash_flow(old)
    service.structured_manage_cash_flow(700, "deposit")
    assert [r["amount"] for r in service.list_cash_flows()] == [700]


def _figures(repo):
    """Everything about the portfolio except when it was last saved."""
    return repo.load_state("default").model_dump(exclude={"last_updated"})


def test_an_old_deposit_is_kept_on_record_and_changes_no_figure(repo):
    service, before = _cash_service(repo, rate=36.0), _figures(repo)
    service.structured_manage_cash_flow(5_000, "deposit", date="2025-03-01", history_only=True)
    service.structured_manage_cash_flow(100, "deposit", currency="USD", date="2025-04-01", history_only=True)
    # More than the cash there is: it left long ago
    service.structured_manage_cash_flow(900_000, "withdraw", date="2025-05-01", history_only=True)
    assert _figures(repo) == before

    flows = repo.cash_flow_events_since_reset("default")
    money = money_moves([], flows, "2025-01-01", "2025-12-31")
    assert (money.deposited, money.withdrawn) == (8_600, 900_000)
    assert money_moves([], flows, "2026-01-01", "2026-12-31").deposited == 0
    assert [row["history_only"] for row in service.list_cash_flows()] == [True, True, True]


def test_undoing_an_old_entry_changes_no_figure_either(repo):
    service, before = _cash_service(repo), _figures(repo)
    service.structured_manage_cash_flow(900_000, "deposit", date="2025-03-01", history_only=True)
    event_id = service.list_cash_flows()[0]["event_id"]
    service.undo_cash_flow(event_id)
    service.undo_cash_flow(event_id)  # a double click
    assert _figures(repo) == before
    assert len(service.list_cash_flows()) == 2
    assert money_moves([], repo.cash_flow_events_since_reset("default"), "", "9").deposited is None


def test_an_old_entry_needs_its_day_and_the_rate_of_that_day(repo):
    with pytest.raises(ValueError, match="ต้องระบุวันที่"):
        _cash_service(repo).structured_manage_cash_flow(10, "deposit", history_only=True)
    service = PortfolioCashFlowService(repo=repo, price_provider=_Fx(36.0, "live"))
    with pytest.raises(ValueError, match="กรอกเรทของวันนั้น"):
        service.structured_manage_cash_flow(10, "deposit", currency="USD", date="2025-03-01", history_only=True)
    assert repo.list_cash_flow_events("default") == []
    service.structured_manage_cash_flow(
        10, "deposit", currency="USD", exchange_rate=34, date="2025-03-01", history_only=True
    )
    service.undo_cash_flow(service.list_cash_flows()[0]["event_id"])
    assert [Decimal(e["amount_thb_decimal"]) for e in repo.list_cash_flow_events("default")] == [340, -340]


def test_the_same_request_cannot_become_an_old_entry_later(repo):
    service = _cash_service(repo)
    service.structured_manage_cash_flow(10, "deposit", date="2025-03-01", idempotency_key="k")
    with pytest.raises(ValueError, match="different cash-flow request"):
        service.structured_manage_cash_flow(10, "deposit", date="2025-03-01", idempotency_key="k", history_only=True)


def test_an_old_deposit_is_not_money_that_came_in_today(repo):
    saved = []
    history = MagicMock()
    history.read_history.side_effect = lambda **_: list(saved)
    history.upsert_snapshot.side_effect = lambda _pid, row: saved.append(row)
    performance = PortfolioPerformanceService(repo, history, MagicMock())
    performance.record_performance_snapshot(refresh_prices=False)

    _cash_service(repo).structured_manage_cash_flow(700, "deposit")
    _cash_service(repo).structured_manage_cash_flow(5_000, "deposit", date="2025-03-01", history_only=True)
    performance.record_performance_snapshot(refresh_prices=False)
    assert (saved[-1]["Flow_Coverage_Status"], saved[-1]["Net_External_Flow_THB"]) == ("COMPLETE", "700.00")


def test_a_store_without_events_lists_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    assert _cash_service(MarkdownVaultRepositoryAdapter()).list_cash_flows() == []
