"""A ledger row has one value per field, however many names it is read under."""
from datetime import datetime
from decimal import Decimal

import pytest

from api.schemas.portfolio import TransactionItemDTO
from tools.archivist.vault_paths import VaultPaths
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import Holding
from tools.portfolio.domain.trade_rows import with_lowercase_copies, without_lowercase_copies
from tools.portfolio.services.ledger_service import PortfolioLedgerService
from tools.portfolio.transaction_store import PortfolioTransactionStore
from tools.portfolio.transactional_repository import TransactionalPortfolioRepository

STALE = {
    "Transaction_ID": "t1", "transaction_id": "t1", "Symbol": "XAU", "symbol": "XAU",
    "Action": "SELL", "action": "SELL", "Timestamp": "2025-01-06 12:00:00", "timestamp": "2025-04-30 00:00:00",
    "Units": "1", "units": "1", "Price": "10", "price": "10", "Currency": "USD", "currency": "USD",
    "FX_Rate": "32.22", "fx_rate": "", "Cost_THB": "300.00", "cost_thb": "10.00",
    "Realized_PnL_THB": "14701.48", "realized_pnl_thb": "178.93",
}


def test_header_case_value_wins_even_when_blank():
    row = {"FX_Rate": "", "fx_rate": "31", "note_only_lower": "x"}
    assert without_lowercase_copies(row) == {"FX_Rate": "", "note_only_lower": "x"}
    assert with_lowercase_copies(row) == {"FX_Rate": "", "fx_rate": "", "note_only_lower": "x"}


def test_transaction_dto_ignores_stale_copies():
    dto = TransactionItemDTO.model_validate(STALE)
    assert (dto.timestamp, dto.fx_rate, dto.realized_pnl_thb) == ("2025-01-06 12:00:00", 32.22, 14701.48)


def test_summary_uses_current_values_and_skips_voided_trades():
    buy = {"Transaction_ID": "b1", "Action": "BUY", "Cost_THB": "100"}
    voided = {"Transaction_ID": "b2", "Action": "BUY", "Cost_THB": "999"}
    void = {"Transaction_ID": "v2", "Action": "VOID_BUY", "Related_Transaction_ID": "b2", "Cost_THB": "0",
            "Realized_PnL_THB": "0.00"}
    out = PortfolioLedgerService.compute_transactions_summary([STALE, buy, voided, void])
    assert out == {"total_buy_count": 1, "total_sell_count": 1, "total_buy_thb": 100.0,
                   "total_sell_thb": 15001.48, "total_realized_pnl_thb": 14701.48}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter

    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "memories"))
    store = PortfolioTransactionStore(
        vault_paths=VaultPaths(tmp_path / "memories"), runtime_root=tmp_path / "runtime"
    )
    return TransactionalPortfolioRepository(MarkdownVaultRepositoryAdapter(), store=store)


def _buy(tx_id, day, units="10", price="5"):
    return {"Transaction_ID": tx_id, "Timestamp": f"{day} 12:00:00", "Symbol": "PTT", "Action": "BUY",
            "Units": units, "Price": price, "Currency": "THB", "Cost_THB": "50.00", "Cash_Adjusted": "NO"}


def _seed(repo, rows, units):
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.holdings.append(Holding(symbol="PTT", asset_type="Stock", units=units, avg_cost_thb=5))
        uow.commit(state, LedgerChange(kind="replace_all", rows=rows))


def _stored(repo):
    return repo.store.replay_ledger("default")


def test_rows_saved_with_stale_copies_read_back_right_and_heal_on_save(repo):
    _seed(repo, [_buy("t1", "2025-01-06")], 10)
    state = repo.load_state("default").model_dump(mode="json")
    repo.store.append_state("default", state, ledger_rows=[{**_buy("t1", "2025-01-06"), "timestamp": "2025-04-30"}])

    assert repo.read_trade_log("default")[0]["timestamp"] == "2025-01-06 12:00:00"
    with repo.unit_of_work("default") as uow:
        uow.commit(uow.load_state(), LedgerChange(kind="unchanged"))
    assert _stored(repo) == [_buy("t1", "2025-01-06")]


def test_edit_and_void_leave_no_stale_copies(repo):
    _seed(repo, [_buy("t1", "2025-01-06"), _buy("t2", "2025-02-06")], 20)
    service = PortfolioLedgerService(repo=repo)

    service.edit_transaction("t1", timestamp="2025-01-02 09:00:00")
    service.void_transaction("t2")

    assert all(k != k.lower() for row in _stored(repo) for k in row)
    rows = repo.read_trade_log("default")
    assert rows[0]["timestamp"] == rows[0]["Timestamp"] == "2025-01-02 09:00:00"
    assert rows[2]["action"] == "VOID_BUY" and rows[2]["related_transaction_id"] == "t2"
    assert len({r["transaction_id"] for r in rows}) == 3


def test_saving_stamps_the_time_in_the_store(repo):
    _seed(repo, [], 1)
    before = datetime.now().isoformat(timespec="seconds")
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.last_updated = "2020-01-01T00:00:00"
        uow.commit(state, LedgerChange(kind="unchanged"))
    assert repo.load_state("default").last_updated >= before


def test_voiding_the_only_trade_drops_its_dividends(repo):
    _seed(repo, [_buy("t1", "2025-01-06")], 10)
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.holdings[-1].dividend_rounds = [
            {"symbol": "PTT", "ex_date": "2025-03-01", "dps": 1, "currency": "THB", "units_held": 10, "net_thb": 9}
        ]
        uow.commit(state, LedgerChange(kind="unchanged"))
    state = PortfolioLedgerService(repo=repo).void_transaction("t1")
    assert state.closed_dividend_rounds == [] and state.summary.total_accumulated_dividend == Decimal("0.00")
