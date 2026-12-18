"""Methodology decisions C1–C5 (review 2026-12-17)."""
import tempfile
from decimal import Decimal
from pathlib import Path

import pytest
from unittest.mock import MagicMock

from api.schemas.portfolio import TransactionItemDTO
from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.domain.calculations import (
    recalc_all,
    replay_symbol_ledger,
    resolve_dividend_withholding_rate,
)
from tools.portfolio.domain.constants import ALLOCATION_SUM_TOLERANCE_PCT
from tools.portfolio.domain.models import Holding, PortfolioState, TradeFeeBreakdown, TradeImportItem
from tools.portfolio.services.batch_trade_import_service import BatchTradeImportService
from tools.portfolio.services.ledger_service import PortfolioLedgerService


def _usd_rows():
    return [
        {"Transaction_ID": "b1", "Timestamp": "2025-01-01", "Action": "BUY", "Units": "10", "Price": "100",
         "Net_Amount": "1000", "FX_Rate": "30"},
        {"Transaction_ID": "b2", "Timestamp": "2025-02-01", "Action": "BUY", "Units": "10", "Price": "100",
         "Net_Amount": "1000", "FX_Rate": "34"},
        {"Transaction_ID": "s1", "Timestamp": "2025-03-01", "Action": "SELL", "Units": "10", "Price": "100",
         "Net_Amount": "1000", "FX_Rate": "36"},
    ]


# ---------------------------------------------------------------- C1


def test_c1_flat_price_sale_realizes_only_currency_gain():
    rows, units, avg, realized, cost_thb = replay_symbol_ledger(_usd_rows(), "X", "USD")
    sell = next(r for r in rows if r["Action"] == "SELL")
    # avg THB cost = (30,000 + 34,000) / 20 = 3,200/unit; proceeds 1,000 x 36 = 36,000
    assert sell["Cost_THB"] == "32000.00"
    assert sell["Realized_PnL_THB"] == "4000.00"
    assert sell["Realized_FX_PnL_THB"] == "4000.00"  # price unchanged -> all of it is FX
    assert realized == 4000.0
    assert units == 10.0 and avg == 100.0


def test_c1_thb_rows_have_no_fx_part():
    rows, *_ = replay_symbol_ledger(
        [
            {"Transaction_ID": "b", "Timestamp": "2025-01-01", "Action": "BUY", "Units": "10", "Price": "10"},
            {"Transaction_ID": "s", "Timestamp": "2025-02-01", "Action": "SELL", "Units": "5", "Price": "12"},
        ],
        "PTT",
        "THB",
    )
    sell = next(r for r in rows if r["Action"] == "SELL")
    assert sell["Realized_PnL_THB"] == "10.00"
    assert sell["Realized_FX_PnL_THB"] == ""


def test_c1_transaction_dto_exposes_fx_part():
    dto = TransactionItemDTO.model_validate({
        "Transaction_ID": "s1", "Timestamp": "2025-03-01", "Symbol": "X", "Action": "SELL",
        "Units": "10", "Price": "100", "Currency": "USD", "Realized_PnL_THB": "4000.00",
        "Realized_FX_PnL_THB": "4000.00",
    })
    assert dto.realized_fx_pnl_thb == 4000.0


# ---------------------------------------------------------------- C2


def test_c2_remaining_cost_basis_uses_buy_date_fx():
    *_, cost_thb = replay_symbol_ledger(_usd_rows(), "X", "USD")
    assert cost_thb == 32000.0  # 10 units left x 3,200


def test_c2_unrealized_includes_currency_effect():
    h = Holding(symbol="X", asset_type="Stock", units=10, avg_cost_usd=100, current_price_usd=100,
                cost_basis_thb=30000)
    state = PortfolioState(last_updated="2026-12-17T00:00:00", holdings=[h], fx_rates={"USDTHB": 33})
    recalc_all(state)
    assert state.summary.total_cost_basis_thb == 30000.0
    assert state.summary.total_unrealized_profit == 3000.0  # 33,000 - 30,000, price flat
    assert h.unrealized_pnl_value == 3000.0
    assert h.unrealized_pnl_percent == 10.0
    assert h.cost_basis_source is None


def test_c2_usd_holding_without_ledger_cost_is_flagged():
    h = Holding(symbol="X", asset_type="Stock", units=10, avg_cost_usd=100, current_price_usd=110)
    state = PortfolioState(last_updated="2026-12-17T00:00:00", holdings=[h], fx_rates={"USDTHB": 33})
    recalc_all(state)
    assert h.cost_basis_source == "CURRENT_FX"
    assert state.summary.total_cost_basis_thb == 33000.0


@pytest.fixture
def repo(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(Path(tmpdir)))
        yield MarkdownVaultRepositoryAdapter()


def _item(item_id, date, action, fx):
    return TradeImportItem(
        item_id=item_id, trade_date=date, symbol="X", action=action, units=Decimal("10"),
        price=Decimal("100"), gross_amount=Decimal("1000"),
        fees=TradeFeeBreakdown(commission=Decimal("0"), vat=Decimal("0"), other_fees=Decimal("0"), fee_currency="USD"),
        net_amount=Decimal("1000"), currency="USD", exchange_rate=Decimal(fx),
        confirmation_no=f"C_{item_id}", order_id=f"O_{item_id}", source="MANUAL",
        fingerprint=f"fp_{item_id}", cash_adjusted=False,
    )


def test_c2_replay_service_sets_cost_basis_and_respects_dry_run(repo):
    state = BatchTradeImportService(repo=repo).execute_batch_import(
        [_item("1", "2025-01-01", "BUY", "30"), _item("2", "2025-02-01", "BUY", "34")], "default"
    )
    x = next(h for h in state.holdings if h.symbol == "X")
    assert x.cost_basis_thb == 64000.0
    ledger = PortfolioLedgerService(repo=repo)

    with repo.unit_of_work("default") as uow:
        uow_state = uow.load_state()
    next(h for h in uow_state.holdings if h.symbol == "X").cost_basis_thb = None
    with repo.unit_of_work("default") as uow:
        from tools.portfolio.domain.ledger_change import LedgerChange
        uow.commit(uow_state, LedgerChange(kind="unchanged"))

    report = ledger.replay_currency_symbols("USD", "default", dry_run=True)
    assert report[0]["cost_basis_thb_after"] == 64000.0
    assert next(h for h in repo.load_state("default").holdings if h.symbol == "X").cost_basis_thb is None

    ledger.replay_currency_symbols("USD", "default", dry_run=False)
    assert next(h for h in repo.load_state("default").holdings if h.symbol == "X").cost_basis_thb == 64000.0


# ---------------------------------------------------------------- C4


def test_c4_withholding_defaults_and_override():
    assert resolve_dividend_withholding_rate(None, "THB") == Decimal("0.10")
    assert resolve_dividend_withholding_rate(None, "USD") == Decimal("0.15")
    assert resolve_dividend_withholding_rate(None, "EUR") == Decimal("0")
    assert resolve_dividend_withholding_rate(0.0, "USD") == Decimal("0")
    assert resolve_dividend_withholding_rate(0.3, "THB") == Decimal("0.3")
    with pytest.raises(ValueError):
        resolve_dividend_withholding_rate(1.5, "THB")


# ---------------------------------------------------------------- C5


def test_c5_single_allocation_tolerance():
    assert ALLOCATION_SUM_TOLERANCE_PCT == 0.01


# ---------------------------------------------------------------- C1 guard


def test_c1_usd_trade_keeps_holding_not_backed_by_ledger(isolated_portfolio):
    """A USD holding imported without ledger rows must not be overwritten by a ledger-only replay."""
    import tools.portfolio.trading as trading_mod

    svc = trading_mod.get_default_service()
    pt = isolated_portfolio
    pt._update_fx_rate_locked(34.0)
    pt._manage_cash_flow_locked(10_000.0, "deposit", "USD")
    res = svc.batch_import_holdings(
        [{"symbol": "MSFT", "asset_type": "Stock", "units": 10, "avg_cost": 300, "currency": "USD"}],
        mode="merge",
    )
    assert not str(res).startswith("Error"), res

    svc._execute_trade_internal(
        symbol="MSFT", asset_type="Stock", action="buy", units=1, price=310.0, currency="USD", exchange_rate=34.0
    )
    _, state = pt._load_or_init()
    msft = pt._find_holding(state, "MSFT")
    assert msft.units == pytest.approx(11.0)
    assert msft.cost_basis_thb is None
    assert msft.cost_basis_source == "CURRENT_FX"

    svc._execute_trade_internal(
        symbol="MSFT", asset_type="Stock", action="sell", units=2, price=320.0, currency="USD", exchange_rate=34.0
    )
    _, state = pt._load_or_init()
    msft = pt._find_holding(state, "MSFT")
    assert msft is not None and msft.units == pytest.approx(9.0)


def test_c1_ledger_backed_usd_trade_sets_cost_basis(isolated_portfolio):
    import tools.portfolio.trading as trading_mod

    svc = trading_mod.get_default_service()
    pt = isolated_portfolio
    pt._update_fx_rate_locked(30.0)
    pt._manage_cash_flow_locked(10_000.0, "deposit", "USD")
    svc._execute_trade_internal(
        symbol="AAPL", asset_type="Stock", action="buy", units=10, price=100.0, currency="USD", exchange_rate=30.0
    )
    svc._execute_trade_internal(
        symbol="AAPL", asset_type="Stock", action="buy", units=10, price=100.0, currency="USD", exchange_rate=34.0
    )
    _, state = pt._load_or_init()
    aapl = pt._find_holding(state, "AAPL")
    assert aapl.units == pytest.approx(20.0)
    assert aapl.cost_basis_thb == pytest.approx(64_000.0)
    assert aapl.cost_basis_source is None


# ---------------------------------------------------------------- YTD across year boundary


def test_ytd_excludes_other_years_and_future_rows():
    from tools.portfolio.domain.calculations import compute_realized_pnl_ytd

    rows = [
        {"Transaction_ID": "a", "Timestamp": "2026-12-20 12:00:00", "Action": "SELL", "Realized_PnL_THB": "100"},
        {"Transaction_ID": "b", "Timestamp": "2027-01-05 12:00:00", "Action": "SELL", "Realized_PnL_THB": "30"},
        {"Transaction_ID": "c", "Timestamp": "2027-02-01 12:00:00", "Action": "SELL", "Realized_PnL_THB": "7"},
    ]
    assert compute_realized_pnl_ytd(rows, "2026-12-31") == 100.0
    assert compute_realized_pnl_ytd(rows, "2027-01-01") == 0.0
    assert compute_realized_pnl_ytd(rows, "2027-01-10") == 30.0


def test_state_read_resets_stale_ytd_in_new_year(isolated_portfolio, monkeypatch):
    import tools.portfolio.services.portfolio_state_service as state_mod
    import tools.portfolio.trading as trading_mod

    svc = trading_mod.get_default_service()
    pt = isolated_portfolio
    pt._manage_cash_flow_locked(10_000.0, "deposit", "THB")
    svc._execute_trade_internal(symbol="PTT", asset_type="Stock", action="buy", units=100, price=30.0,
                                currency="THB", date="2026-12-01")
    svc._execute_trade_internal(symbol="PTT", asset_type="Stock", action="sell", units=50, price=34.0,
                                currency="THB", date="2026-12-10")
    assert svc.get_structured_portfolio_state(portfolio_id="default").summary.total_realized_profit_ytd == 200.0

    monkeypatch.setattr(state_mod, "_now_iso", lambda: "2027-01-02T09:00:00")
    assert svc.get_structured_portfolio_state(portfolio_id="default").summary.total_realized_profit_ytd == 0.0


# ---------------------------------------------------------------- replay guard (void / edit / batch)


def _seed_manual_holding_with_one_ledger_buy(repo):
    """MSFT: 10 units imported manually (no ledger) + 1 unit bought through the ledger."""
    from tools.portfolio.domain.ledger_change import LedgerChange

    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_rates["USDTHB"] = 34.0
        state.holdings.append(Holding(symbol="MSFT", asset_type="Stock", units=11.0, avg_cost_usd=300.0))
        row = {
            "Transaction_ID": "tx_msft_1", "Timestamp": "2026-09-01 10:00:00", "Symbol": "MSFT",
            "Action": "BUY", "Units": "1", "Price": "310", "Currency": "USD", "FX_Rate": "34.0000",
            "Gross_Amount": "310.00", "Net_Amount": "310.00", "Cash_Adjusted": "NO", "Source": "MANUAL",
            "Related_Transaction_ID": "", "Notes": "",
        }
        uow.commit(state, LedgerChange(kind="replace_all", rows=[row]))


def _msft(repo):
    return next((h for h in repo.load_state("default").holdings if h.symbol == "MSFT"), None)


def test_void_refuses_when_ledger_does_not_back_holding(repo):
    _seed_manual_holding_with_one_ledger_buy(repo)
    with pytest.raises(ValueError, match="reconcile"):
        PortfolioLedgerService(repo=repo).void_transaction("tx_msft_1", "default")
    assert _msft(repo).units == pytest.approx(11.0)  # not deleted, not overwritten
    assert len(repo.read_trade_log("default")) == 1  # no reversal row written


def test_edit_refuses_economic_change_but_allows_notes(repo):
    _seed_manual_holding_with_one_ledger_buy(repo)
    ledger = PortfolioLedgerService(repo=repo)
    with pytest.raises(ValueError, match="reconcile"):
        ledger.edit_transaction("tx_msft_1", price=320.0, portfolio_id="default")
    assert _msft(repo).units == pytest.approx(11.0)

    ledger.edit_transaction("tx_msft_1", notes="note only", portfolio_id="default")
    assert _msft(repo).units == pytest.approx(11.0)
    assert _msft(repo).avg_cost_usd == pytest.approx(300.0)
    assert repo.read_trade_log("default")[0]["Notes"] == "note only"


def test_batch_import_refuses_symbol_not_backed_by_ledger(repo):
    from tools.portfolio.domain.ledger_change import LedgerChange

    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_rates["USDTHB"] = 30.0
        state.holdings.append(Holding(symbol="X", asset_type="Stock", units=5.0, avg_cost_usd=90.0))
        uow.commit(state, LedgerChange(kind="unchanged"))
    with pytest.raises(ValueError, match="reconcile"):
        BatchTradeImportService(repo=repo).execute_batch_import([_item("9", "2025-01-01", "BUY", "30")], "default")
    x = next(h for h in repo.load_state("default").holdings if h.symbol == "X")
    assert x.units == pytest.approx(5.0)
    assert repo.read_trade_log("default") == []


def test_void_ledger_backed_holding_still_rebuilds(repo):
    state = BatchTradeImportService(repo=repo).execute_batch_import(
        [_item("1", "2025-01-01", "BUY", "30"), _item("2", "2025-02-01", "BUY", "34")], "default"
    )
    assert next(h for h in state.holdings if h.symbol == "X").units == pytest.approx(20.0)
    tx = next(r for r in repo.read_trade_log("default") if r["Fingerprint"] == "fp_2")["Transaction_ID"]
    PortfolioLedgerService(repo=repo).void_transaction(tx, "default")
    x = next(h for h in repo.load_state("default").holdings if h.symbol == "X")
    assert x.units == pytest.approx(10.0)
    assert x.cost_basis_thb == pytest.approx(30000.0)


# ---------------------------------------------------------------- C5 Decimal sum


def test_c5_allocation_sum_uses_decimal(repo):
    """1 + 0.01 + 99 is 100.01000000000001 in float; within the 0.01pp tolerance in Decimal."""
    from tools.portfolio.domain.models import AllocationTarget
    from tools.portfolio.services.portfolio_state_service import PortfolioStateService

    svc = PortfolioStateService(repo=repo)
    targets = [
        AllocationTarget(bucket_id="a", name="A", target_percent=1.0),
        AllocationTarget(bucket_id="b", name="B", target_percent=0.01),
        AllocationTarget(bucket_id="c", name="C", target_percent=99.0),
    ]
    state = svc.structured_upsert_allocation_targets(targets, "default")
    assert [t.target_percent for t in state.allocation_targets] == [1.0, 0.01, 99.0]

    with pytest.raises(ValueError, match="100%"):
        svc.structured_upsert_allocation_targets(
            [AllocationTarget(bucket_id="a", name="A", target_percent=50.0),
             AllocationTarget(bucket_id="b", name="B", target_percent=50.02)],
            "default",
        )


# ---------------------------------------------------------------- B2 Money defaults


def test_b2_money_defaults_are_decimal_and_serialize_as_float():
    from tools.portfolio.domain.models import Summary

    s = Summary()
    assert isinstance(s.total_value_thb, Decimal)
    assert isinstance(s.passive_income_ytd, Decimal)
    h = Holding(symbol="A", asset_type="Stock", units=1)
    assert isinstance(h.market_value_thb, Decimal)
    assert '"total_value_thb":0.0' in s.model_dump_json()
    assert '"market_value_thb":0.0' in h.model_dump_json()


# ---------------------------------------------------------------- C4 reset withholding override


def test_c4_withholding_override_can_be_reset_to_default(repo):
    from tools.portfolio.domain.ledger_change import LedgerChange
    from tools.portfolio.services.trading_service import PortfolioTradingService

    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.holdings.append(Holding(symbol="PTT", asset_type="Stock", units=100.0, avg_cost_thb=30.0))
        uow.commit(state, LedgerChange(kind="unchanged"))
    svc = PortfolioTradingService(repo=repo, price_provider=MagicMock(), journal_provider=MagicMock())

    svc.structured_edit_holding("PTT", dividend_withholding_rate=0.3, reason="override")
    assert next(h for h in repo.load_state("default").holdings if h.symbol == "PTT").dividend_withholding_rate == 0.3

    svc.structured_edit_holding("PTT", reset_dividend_withholding_rate=True, reason="back to default")
    ptt = next(h for h in repo.load_state("default").holdings if h.symbol == "PTT")
    assert ptt.dividend_withholding_rate is None
    assert resolve_dividend_withholding_rate(ptt.dividend_withholding_rate, "THB") == Decimal("0.10")

    with pytest.raises(ValueError):
        svc.structured_edit_holding("PTT", dividend_withholding_rate=0.2, reset_dividend_withholding_rate=True)


# --- Passive income YTD year boundary -------------------------------------------------

def test_passive_income_ytd_rolls_over_on_new_year():
    from tools.portfolio.domain.calculations import add_passive_income, passive_income_ytd_as_of
    from tools.portfolio.domain.models import Summary

    s = Summary()
    assert add_passive_income(s, 1000, "2026-03-01", "2026-12-31T23:00:00")
    assert s.passive_income_ytd == Decimal("1000.00") and s.passive_income_year == 2026
    # Read in the new year: last year's total no longer counts
    assert passive_income_ytd_as_of(s, "2027-01-01") == Decimal("0.00")
    assert passive_income_ytd_as_of(s, "2026-12-31") == Decimal("1000.00")
    # First income of the new year starts from zero, not 1000
    assert add_passive_income(s, 250, "2027-01-02", "2027-01-02T09:00:00")
    assert s.passive_income_ytd == Decimal("250.00") and s.passive_income_year == 2027


def test_back_dated_income_does_not_enter_this_year():
    from tools.portfolio.domain.calculations import add_passive_income
    from tools.portfolio.domain.models import Summary

    s = Summary(passive_income_ytd=500.0, passive_income_year=2026)
    assert not add_passive_income(s, 300, "2025-12-20", "2026-01-05")
    assert s.passive_income_ytd == Decimal("500.00")
    # A stale total is rolled even when the new income is back-dated
    stale = Summary(passive_income_ytd=900.0, passive_income_year=2025)
    assert not add_passive_income(stale, 100, "2025-12-31", "2026-01-02")
    assert stale.passive_income_ytd == Decimal("0.00") and stale.passive_income_year == 2026


def test_legacy_summary_without_year_keeps_total():
    from tools.portfolio.domain.calculations import add_passive_income, passive_income_ytd_as_of
    from tools.portfolio.domain.models import Summary

    legacy = Summary(passive_income_ytd=400.0)
    assert passive_income_ytd_as_of(legacy, "2026-06-01") == Decimal("400.00")
    assert add_passive_income(legacy, 100, "2026-06-01", "2026-06-01")
    assert legacy.passive_income_ytd == Decimal("500.00") and legacy.passive_income_year == 2026


def test_invalid_income_date_rejected():
    from tools.portfolio.domain.calculations import add_passive_income
    from tools.portfolio.domain.models import Summary

    with pytest.raises(ValueError, match="income_date"):
        add_passive_income(Summary(), 1, "17/12/2026", "2026-12-17")


def test_state_read_drops_last_years_passive_income(repo):
    """The read hook shows 0 for a total stamped with an earlier year (no mutation needed)."""
    from tools.portfolio.domain.ledger_change import LedgerChange
    from tools.portfolio.services.portfolio_state_service import PortfolioStateService

    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.summary.passive_income_ytd = 1234.0
        state.summary.passive_income_year = 2000
        uow.commit(state, LedgerChange(kind="unchanged"))

    read = PortfolioStateService(repo=repo).get_structured_portfolio_state(portfolio_id="default")
    assert read.summary.passive_income_ytd == Decimal("0.00")


# --- Holding.market override via edit_holding --------------------------------------------

def _trading_service(repo):
    from tools.portfolio.services.trading_service import PortfolioTradingService

    return PortfolioTradingService(repo=repo, price_provider=MagicMock(), journal_provider=MagicMock())


def _seed_holding(repo, holding):
    from tools.portfolio.domain.ledger_change import LedgerChange

    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.holdings.append(holding)
        uow.commit(state, LedgerChange(kind="unchanged"))


def test_edit_holding_sets_and_resets_market(repo):
    from tools.portfolio.domain.calculations import resolve_listing_market

    _seed_holding(repo, Holding(symbol="ZZZ", asset_type="Stock", units=10, avg_cost_thb=5.0))
    svc = _trading_service(repo)
    state = svc.structured_edit_holding("ZZZ", market="us")
    h = next(x for x in state.holdings if x.symbol == "ZZZ")
    assert h.market == "US" and resolve_listing_market(h) == "US"

    state = svc.structured_edit_holding("ZZZ", reset_market=True)
    h = next(x for x in state.holdings if x.symbol == "ZZZ")
    assert h.market is None and resolve_listing_market(h) == "TH"  # back to cost currency


def test_edit_holding_market_validation(repo):
    _seed_holding(repo, Holding(symbol="SCBS&P500E", asset_type="Fund", units=10, avg_cost_thb=5.0))
    _seed_holding(repo, Holding(symbol="ZZZ", asset_type="Stock", units=10, avg_cost_thb=5.0))
    svc = _trading_service(repo)
    with pytest.raises(ValueError, match="หุ้น/ETF/REIT"):
        svc.structured_edit_holding("SCBS&P500E", market="TH")
    with pytest.raises(ValueError, match="'TH' หรือ 'US'"):
        svc.structured_edit_holding("ZZZ", market="HK")
    with pytest.raises(ValueError, match="reset_market"):
        svc.structured_edit_holding("ZZZ", market="US", reset_market=True)


def test_match_recorded_dividends_window_and_one_to_one():
    from tools.portfolio.domain.calculations import match_recorded_dividends
    from tools.portfolio.domain.models import DividendRound

    synced = [
        {"ex_date": "2026-03-01", "pay_date": "2026-03-20"},
        {"ex_date": "2026-09-01", "pay_date": None},  # pay date unknown -> ex + 21d
    ]

    def rec(d):
        return DividendRound(symbol="X", ex_date=d, pay_date=d, dps=1, currency="THB", units_held=1, origin="recorded")

    assert match_recorded_dividends(synced, [rec("2026-04-04")]) == {0: 0}  # pay + 15d inclusive
    assert match_recorded_dividends(synced, [rec("2026-04-05")]) == {}      # outside grace
    assert match_recorded_dividends(synced, [rec("2026-02-28")]) == {}      # before ex-date
    assert match_recorded_dividends(synced, [rec("2026-09-25")]) == {1: 0}
    # two records for one round: only one settles it
    assert match_recorded_dividends(synced, [rec("2026-03-19"), rec("2026-03-21")]) == {0: 0}


def test_legacy_rounds_without_origin_are_synced():
    from tools.portfolio.domain.calculations import is_recorded_dividend, resum_holding_dividends

    # Plain dict as stored in legacy vault JSON (no "origin" key).
    h = Holding(symbol="X", asset_type="Stock", units=1, avg_cost_usd=10,
                dividend_rounds=[{"symbol": "X", "ex_date": "2026-01-01", "dps": 1, "currency": "USD",
                                  "units_held": 1, "net_native": 0.85, "net_thb": 29.75}])
    assert not is_recorded_dividend(h.dividend_rounds[0])
    resum_holding_dividends(h)
    assert h.accumulated_dividend_thb == Decimal("29.75") and h.accumulated_dividend_native == Decimal("0.8500")


def test_remove_passive_income_mirrors_add():
    from tools.portfolio.domain.calculations import add_passive_income, remove_passive_income
    from tools.portfolio.domain.models import Summary

    s = Summary()
    add_passive_income(s, Decimal("500"), "2026-03-01", "2026-06-01")
    assert remove_passive_income(s, Decimal("200"), "2026-03-01", "2026-06-01") is True
    assert s.passive_income_ytd == Decimal("300.00")
    assert remove_passive_income(s, Decimal("999"), "2025-12-01", "2026-06-01") is False  # last year's
    assert s.passive_income_ytd == Decimal("300.00")
    remove_passive_income(s, Decimal("999"), "2026-03-01", "2026-06-01")
    assert s.passive_income_ytd == Decimal("0.00")  # never below zero
    # A stale year rolls to zero before removing
    s2 = Summary(passive_income_ytd=400, passive_income_year=2025)
    remove_passive_income(s2, Decimal("100"), "2026-01-05", "2026-01-10")
    assert s2.passive_income_ytd == Decimal("0.00") and s2.passive_income_year == 2026
