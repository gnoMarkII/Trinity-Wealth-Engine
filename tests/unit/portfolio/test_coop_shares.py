"""Savings cooperative shares ("Coop") through every place that treats assets by type. All data is made up."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal as D
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from application.macro.service import PortfolioCalendarApplicationService
from application.portfolio.pvd_allocation_service import PvdAllocationService
from application.roundtable.context_portfolio import _build_portfolio_overview_lines
from core.market_calendar import BANGKOK_TZ
from core.portfolio.look_through_calculator import LookThroughCalculator
from core.portfolio.security_identity import classify_asset_type
from core.portfolio.stock_cap import StockCap
from core.portfolio_advisory.engine import evaluate_portfolio_advisory
from core.portfolio_advisory.models import AdvisoryActionCode, AssetEvaluationTrack
from schemas.pvd_allocation_schemas import PvdRecommendRequestDTO
from tools.archivist.vault_paths import VaultPaths
from tools.portfolio.adapters.composite_price_adapter import CompositeMarketPriceAdapter
from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.adapters.price_yfinance_adapter import PriceYFinanceAdapter
from tools.portfolio.adapters.yearly_report_store_adapter import YearlyReportStoreAdapter
from tools.portfolio.domain.calculations import is_listed_security
from tools.portfolio.domain.history_rebuild import PriceHistory, rebuild_history
from tools.portfolio.domain.models import AllocationTarget, Holding, PortfolioMeta, PortfolioState
from tools.portfolio.domain.pvd_plan_models import PvdPlanConfig, PvdSelectableFundConfig
from tools.portfolio.services import yearly_report_service
from tools.portfolio.services.bucket_ai_service import _describe_holdings, _holding_weights
from tools.portfolio.services.cash_flow_service import PortfolioCashFlowService
from tools.portfolio.services.ledger_prices import fetch_ledger_prices
from tools.portfolio.services.ledger_service import PortfolioLedgerService
from tools.portfolio.services.performance_service import PortfolioPerformanceService
from tools.portfolio.services.trading_service import PortfolioTradingService
from tools.portfolio.services.yearly_report_service import YearlyReportService
from tools.portfolio.transaction_store import PortfolioTransactionStore
from tools.portfolio.transactional_repository import TransactionalPortfolioRepository

TODAY = datetime.now(BANGKOK_TZ).date()
COOP = "COOP_DEMO"


def _ago(days: int) -> str:
    return (TODAY - timedelta(days=days)).isoformat()


class Desk:
    """The real services over a transaction store in a temporary folder, starting with 50,000 baht in cash."""

    def __init__(self, folder, monkeypatch):
        vault = folder / "memories"
        monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vault))
        store = PortfolioTransactionStore(vault_paths=VaultPaths(vault), runtime_root=folder / "runtime")
        self.repo = TransactionalPortfolioRepository(MarkdownVaultRepositoryAdapter(), store=store)
        self.prices = MagicMock()
        self.prices.fetch_quote.side_effect = AssertionError("asked the market for a price")
        journal = MagicMock()
        self.trading = PortfolioTradingService(self.repo, self.prices, journal)
        self.ledger = PortfolioLedgerService(self.repo, journal)
        self.cash_flows = PortfolioCashFlowService(self.repo, self.prices, journal_provider=journal)
        self.cash_flows.structured_manage_cash_flow(50000, "deposit")

    def trade(self, action="buy", units=100, price=10, symbol=COOP, asset_type="Coop", **more):
        self.trading.structured_execute_trade(symbol, asset_type, action, units, price, **more)
        return self.rows()[-1]

    def rows(self):
        return self.repo.read_trade_log("default")

    def held(self, symbol=COOP):
        return next((h for h in self.repo.load_state("default").holdings if h.symbol == symbol), None)

    @property
    def cash(self):
        return self.held("CASH_THB").units

    def deposits(self):
        """What is on record as paid in with a purchase, after cancellations."""
        flows = [f for f in self.repo.cash_flow_events_since_reset("default") if f["payload"].get("trade_id")]
        return sum((D(f["amount_thb_decimal"]) for f in flows), D("0"))


@pytest.fixture
def desk(tmp_path, monkeypatch):
    return Desk(tmp_path, monkeypatch)


# --- trades ------------------------------------------------------------------------------------


def test_buying_adding_and_withdrawing_with_the_portfolios_cash(desk):
    row = desk.trade(units=1000)
    assert (row["Asset_Type"], row["Cash_Adjusted"], desk.cash) == ("Coop", "YES", 40000)
    desk.trade(units=500, asset_type="coop")
    held = desk.held()
    assert (held.asset_type, held.units, held.market_value_thb) == ("Coop", 1500, 15000)

    desk.trade("sell", units=600)
    assert (desk.held().units, desk.cash) == (900, 41000)
    desk.trade("sell", units=900)
    assert desk.held() is None and desk.cash == 50000
    assert {r["Asset_Type"] for r in desk.rows()} == {"Coop"}


def test_cooperative_shares_are_in_baht_and_under_a_name_of_their_own(desk):
    with pytest.raises(ValueError, match="เงินบาทเท่านั้น"):
        desk.trade(currency="USD", exchange_rate=35)
    desk.trade(symbol="AAA", asset_type="Stock")
    with pytest.raises(ValueError, match="ให้ใช้ชื่ออื่น"):
        desk.trade(symbol="AAA")
    desk.trade("sell", symbol="AAA", asset_type="Stock")
    with pytest.raises(ValueError, match="ให้ใช้ชื่ออื่น"):
        desk.trade(symbol="AAA")
    item = {"symbol": "COOP_TWO", "asset_type": "Coop", "units": 10, "avg_cost": 10}
    assert desk.trading.batch_import_holdings([{**item, "currency": "USD"}]).startswith("Error")
    assert desk.held("COOP_TWO") is None
    assert desk.trading.batch_import_holdings([item]).startswith("[IMPORT")
    assert desk.held("COOP_TWO").market_value_thb == 100


def test_a_purchase_entered_as_the_wrong_type_can_be_voided_and_entered_again(desk):
    wrong = desk.trade(asset_type="Stock")
    desk.ledger.void_transaction(wrong["Transaction_ID"])
    desk.trade()
    assert desk.held().asset_type == "Coop"


def test_correcting_the_type_of_a_holding_corrects_its_trades_and_its_price(desk):
    desk.trade(units=100, price=10, asset_type="Stock")
    with desk.repo.unit_of_work("default") as uow:  # a listed company of the same name was quoted
        state = uow.load_state()
        held = next(h for h in state.holdings if h.symbol == COOP)
        held.current_price_thb, held.market = 77, "TH"
        uow.commit(state)
    desk.trading.structured_edit_holding(COOP, asset_type="Coop")
    held = desk.held()
    assert (held.asset_type, held.current_price_thb, held.market, held.market_value_thb) == ("Coop", 10, None, 1000)
    assert [r["Asset_Type"] for r in desk.rows()] == ["Coop"]


def test_correcting_a_trade_brings_back_the_same_type(desk):
    bought = desk.trade(units=100)
    desk.trade("sell", units=100)
    desk.ledger.edit_transaction(bought["Transaction_ID"], units=150)
    assert (desk.held().asset_type, desk.held().units) == ("Coop", 50)
    desk.ledger.edit_transaction(bought["Transaction_ID"], price=12)
    assert desk.held().current_price_thb == 12


# --- paid from a salary, or held from before ------------------------------------------------------


def test_a_purchase_paid_from_a_salary_leaves_cash_alone_and_records_a_deposit(desk):
    row = desk.trade(units=9000, paid_outside_cash=True, date=_ago(40))  # more than the cash at hand
    assert (row["Cash_Adjusted"], desk.cash, desk.deposits(), desk.held().units) == ("NO", 50000, 90000, 9000)
    (entry, _) = desk.cash_flows.list_cash_flows()
    assert (entry["date"], entry["amount"], entry["can_undo"], entry["with_trade"]) == (_ago(40), 90000, False, True)
    with pytest.raises(ValueError, match="ยกเลิกที่รายการซื้อ"):
        desk.cash_flows.undo_cash_flow(entry["event_id"])


def test_the_deposit_follows_a_correction_and_a_cancellation(desk):
    tx = desk.trade(units=100, paid_outside_cash=True)["Transaction_ID"]
    desk.ledger.edit_transaction(tx, units=300)
    assert (desk.deposits(), desk.cash) == (3000, 50000)
    desk.ledger.edit_transaction(tx, timestamp=f"{_ago(3)} 12:00:00")
    assert (desk.deposits(), desk.cash_flows.list_cash_flows()[0]["amount"]) == (3000, 3000)
    assert _ago(3) in {f["date"] for f in desk.cash_flows.list_cash_flows()}
    desk.ledger.edit_transaction(tx, notes="เดือนแรก")
    assert len(desk.cash_flows.list_cash_flows()) == 6  # 50,000 first; then in, out, in, out, in

    desk.ledger.void_transaction(tx)
    desk.ledger.void_transaction(tx)
    assert (desk.deposits(), desk.cash, desk.held()) == (0, 50000, None)


def test_removing_the_holding_cancels_its_deposits(desk):
    desk.trade(paid_outside_cash=True)
    desk.trade(symbol="COOP_TWO", paid_outside_cash=True)
    desk.trading.structured_remove_holding(COOP)
    assert (desk.deposits(), desk.cash) == (1000, 50000)
    desk.trading.structured_batch_remove_holdings(["COOP_TWO"])
    assert (desk.deposits(), desk.cash) == (0, 50000)


def test_nothing_is_kept_when_saving_fails_halfway(desk, monkeypatch):
    monkeypatch.setattr("tools.portfolio.transaction_store._canonical", MagicMock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        desk.trade(paid_outside_cash=True)
    monkeypatch.undo()
    events = desk.repo.store.list_cash_flow_events("default")
    assert len(events) == 1 and not events[0]["payload"].get("trade_id")


@pytest.mark.parametrize("wrong", [{"asset_type": "Stock"}, {"action": "sell"}])
def test_only_a_purchase_of_cooperative_shares_can_be_paid_that_way(desk, wrong):
    desk.trade()
    symbol = "AAA" if "asset_type" in wrong else COOP
    with pytest.raises(ValueError, match="เท่านั้น"):
        desk.trade(symbol=symbol, units=1, paid_outside_cash=True, **wrong)


def test_money_paid_in_is_not_a_profit_of_the_day(desk):
    saved: list[dict] = []
    history = MagicMock()
    history.read_history.side_effect = lambda **_: list(saved)
    history.upsert_snapshot.side_effect = lambda _pid, row: saved.append(row)
    performance = PortfolioPerformanceService(desk.repo, history, MagicMock())
    performance.record_performance_snapshot(refresh_prices=False)
    desk.trade(units=100, paid_outside_cash=True)
    desk.trade(units=200)  # from cash
    performance.record_performance_snapshot(refresh_prices=False)
    assert (saved[1]["Flow_Coverage_Status"], saved[1]["Net_External_Flow_THB"]) == ("COMPLETE", "1000.00")
    assert D(saved[1]["Total_NAV"]) - D(saved[0]["Total_NAV"]) == 1000


# --- prices and results ---------------------------------------------------------------------------


def _coop_holding(**more):
    values = dict(symbol=COOP, asset_type="Coop", units=1000, avg_cost_thb=10, current_price_thb=10,
                  market_value_thb=10000, price_as_of="2020-01-01")
    return Holding(**{**values, **more})


def test_no_market_is_asked_for_a_price_or_company_data():
    equity, fund = MagicMock(), MagicMock()
    adapter = CompositeMarketPriceAdapter(equity_provider=equity, fund_provider=fund)
    state = PortfolioState(name="t", last_updated="x", holdings=[_coop_holding()])
    assert adapter.refresh_portfolio_prices(state) == {}
    equity.fetch_fundamentals.side_effect = lambda s, force=False: {h.symbol: "asked" for h in s.holdings}
    assert COOP not in adapter.fetch_fundamentals(state)
    equity.fetch_quote.assert_not_called()
    assert fund.mock_calls == []
    assert PriceYFinanceAdapter().refresh_portfolio_prices(state) == {}
    assert state.holdings[0].current_price_thb == 10
    assert not is_listed_security(state.holdings[0])


def _row(symbol, day, units, price, asset_type="", action="BUY"):
    return {
        "Transaction_ID": f"{symbol}-{day}", "Timestamp": f"{day} 12:00:00", "Symbol": symbol, "Action": action,
        "Units": str(units), "Price": str(price), "Currency": "THB", "FX_Rate": "", "Cash_Adjusted": "YES",
        "Net_Amount": str(units * price), "Realized_PnL_THB": "", "Related_Transaction_ID": "", "Notes": "",
        "Asset_Type": asset_type,
    }


class Market:
    """Closes of AAA rising from 10 to 15; knows nothing about a cooperative."""

    def fetch_closes(self, symbol, currency, start):
        if symbol not in ("AAA", "SPY"):
            raise ValueError(f"no price history for {symbol}")
        return PriceHistory("Stock", (("2026-12-21", D(10)), ("2026-12-22", D(12)), ("2026-12-24", D(15))))

    def fetch_usd_thb(self, start):
        return (("2026-12-01", D(30)),)


STOCK = _row("AAA", "2026-12-21", 100, 10)
SHARES = _row(COOP, "2026-11-01", 1000, 10, "Coop")


def test_rebuilt_history_values_the_shares_at_the_purchase_price_without_calling_it_an_estimate():
    trades = [STOCK, SHARES, _row(COOP, "2026-12-22", 100, 11, "Coop")]
    prices = fetch_ledger_prices(Market(), trades)
    assert prices.assets[COOP].closes == (("2026-11-01", D(10)), ("2026-12-22", D(11)))
    rebuilt = rebuild_history(trades, prices.assets, prices.usd_thb, date(2026, 12, 25))
    assert rebuilt.rows[-1]["Asset_Class_Values_THB"]["Coop"] == "12100.00"
    assert COOP not in rebuilt.estimated


class Results:
    def __init__(self, folder, trades, flows=()):
        self.trades, self.flows, waiting = trades, list(flows), []
        self.service = YearlyReportService(
            self, self, Market(), YearlyReportStoreAdapter(folder),
            clock=lambda: datetime(2026, 12, 25, 9, 0, tzinfo=BANGKOK_TZ), start=waiting.append,
        )
        self.service.get_report()
        for build in waiting:
            build()
        self.report = self.service.get_report()

    def read_trade_log(self, _pid):
        return self.trades

    def load_state(self, _pid):
        held = [SimpleNamespace(symbol=t["Symbol"], units=D(t["Units"]), asset_type=t["Asset_Type"] or "Stock",
                                status="active", dividend_rounds=[]) for t in self.trades]
        return SimpleNamespace(holdings=held, closed_dividend_rounds=[], fx_rates={"USDTHB": 30.0})

    def cash_flow_events_since_reset(self, _pid):
        return self.flows

    def read_history(self, _pid):
        return []


def test_the_results_tab_is_the_same_with_and_without_cooperative_shares(tmp_path):
    without = Results(tmp_path / "a", [STOCK]).report
    paid_in = {"event_id": "f1", "action": "deposit", "amount_native_decimal": "10000", "occurred_at_utc": "2026-11-01",
               "payload": {"trade_id": SHARES["Transaction_ID"], "amount_thb_decimal": "10000"}}
    report = Results(tmp_path / "b", [STOCK, SHARES], [paid_in]).report
    assert report["years"][0]["profit"] == "500.00"
    assert report["years"] == without["years"]
    assert (without["not_counted"], report["not_counted"]) == ([], [COOP])


def test_the_results_tab_of_a_portfolio_with_cooperative_shares_only(tmp_path):
    report = Results(tmp_path, [SHARES]).report
    assert (report["years"], report["problem"]["reason"], report["not_counted"]) == ([], "no_trades", [COOP])
    assert yearly_report_service.REPORT_FORMAT > 4


# --- advice ---------------------------------------------------------------------------------------


def _stock(symbol, value=10000):
    return Holding(symbol=symbol, asset_type="Stock", units=100, avg_cost_thb=value / 100, current_price_thb=value / 100,
                   market_value_thb=value, price_as_of=TODAY.isoformat())


def _advise(holdings, **more):
    state = PortfolioState(name="t", last_updated="x", holdings=holdings, fx_rates={"USDTHB": 35.0})
    state.summary.total_value_thb = sum(h.market_value_thb for h in holdings)
    return evaluate_portfolio_advisory(portfolio_state=state, equity_sidecars={}, **more)


@pytest.mark.parametrize("name", ["สหกรณ์ออมทรัพย์ตัวอย่าง", "สหกรณ์ทองคำ REIT", "PTT"])
def test_only_the_type_decides_the_class(name):
    assert classify_asset_type(name, asset_type_raw="Coop", name=name) == "COOP"


def test_advice_keeps_the_shares_whatever_their_price_date_and_size():
    own_limit = StockCap(D("5"), True)
    report = _advise([_coop_holding(market_value_thb=90000, units=9000), _stock("AAA")], stock_cap=own_limit)
    advice = next(h for h in report.holdings_advisory if h.symbol == COOP)
    assert advice.evaluation_track == AssetEvaluationTrack.TRACK_3_LOCKED_VEHICLE
    assert advice.action_code not in (AdvisoryActionCode.TRIM_OVERWEIGHT, AdvisoryActionCode.ACCUMULATE_NOW)
    assert (advice.lot_sizing, advice.native_currency) == (None, "THB")
    assert "ถอนได้ตามระเบียบสหกรณ์" in advice.action_rationale
    assert [w for w in report.anomaly_warnings if w.ticker == COOP] == []
    assert report.total_nav_thb == 100000


def test_concentration_and_risk_shares_are_those_of_the_other_assets():
    others = [_stock(f"D{i}") for i in range(4)]
    alone, mixed = _advise(others), _advise([*others, _coop_holding(market_value_thb=60000, units=6000)])
    # As parts of the whole portfolio the four are smaller with the shares beside them
    assert mixed.risk_radar.top_1_weight_pct <= alone.risk_radar.top_1_weight_pct
    assert mixed.risk_radar.hhi <= alone.risk_radar.hhi
    coop = next(h for h in mixed.holdings_advisory if h.symbol == COOP)
    assert not coop.risk_contribution_pct


def test_look_through_gives_the_shares_a_group_of_their_own():
    report = LookThroughCalculator.calculate(
        [_coop_holding(market_value_thb=90000), _stock("AAA")], {}, stock_cap=StockCap(D("5"), True)
    )
    sectors = {s.sector_name: s.weight_pct for s in report.sector_exposure}
    assert sectors["Cooperative Shares"] == D("90.00")
    assert [h.ticker for h in report.holdings_exposure] == ["AAA"]


def test_roundtable_sees_no_large_bet_in_the_shares():
    holding = {"symbol": COOP, "asset_type": "Coop", "market_value_thb": 90000, "current_weight_pct": 90}
    other = {"symbol": "AAA", "asset_type": "Stock", "market_value_thb": 10000, "current_weight_pct": 10}
    text = "\n".join(_build_portfolio_overview_lines(
        portfolio_state={"holdings": [holding, other]}, nav_thb="100000", cash_pct=None,
    ))
    assert COOP in text and "Top-1 = AAA" in text


def test_the_ai_that_sorts_buckets_is_told_what_the_shares_are():
    state = PortfolioState(name="t", last_updated="x", holdings=[_coop_holding()],
                           allocation_targets=[AllocationTarget(bucket_id="safe", name="Safe", target_percent=100)])
    (item,) = _describe_holdings(state, _holding_weights(state), None)
    assert "สหกรณ์" in item["about"] and "pe_ratio" not in item


def test_the_stock_calendar_does_not_look_the_shares_up():
    portfolio, resolver, calendar = MagicMock(), MagicMock(), MagicMock()
    portfolio.get_state.return_value = SimpleNamespace(holdings=[_coop_holding(), _stock("AAA")])
    portfolio.get_watchlist.return_value = SimpleNamespace(items=[])
    PortfolioCalendarApplicationService(portfolio, resolver, calendar).get_calendar()
    resolver.resolve.assert_called_once_with("AAA")


def test_the_pension_plan_counts_the_shares_as_fixed_income():
    outside = PortfolioState(name="t", last_updated="x", holdings=[
        _coop_holding(market_value_thb=30000), _stock("PTT", 60000),
        Holding(symbol="BOND_A", asset_type="Bond", units=1, market_value_thb=10000, sector="Fixed Income"),
    ])
    pension = PortfolioState(name="p", last_updated="x", holdings=[
        Holding(symbol="PVD_DEMO_FI", asset_type="PVD", units=1000, market_value_thb=10000)])
    plan, reader, funds, macro, axis, analyst = (MagicMock() for _ in range(6))
    plan.get_plan_config.return_value = PvdPlanConfig(plan_name="t", funds=[
        PvdSelectableFundConfig(fund_code="PVD_DEMO_FI", display_name="FI", asset_class="FIXED_INCOME", region="Thailand"),
        PvdSelectableFundConfig(fund_code="PVD_DEMO_EQ", display_name="EQ", asset_class="EQUITY_GLOBAL", region="Global"),
    ])
    reader.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="Main", is_default=True), PortfolioMeta(id="pension", name="PVD")]
    reader.get_portfolio_state.side_effect = lambda portfolio_id="default": pension if portfolio_id == "pension" else outside
    funds.fetch_constituents.return_value = None
    funds.fetch_nav_series.return_value = []
    macro.get_latest_macro_strategy.return_value = macro.get_latest_sector_rotation.return_value = None
    axis.get_confirmed_investment_axis.return_value = None
    analyst.analyze_fund_signals.return_value = ({}, "")
    sidecar = MagicMock()
    sidecar.load.return_value = sidecar.get.return_value = None
    PvdAllocationService(
        plan_config_port=plan, portfolio_reader=reader, fund_data_port=funds, macro_reader=macro, axis_reader=axis,
        ai_analyst=analyst, sidecar_port=sidecar,
    ).recommend_ai_assisted("pension", PvdRecommendRequestDTO(scope="total_wealth"))
    weights = analyst.analyze_fund_signals.call_args[0][0]["external_asset_class_weights_pct"]
    assert weights == {"equity": 60.0, "fixed": 40.0, "gold": 0.0}
