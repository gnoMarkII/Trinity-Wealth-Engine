"""Every price carries the day it is from, and advice does not trade on an old one."""
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from core.data_health import set_sink
from core.market_calendar import BANGKOK_TZ
from core.portfolio.price_age import max_price_age_days
from core.portfolio_advisory import guardrails
from core.portfolio_advisory.engine import evaluate_portfolio_advisory
from core.portfolio_advisory.guardrails import check_stale_portfolio_price
from tools.portfolio.adapters import price_yfinance_adapter, refresh_checks
from tools.portfolio.adapters.composite_price_adapter import CompositeMarketPriceAdapter
from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
from tools.portfolio.adapters.price_yfinance_adapter import PriceYFinanceAdapter
from tools.portfolio.domain.ledger_change import LedgerChange
from tools.portfolio.domain.models import Holding, PortfolioState
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.thai_fund_port import FundNavData, ThaiFundPricePort
from tools.portfolio.services.portfolio_state_service import PortfolioStateService
from tools.portfolio.services.trading_service import PortfolioTradingService
from tests.analyses import views

TODAY = datetime.now(BANGKOK_TZ).date()


def days_ago(days: int) -> str:
    return (TODAY - timedelta(days=days)).isoformat()


# --- the day is stored -------------------------------------------------------

def _stock(symbol="PTT", day="2026-01-05", **extra):
    return Holding(symbol=symbol, asset_type="Stock", units=100, avg_cost_thb=30, current_price_thb=31, price_as_of=day, **extra)


def _state(*holdings):
    return PortfolioState(last_updated="2026-01-05", fx_rates={"USDTHB": 35.0}, holdings=list(holdings))


@pytest.fixture
def equity():
    provider = MagicMock(spec=MarketPricePort)
    provider.fetch_fx_rate.return_value = (35.0, "live")
    provider.fetch_quote.side_effect = lambda symbol, ccy: (None if symbol == "DOWN" else 32.0, None)
    return provider


def _composite(equity):
    funds = MagicMock(spec=ThaiFundPricePort)
    funds.has_fund.side_effect = lambda symbol: symbol == "FUND-A"
    funds.fetch_nav.return_value = FundNavData(symbol="FUND-A", nav=12.5, nav_date="2026-09-04", percent_change=1.0)
    funds.get_fund_name.return_value = None
    return CompositeMarketPriceAdapter(equity_provider=equity, fund_provider=funds)


def test_only_a_price_that_arrived_gets_a_new_date(equity):
    fund = Holding(symbol="FUND-A", asset_type="Fund", units=10, avg_cost_thb=12)
    state = _state(_stock(), _stock("DOWN"), fund)
    _composite(equity).refresh_portfolio_prices(state)
    assert [h.price_as_of for h in state.holdings] == [TODAY.isoformat(), "2026-01-05", "2026-09-04"]


def test_the_stock_only_adapter_dates_its_prices_too(monkeypatch):
    adapter = PriceYFinanceAdapter()
    monkeypatch.setattr(adapter, "fetch_fx_rate", lambda *a, **k: (35.0, "live"))
    monkeypatch.setattr(adapter, "fetch_quote", lambda symbol, ccy: (None if symbol == "DOWN" else 32.0, None))
    state = _state(_stock(), _stock("DOWN"))
    adapter.refresh_portfolio_prices(state)
    assert [h.price_as_of for h in state.holdings] == [TODAY.isoformat(), "2026-01-05"]


def test_the_date_is_the_bangkok_day(monkeypatch):
    class EarlyMorning(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(refresh_checks, "datetime", EarlyMorning)
    monkeypatch.setattr(guardrails, "datetime", EarlyMorning)
    assert refresh_checks.today_in_bangkok() == "2026-12-25"
    assert check_stale_portfolio_price("2026-12-22", None) == (False, None)
    assert check_stale_portfolio_price("2026-12-21", None)[0] is True


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    return MarkdownVaultRepositoryAdapter()


def _saved(repo, symbol):
    return next(h for h in repo.load_state("default").holdings if h.symbol == symbol)


def test_trades_imports_and_refreshes_keep_the_date_on_disk(repo, equity):
    trading = PortfolioTradingService(repo, equity, MagicMock())
    result = trading.batch_import_holdings(
        [
            {"symbol": "PTT", "units": 100, "avg_cost": 30},
            {"symbol": "DOWN", "units": 100, "avg_cost": 30},
            {"symbol": "TYPED", "units": 100, "avg_cost": 30, "current_price": 33},
        ]
    )
    assert "Error" not in str(result)
    assert _saved(repo, "PTT").price_as_of == TODAY.isoformat()
    assert _saved(repo, "TYPED").price_as_of == TODAY.isoformat()
    assert _saved(repo, "DOWN").price_as_of is None  # its cost stands in for the price

    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        next(h for h in state.holdings if h.symbol == "CASH_THB").units = 100_000
        ptt = next(h for h in state.holdings if h.symbol == "PTT")
        ptt.price_as_of, ptt.current_price_thb = "2026-01-05", 31
        uow.commit(state, LedgerChange(kind="unchanged"))
    PortfolioStateService(repo, _composite(equity)).get_structured_portfolio_state(refresh_prices=True)
    assert _saved(repo, "PTT").price_as_of == TODAY.isoformat()
    assert _saved(repo, "DOWN").price_as_of is None


@pytest.mark.parametrize("currency", ["THB", "USD"])
def test_a_buy_entered_late_leaves_the_newer_market_price_alone(repo, equity, currency):
    trading = PortfolioTradingService(repo, equity, MagicMock())
    with repo.unit_of_work("default") as uow:
        state = uow.load_state()
        state.fx_rates["USDTHB"] = 35.0
        next(h for h in state.holdings if h.symbol == f"CASH_{currency}").units = 100_000
        uow.commit(state, LedgerChange(kind="unchanged"))

    def buy(price, day):
        trading.structured_execute_trade("AAA", "Stock", "buy", 10, price, currency=currency, exchange_rate=35, date=day)
        held = _saved(repo, "AAA")
        return (float(getattr(held, f"current_price_{currency.lower()}")), held.price_as_of,
                float(getattr(held, f"avg_cost_{currency.lower()}")), float(held.units))

    assert buy(30, "2026-03-02") == (30, "2026-03-02", 30, 10)
    value = _saved(repo, "AAA").market_value_thb
    assert buy(20, "2026-02-02") == (30, "2026-03-02", 25, 20)  # cost and units move, the price does not
    assert _saved(repo, "AAA").market_value_thb == value * 2
    assert buy(40, "2026-03-02")[:2] == (40, "2026-03-02")
    assert buy(50, "2026-04-02")[:2] == (50, "2026-04-02")


# --- the day is used ---------------------------------------------------------

@pytest.mark.parametrize(("price_day", "analysed", "stale", "code"), [
    (days_ago(0), None, False, None),
    (days_ago(3), None, False, None),
    (days_ago(4), None, True, "STALE_PORTFOLIO_PRICE"),
    (None, None, True, "STALE_PORTFOLIO_PRICE"),
    ("not a date", None, True, "STALE_PORTFOLIO_PRICE"),
    (days_ago(5), days_ago(0), True, "STALE_PORTFOLIO_PRICE"),
])
def test_price_age_rule(price_day, analysed, stale, code):
    is_stale, warning = check_stale_portfolio_price(price_day, analysed)
    assert (is_stale, warning and warning.guardrail_code) == (stale, code)


def _advise(price_day, *, value=50_000, kind="Stock", symbol="AAA", stance=None, stop=None):
    holding = NS(
        symbol=symbol, company_name=symbol, name=symbol, asset_type=kind, bucket_id="growth", status="active",
        currency="THB", market="TH", units=value / 10, market_value_thb=value, current_price=10.0,
        current_price_thb=10.0, current_price_usd=None, avg_cost_thb=10.0, avg_cost_usd=None,
        unrealized_pnl_percent=0, price_as_of=price_day,
    )
    cash = NS(symbol="CASH_THB", asset_type="cash_thb", bucket_id="cash", status="active", currency="THB",
              units=1_000_000 - value, market_value_thb=1_000_000 - value)
    signals = {symbol: {"market": "TH", "quant_signals": {
        "raw_analysis_price": 10.0,
        "deterministic_scorecard": {"core_conviction_score": 8.0, "business_conviction_score": 7.0, "action_stance": stance},
        "tactical_setup": {"price_stage": "STAGE_2_MARKUP", "buy_zone_min": 1.0, "buy_zone_max": 11.0,
                           "invalidation_stop_loss": stop},
    }}} if stance else {}
    report = evaluate_portfolio_advisory(
        NS(holdings=[holding, cash], fx_rates={"USDTHB": 34}, allocation_policy=None,
           allocation_targets=[NS(bucket_id="growth", name="growth", target_percent=50),
                               NS(bucket_id="cash", name="cash", target_percent=50)],
           summary=NS(usd_thb_rate=34, cash_balance_thb=1_000_000 - value)),
        equity_sidecars=views(signals),
    )
    return report, report.holdings_advisory[0]


@pytest.mark.parametrize(("fresh_action", "setup"), [
    ("ACCUMULATE_NOW", {"stance": "ACCUMULATE_NOW"}),
    ("ACCUMULATE_ON_DIP", {"stance": "ACCUMULATE_ON_DIP"}),
    ("URGENT_REDUCE", {"stance": "HOLD_WAIT", "stop": 11.0}),
    ("URGENT_REDUCE", {"stance": "REDUCE"}),
    ("TRIM_OVERWEIGHT", {"value": 400_000}),
    ("TRIM_OVERWEIGHT", {"value": 800_000, "kind": "Fund"}),
])
@pytest.mark.parametrize("price_day", [days_ago(11), None])
def test_no_order_in_either_direction_on_an_old_price(fresh_action, setup, price_day):
    assert _advise(days_ago(0), **setup)[1].action_code.value == fresh_action
    report, advice = _advise(price_day, **setup)
    assert advice.action_code.value == "WAIT_PRICE_REFRESH"
    assert advice.lot_sizing is None and not advice.is_immediate_execution
    assert [w.ticker for w in report.anomaly_warnings if w.guardrail_code == "STALE_PORTFOLIO_PRICE"] == ["AAA"]


def test_an_old_price_below_the_stop_level_says_to_hurry():
    advice = _advise(days_ago(8), stance="HOLD_WAIT", stop=11.0)[1]
    assert "หลุดจุดตัดขาดทุน" in advice.action_rationale and days_ago(8) in advice.action_rationale
    assert "หลุดจุดตัดขาดทุน" not in _advise(days_ago(8), stance="HOLD_WAIT", stop=9.0)[1].action_rationale


def _on(monkeypatch, *when):
    class Then(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(*when, 12, tzinfo=BANGKOK_TZ).astimezone(tz)

    monkeypatch.setattr(refresh_checks, "datetime", Then)
    monkeypatch.setattr(guardrails, "datetime", Then)


def test_a_source_stuck_on_one_price_goes_stale_even_when_refreshed_today(monkeypatch, equity):
    _on(monkeypatch, 2026, 12, 25)
    equity.fetch_quote.side_effect = lambda *_: (32.0, "2026-12-10")
    state = _state(_stock(day="2026-12-24"))
    notes = []
    set_sink(notes.append)
    try:
        _composite(equity).refresh_portfolio_prices(state)
    finally:
        set_sink(None)
    assert state.holdings[0].price_as_of == "2026-12-10"
    assert check_stale_portfolio_price(state.holdings[0].price_as_of, None, 7)[0] is True
    assert [(n.outcome.value, n.reason) for n in notes if n.dataset == "portfolio.prices"] == [
        ("suspect", "price is from 2026-12-10")]


@pytest.mark.parametrize(("price", "day", "kept"), [
    (31.0, None, "2026-01-05"),  # the same price with no date is not news
    (31.0000005, None, "2026-01-05"),  # nor is Yahoo's rounding noise
    (31.5, None, "2026-12-25"),
    (31.0, "2026-12-24", "2026-12-24"),  # flat, but the source says it traded
    (31.0, "2027-01-09", "2026-12-25"),
    (31.5, "junk", "2026-12-25"),
])
def test_which_day_a_price_gets(monkeypatch, price, day, kept):
    _on(monkeypatch, 2026, 12, 25)
    holding = _stock()
    refresh_checks.date_price(holding, price, "THB", day)
    assert holding.price_as_of == kept


def test_yahoo_says_when_the_price_last_traded(monkeypatch):
    close = datetime(2026, 12, 24, 18, 0, 2, tzinfo=timezone.utc).timestamp()  # early close in New York
    ticker = NS(fast_info=NS(last_price=466.63), history_metadata={"regularMarketTime": close})
    monkeypatch.setattr(price_yfinance_adapter.yf, "Ticker", lambda _: ticker)
    assert PriceYFinanceAdapter().fetch_quote("MSFT", "USD") == (466.63, "2026-12-25")
    del ticker.history_metadata
    assert PriceYFinanceAdapter().fetch_quote("MSFT", "USD") == (466.63, None)


@pytest.mark.parametrize(("kind", "currency", "price_day", "today", "stale"), [
    ("Stock", "USD", "2026-12-25", (2026, 12, 28), False),  # Christmas weekend, before New York opens
    ("Gold", "THB", "2026-12-24", (2026, 12, 28), True),
    ("Stock", "THB", "2026-12-30", (2027, 1, 4), False),  # Thai New Year closure
    ("Stock", "THB", "2026-12-20", (2026, 12, 28), True),
    ("Fund", "THB", "2026-12-23", (2027, 1, 2), False),
    ("RMF", "THB", "2026-12-23", (2027, 1, 3), True),
])
def test_each_kind_of_asset_has_its_own_limit(monkeypatch, kind, currency, price_day, today, stale):
    _on(monkeypatch, *today)
    assert check_stale_portfolio_price(price_day, None, max_price_age_days(kind, currency))[0] is stale


@pytest.mark.parametrize(("price_day", "analysed", "warns"), [
    ("2026-12-19", "2026-12-20", False),  # Friday's close, analysed on Sunday
    ("2026-12-19", "2026-12-21", False),
    ("2026-12-19", "2026-12-22", True),  # Monday's session is missing from the price
])
def test_an_analysis_is_newer_only_when_a_session_is_missing(monkeypatch, price_day, analysed, warns):
    _on(monkeypatch, 2026, 12, 22)
    stale, warning = check_stale_portfolio_price(price_day, analysed)
    assert not stale and (warning is not None) is warns


def test_a_provident_fund_has_no_market_price_to_age():
    report, advice = _advise(None, kind="PVD", symbol="PVD_BBLAM")
    assert advice.action_code.value == "HOLD_LOCKED_VEHICLE"
    assert not any(w.guardrail_code == "STALE_PORTFOLIO_PRICE" for w in report.anomaly_warnings)
