from decimal import Decimal
import csv
import io
from datetime import datetime, date, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.auth import require_session
from api.main import app
from tools.portfolio.models import Holding, PortfolioState, Summary


@pytest.fixture
def clean_portfolio(isolated_portfolio):
    """Fixture ensuring isolated portfolio directory per test."""
    pt = isolated_portfolio
    post, state = pt._load_or_init("default")
    state.fx_rates["USDTHB"] = 37.0
    state.summary = Summary(total_value_thb=100000.0, total_cost_basis_thb=100000.0)
    cash_thb = Holding(symbol="CASH_THB", asset_type="Cash", units=50000.0)
    cash_usd = Holding(symbol="CASH_USD", asset_type="Cash", units=5000.0)
    state.holdings = [cash_thb, cash_usd]
    pt._save(post, state, "default")
    return pt


def _write_trade_row(
    pt,
    pid: str,
    tx_id: str,
    timestamp: str,
    symbol: str,
    action: str,
    units: float,
    price: float,
    currency: str,
    fx_rate: float | None,
    cost_thb: float,
    realized_pnl: float | None = None,
    notes: str = "",
):
    """Helper to write raw trade ledger row with specified timestamp."""
    from tools.portfolio.constants import _TRADES_LOG_HEADER
    p = pt.trading._get_trades_log_filepath(pid)
    p.parent.mkdir(parents=True, exist_ok=True)
    is_new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(_TRADES_LOG_HEADER)
        writer.writerow([
            tx_id,
            timestamp,
            symbol,
            action,
            f"{units:g}",
            f"{price:.4f}",
            currency,
            f"{fx_rate:.4f}" if fx_rate is not None else "",
            f"{cost_thb:.2f}",
            f"{realized_pnl:+.2f}" if realized_pnl is not None else "",
            notes,
        ])


def test_trade_backdate_does_not_corrupt_global_fx_rate(clean_portfolio, monkeypatch):
    """Confirm backdated trade uses historical FX without mutating state.fx_rates['USDTHB']."""
    pt = clean_portfolio
    pid = "default"

    # Mock historical FX returning 34.50 on the isolated prices and trading modules
    monkeypatch.setattr(
        pt.prices,
        "fetch_fx_rate",
        lambda date_str=None, fallback_rate=None: (34.50, "historical"),
    )
    monkeypatch.setattr(
        pt.trading,
        "fetch_fx_rate",
        lambda date_str=None, fallback_rate=None: (34.50, "historical"),
    )
    monkeypatch.setattr(pt.prices, "_fetch_last_price", lambda sym: 150.0)

    state = pt.structured_execute_trade(
        symbol="AAPL",
        asset_type="Stock",
        action="buy",
        units=10,
        price=150.0,
        currency="USD",
        exchange_rate=None,  # left blank -> auto-resolve
        date="2023-01-15",
        portfolio_id=pid,
    )

    # Global FX rate must remain 37.0
    assert state.fx_rates["USDTHB"] == 37.0

    # Trades_Log should record FX_Rate 34.50 and Cost_THB = 10 * 150 * 34.5 = 51750.0
    trades_path = pt.trading._get_trades_log_filepath(pid)
    assert trades_path.exists()
    content = trades_path.read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(content)))
    assert len(rows) >= 2
    header = rows[0]
    trade_row = rows[1]
    fx_idx = header.index("FX_Rate")
    cost_idx = header.index("Cost_THB")
    assert trade_row[fx_idx] == "34.5000"
    assert trade_row[cost_idx] == "51750.00"


def test_fetch_fx_rate_source_reporting(clean_portfolio, monkeypatch):
    """Test fetch_fx_rate returns (rate, source) correctly for historical, live, and fallback."""
    pt = clean_portfolio

    # 1. Historical success
    mock_df = pd.DataFrame(
        {"Close": [34.5]},
        index=pd.to_datetime(["2023-01-15"]),
    )
    monkeypatch.setattr(pt.prices.yf, "download", lambda *args, **kwargs: mock_df)
    rate, source = pt.prices.fetch_fx_rate(date_str="2023-01-15", fallback_rate=36.0)
    assert rate == 34.5
    assert source == "historical"

    # 2. Historical fail -> fallback
    monkeypatch.setattr(pt.prices.yf, "download", lambda *args, **kwargs: None)
    rate, source = pt.prices.fetch_fx_rate(date_str="2023-01-15", fallback_rate=36.0)
    assert rate == 36.0
    assert source == "fallback"

    # 3. Live success
    monkeypatch.setattr(pt.prices, "_fetch_fx_rate", lambda: 36.8)
    rate, source = pt.prices.fetch_fx_rate(date_str=None, fallback_rate=36.0)
    assert rate == 36.8
    assert source == "live"


def _ledger_buy(tx_id, timestamp, symbol, units, price, currency, fx_rate):
    """Append a BUY row to the ledger the service reads (via its repository)."""
    import tools.portfolio as tp
    from tools.portfolio.domain.ledger_change import LedgerChange

    repo = tp.get_default_service()._cash_flow_service.repo
    row = {
        "Transaction_ID": tx_id, "Timestamp": timestamp, "Symbol": symbol, "Action": "BUY",
        "Units": f"{units:g}", "Price": f"{price:.4f}", "Currency": currency,
        "FX_Rate": f"{fx_rate:.4f}" if fx_rate is not None else "", "Cash_Adjusted": "NO",
    }
    with repo.unit_of_work("default") as uow:
        uow.commit(uow.load_state(), LedgerChange(kind="append", row=row, tx_id=tx_id))


class _FakeDividends:
    """DividendHistoryPort stand-in: symbol -> list of {ex_date, pay_date, dps, currency}."""

    def __init__(self, data):
        self.data = data
        self.queried = []
        self.markets = {}

    def fetch_dividend_history(self, symbols, markets=None):
        self.queried.extend(symbols)
        self.markets.update(markets or {})
        return {s: list(self.data.get(s, [])) for s in symbols}


class _FakeFx:
    """MarketPricePort stand-in for fetch_fx_rate only."""

    def __init__(self, rate=None):
        self.rate = rate

    def fetch_fx_rate(self, date_str=None, fallback_rate=None):
        if self.rate is None:
            return 36.5, "fallback"
        return self.rate, "historical"


def _wire(monkeypatch, dividends, fx_rate=None):
    import tools.portfolio as tp

    cash_flow = tp.get_default_service()._cash_flow_service
    monkeypatch.setattr(cash_flow, "dividend_provider", _FakeDividends(dividends))
    monkeypatch.setattr(cash_flow, "price_provider", _FakeFx(fx_rate))
    return cash_flow.dividend_provider


def _add_holding(pt, holding, pid="default"):
    post, state = pt._load_or_init(pid)
    state.holdings.append(holding)
    pt._save(post, state, pid)


def test_usd_dividend_uses_dated_fx_and_15pct_withholding(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=10.0, avg_cost_usd=150.0, current_price_usd=180.0))
    _ledger_buy("tx-test-01", "2023-01-01T10:00:00Z", "AAPL", 10.0, 150.0, "USD", 35.0)
    _wire(monkeypatch, {"AAPL": [
        {"ex_date": "2023-05-10", "pay_date": "2023-05-20", "dps": 0.24, "currency": "USD"},
        {"ex_date": "2023-08-08", "pay_date": "2023-08-18", "dps": 0.24, "currency": "USD"},
    ]}, fx_rate=35.0)

    res = pt.sync_dividends_from_history("default")
    assert res["synced_symbols"] == 1
    assert res["total_rounds"] == 2
    # 10 units * 0.24 * 35.0 * (1 - 0.15) = 71.40 per round -> total 142.80
    assert res["total_dividend_thb"] == 142.80
    assert {r["fx_source"] for r in res["details"]["AAPL"]} == {"historical"}
    assert res["fx_estimated_rounds"] == []


def test_usd_dividend_without_dated_fx_is_flagged_as_estimated(clean_portfolio, monkeypatch):
    """No dated market rate: the portfolio's current FX (37.0) is used and the round is flagged."""
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=10.0, avg_cost_usd=150.0, current_price_usd=180.0))
    _ledger_buy("tx-test-01", "2023-01-01T10:00:00Z", "AAPL", 10.0, 150.0, "USD", 35.0)
    _wire(monkeypatch, {"AAPL": [{"ex_date": "2023-05-10", "pay_date": "2023-05-20", "dps": 1.0, "currency": "USD"}]})

    res = pt.sync_dividends_from_history("default")
    rnd = res["details"]["AAPL"][0]
    assert rnd["fx_rate"] == 37.0  # never the 36.5 placeholder the provider returned
    assert rnd["fx_source"] == "portfolio_current"
    assert res["fx_estimated_rounds"] == ["AAPL 2023-05-10"]
    # 10 * 1.0 * 37.0 * 0.85
    assert res["total_dividend_thb"] == 314.50


def test_manual_dividend_holding_is_skipped(clean_portfolio, monkeypatch):
    """A manually maintained dividend total is never overwritten by a sync."""
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=10.0, avg_cost_usd=150.0,
                             accumulated_dividend_thb=999.0, dividend_source="manual"))
    _ledger_buy("tx-test-02", "2023-01-01T10:00:00Z", "AAPL", 10.0, 150.0, "USD", 35.0)
    provider = _wire(monkeypatch, {"AAPL": [{"ex_date": "2023-05-10", "dps": 1.0, "currency": "USD"}]}, fx_rate=35.0)

    res = pt.sync_dividends_from_history("default")
    assert "AAPL" in res["skipped_manual"]
    assert res["synced_symbols"] == 0
    assert provider.queried == []
    _, final_state = pt._load_or_init("default")
    final_aapl = pt._find_holding(final_state, "AAPL")
    assert final_aapl.accumulated_dividend_thb == 999.0
    assert final_aapl.dividend_source == "manual"


def test_thb_dividend_uses_10pct_withholding_without_fx(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=1000.0, avg_cost_thb=35.0, current_price_thb=36.0))
    _ledger_buy("tx-test-03", "2023-01-01T10:00:00Z", "PTT", 1000.0, 35.0, "THB", None)
    _wire(monkeypatch, {"PTT": [{"ex_date": "2023-09-01", "pay_date": "2023-09-20", "dps": 2.0, "currency": "THB"}]})

    res = pt.sync_dividends_from_history("default")
    assert res["synced_symbols"] == 1
    # 1000 units * 2.0 THB * (1 - 0.10 tax) = 1800.0 THB
    assert res["total_dividend_thb"] == 1800.0
    rnd = res["details"]["PTT"][0]
    assert rnd["tax_rate"] == 0.10
    assert rnd["fx_rate"] == 1.0 and rnd["fx_source"] == "native"


def test_anti_drift_summary(clean_portfolio, monkeypatch):
    """state.summary.total_accumulated_dividend equals the sum of holdings' accumulated dividends."""
    pt = clean_portfolio
    post, state = pt._load_or_init("default")
    state.holdings = [
        Holding(symbol="H1", asset_type="Stock", units=10.0, avg_cost_thb=100.0),
        Holding(symbol="H2", asset_type="Stock", units=10.0, avg_cost_thb=100.0),
    ]
    pt._save(post, state, "default")
    _ledger_buy("tx-h1", "2023-01-01T10:00:00Z", "H1", 10.0, 100.0, "THB", None)
    _ledger_buy("tx-h2", "2023-01-01T10:00:00Z", "H2", 10.0, 100.0, "THB", None)
    rec = [{"ex_date": "2023-09-01", "pay_date": "2023-09-20", "dps": 5.0, "currency": "THB"}]
    _wire(monkeypatch, {"H1": rec, "H2": rec})

    res = pt.sync_dividends_from_history("default")
    _, final_state = pt._load_or_init("default")
    expected_sum = sum((h.accumulated_dividend_thb or 0) for h in final_state.holdings)
    assert final_state.summary.total_accumulated_dividend == expected_sum
    assert float(final_state.summary.total_accumulated_dividend) == res["total_dividend_thb"] == 90.0


def test_received_vs_upcoming_partitioning(clean_portfolio, monkeypatch):
    """Rounds with a future pay_date are upcoming and excluded from accumulated_dividend_thb."""
    monkeypatch.setattr("tools.portfolio.domain.calculations.DIVIDENDS_CONFIRMED_FROM", "9999-12-31")
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="PG", asset_type="Stock", units=2.0, avg_cost_usd=140.0))
    _ledger_buy("tx-pg-buy", "2025-01-01T10:00:00Z", "PG", 2.0, 140.0, "USD", 35.0)
    d1 = date.today() - timedelta(days=100)
    d2 = date.today() - timedelta(days=10)
    _wire(monkeypatch, {"PG": [
        {"ex_date": d1.isoformat(), "pay_date": (d1 + timedelta(days=14)).isoformat(), "dps": 1.0, "currency": "USD"},
        {"ex_date": d2.isoformat(), "pay_date": (date.today() + timedelta(days=5)).isoformat(), "dps": 1.0, "currency": "USD"},
    ]}, fx_rate=37.0)

    res = pt.sync_dividends_from_history("default")
    assert res["total_rounds"] == 2
    assert res["total_received_rounds"] == 1
    assert res["total_upcoming_rounds"] == 1
    # 2.0 units * 1.0 * 37.0 * 0.85 = 62.90 THB ($1.70 native) each
    assert res["total_dividend_thb"] == 62.90
    assert res["total_upcoming_thb"] == 62.90

    _, final_state = pt._load_or_init("default")
    final_pg = pt._find_holding(final_state, "PG")
    assert final_pg.accumulated_dividend_thb == Decimal("62.90")
    assert final_pg.accumulated_dividend_native == Decimal("1.70")
    assert final_pg.upcoming_dividend_thb == Decimal("62.90")
    assert final_pg.upcoming_dividend_native == Decimal("1.70")
    assert len(final_pg.dividend_rounds) == 2
    assert final_pg.dividend_rounds[0].status == "upcoming"  # latest first
    assert final_pg.dividend_rounds[1].status == "received"
    assert final_state.summary.total_accumulated_dividend == Decimal("62.90")


def test_market_comes_from_holding_not_ticker_suffix(clean_portfolio, monkeypatch):
    """The service passes each holding's exchange; funds/gold are never looked up by ticker."""
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=100.0, avg_cost_thb=35.0))
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=1.0, avg_cost_usd=150.0))
    _add_holding(pt, Holding(symbol="KOF", asset_type="Stock", units=1.0, avg_cost_thb=10.0, market="US"))
    _add_holding(pt, Holding(symbol="SCBS&P500E", asset_type="Fund", units=10.0, avg_cost_thb=10.0))
    _add_holding(pt, Holding(symbol="GOLD-99.99", asset_type="Gold", units=1.0, avg_cost_usd=2000.0))
    _add_holding(pt, Holding(symbol="MYST", asset_type="Stock", units=1.0))
    provider = _wire(monkeypatch, {}, fx_rate=35.0)

    res = pt.sync_dividends_from_history("default")
    assert provider.markets == {"PTT": "TH", "AAPL": "US", "KOF": "US"}
    assert set(provider.queried) == {"PTT", "AAPL", "KOF"}
    assert res["skipped_no_market"] == ["MYST"]


def test_yfinance_adapter_maps_market_to_ticker_and_currency(monkeypatch):
    """Only the adapter knows yfinance's '.BK' convention; currency follows the market."""
    from tools.portfolio.adapters import dividend_yfinance_adapter as mod

    asked = []

    class _Ticker:
        def __init__(self, sym):
            asked.append(sym)
            self.dividends = pd.Series([1.0], index=pd.to_datetime(["2024-03-01"]))

    monkeypatch.setattr(mod.yf, "Ticker", _Ticker)
    out = mod.DividendYFinanceAdapter().fetch_dividend_history(
        ["PTT", "AAPL", "UNKNOWN"], markets={"PTT": "TH", "AAPL": "US"}
    )
    assert asked == ["PTT.BK", "AAPL"]
    assert out["PTT"][0]["currency"] == "THB"
    assert out["AAPL"][0]["currency"] == "USD"
    assert out["UNKNOWN"] == []


# --- Recorded payouts vs sync ------------------------------------------------------------

def _record_dividend(pt, symbol, amount, on):
    import tools.portfolio as tp

    tp.get_default_service().structured_record_income(
        income_type="Dividend", amount_thb=amount, source_symbol=symbol, date=on, portfolio_id="default"
    )


def test_recorded_dividend_survives_sync_and_replaces_matching_round(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=1000.0, avg_cost_thb=35.0))
    _ledger_buy("tx-ptt", "2023-01-01T10:00:00Z", "PTT", 1000.0, 35.0, "THB", None)
    # Actual cash received for the Sept round (after the broker's own deductions)
    _record_dividend(pt, "PTT", 1790.0, "2023-09-20")
    _, st = pt._load_or_init("default")
    assert pt._find_holding(st, "PTT").accumulated_dividend_thb == Decimal("1790.00")

    _wire(monkeypatch, {"PTT": [
        {"ex_date": "2023-09-01", "pay_date": "2023-09-18", "dps": 2.0, "currency": "THB"},  # settled by the record
        {"ex_date": "2024-03-01", "pay_date": "2024-03-20", "dps": 1.0, "currency": "THB"},  # not recorded
    ]})
    res = pt.sync_dividends_from_history("default")

    assert res["replaced_by_recorded"] == ["PTT 2023-09-01"]
    _, st = pt._load_or_init("default")
    ptt = pt._find_holding(st, "PTT")
    origins = sorted((r.origin, r.ex_date) for r in ptt.dividend_rounds)
    assert origins == [("recorded", "2023-09-20"), ("synced", "2024-03-01")]
    # 1790 recorded + 1000 * 1.0 * 0.9 synced = 2690, never 1790 + 1800 + 900
    assert ptt.accumulated_dividend_thb == Decimal("2690.00")
    assert st.summary.total_accumulated_dividend == Decimal("2690.00")
    assert res["total_dividend_thb"] == 2690.0

    # A second sync is stable (the record keeps replacing the same round)
    res2 = pt.sync_dividends_from_history("default")
    _, st = pt._load_or_init("default")
    assert pt._find_holding(st, "PTT").accumulated_dividend_thb == Decimal("2690.00")
    assert res2["replaced_by_recorded"] == ["PTT 2023-09-01"]


def test_unmatched_recorded_dividend_counts_on_top(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=1000.0, avg_cost_thb=35.0))
    _ledger_buy("tx-ptt", "2023-01-01T10:00:00Z", "PTT", 1000.0, 35.0, "THB", None)
    _record_dividend(pt, "PTT", 500.0, "2023-06-15")  # special payout the feed doesn't list
    _wire(monkeypatch, {"PTT": [{"ex_date": "2023-09-01", "pay_date": "2023-09-18", "dps": 2.0, "currency": "THB"}]})

    res = pt.sync_dividends_from_history("default")
    assert res["replaced_by_recorded"] == []
    _, st = pt._load_or_init("default")
    assert pt._find_holding(st, "PTT").accumulated_dividend_thb == Decimal("2300.00")  # 500 + 1800


def test_manual_dividend_total_is_kept_until_sync_is_resumed(clean_portfolio, monkeypatch):
    import tools.portfolio as tp

    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=1000.0, avg_cost_thb=35.0))
    _ledger_buy("tx-ptt", "2023-01-01T10:00:00Z", "PTT", 1000.0, 35.0, "THB", None)
    _wire(monkeypatch, {"PTT": [{"ex_date": "2023-09-01", "pay_date": "2023-09-18", "dps": 2.0, "currency": "THB"}]})
    pt.sync_dividends_from_history("default")

    svc = tp.get_default_service()
    state = svc.structured_edit_holding("PTT", accumulated_dividend_thb=5000.0)
    ptt = next(h for h in state.holdings if h.symbol == "PTT")
    assert ptt.dividend_source == "manual" and ptt.accumulated_dividend_thb == Decimal("5000.00")
    assert state.summary.total_accumulated_dividend == Decimal("5000.00")

    res = pt.sync_dividends_from_history("default")
    assert "PTT" in res["skipped_manual"]
    _, st = pt._load_or_init("default")
    assert pt._find_holding(st, "PTT").accumulated_dividend_thb == Decimal("5000.00")

    state = svc.structured_edit_holding("PTT", resume_dividend_sync=True)
    ptt = next(h for h in state.holdings if h.symbol == "PTT")
    assert ptt.dividend_source is None
    assert ptt.accumulated_dividend_thb == Decimal("1800.00")  # back to the synced rounds
    assert state.summary.total_accumulated_dividend == Decimal("1800.00")


# --- Deleting a recorded income ----------------------------------------------------------

def test_delete_recorded_dividend_reverses_cash_ytd_and_round(clean_portfolio, monkeypatch):
    import tools.portfolio as tp
    from tools.portfolio.domain.models import _now_iso

    pt = clean_portfolio
    svc = tp.get_default_service()
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=1000.0, avg_cost_thb=35.0))
    _ledger_buy("tx-ptt", "2023-01-01T10:00:00Z", "PTT", 1000.0, 35.0, "THB", None)
    _wire(monkeypatch, {"PTT": [{"ex_date": "2023-09-01", "pay_date": "2023-09-18", "dps": 2.0, "currency": "THB"}]})
    today = _now_iso()[:10]
    svc.structured_record_income(income_type="Interest", amount_thb=10_000.0, date=today)  # cash buffer
    state = svc.structured_record_income(income_type="Dividend", amount_thb=1790.0, source_symbol="PTT", date="2023-09-20")
    pt.sync_dividends_from_history("default")
    _, st = pt._load_or_init("default")
    assert pt._find_holding(st, "PTT").accumulated_dividend_thb == Decimal("1790.00")  # replaced the synced round
    cash_before = Decimal(str(pt._find_holding(st, "CASH_THB").units))
    ytd_before = Decimal(str(st.summary.passive_income_ytd))
    div_id = next(r.income_id for r in state.income_records if r.income_type == "Dividend")

    state = svc.delete_income(div_id)
    ptt = next(h for h in state.holdings if h.symbol == "PTT")
    assert [r.origin for r in ptt.dividend_rounds] == ["synced"] * len(ptt.dividend_rounds)
    assert Decimal(str(next(h for h in state.holdings if h.symbol == "CASH_THB").units)) == cash_before - Decimal("1790")
    # Dated in 2023, so it never was in this year's total
    assert Decimal(str(state.summary.passive_income_ytd)) == ytd_before
    assert [r.income_type for r in state.income_records] == ["Interest"]

    # The next sync counts the market round again (1000 * 2.0 * 0.9)
    pt.sync_dividends_from_history("default")
    _, st = pt._load_or_init("default")
    assert pt._find_holding(st, "PTT").accumulated_dividend_thb == Decimal("1800.00")
    assert st.summary.total_accumulated_dividend == Decimal("1800.00")


def test_delete_income_this_year_and_guards(clean_portfolio):
    import pytest as _pytest
    import tools.portfolio as tp
    from tools.portfolio.domain.errors import IncomeRecordNotFoundError, InsufficientCashError
    from tools.portfolio.domain.models import _now_iso

    pt = clean_portfolio
    svc = tp.get_default_service()
    state = svc.structured_record_income(income_type="Rental", amount_thb=3000.0, date=_now_iso()[:10])
    assert Decimal(str(state.summary.passive_income_ytd)) == Decimal("3000")
    inc_id = state.income_records[-1].income_id

    # Spend the cash: the reversal must not push cash negative
    pt._manage_cash_flow_locked(51_000.0, "withdraw", "THB")  # 53,000 -> 2,000 < 3,000
    with _pytest.raises(InsufficientCashError):
        svc.delete_income(inc_id)
    pt._manage_cash_flow_locked(51_000.0, "deposit", "THB")

    state = svc.delete_income(inc_id)
    assert Decimal(str(state.summary.passive_income_ytd)) == Decimal("0")
    assert state.income_records == []
    with _pytest.raises(IncomeRecordNotFoundError):
        svc.delete_income(inc_id)


# --- Recorded USD payouts & editing a recorded income ------------------------------------

def test_recorded_usd_dividend_carries_usd_equivalent(clean_portfolio, monkeypatch):
    import pytest as _pytest
    import tools.portfolio as tp

    pt = clean_portfolio
    svc = tp.get_default_service()
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=10.0, avg_cost_usd=150.0))
    _wire(monkeypatch, {}, fx_rate=35.0)  # dated market rate

    state = svc.structured_record_income(income_type="Dividend", amount_thb=350.0, source_symbol="AAPL", date="2026-05-15")
    aapl = next(h for h in state.holdings if h.symbol == "AAPL")
    rnd = aapl.dividend_rounds[0]
    assert (rnd.currency, rnd.fx_source, rnd.fx_rate, rnd.net_native, rnd.net_thb) == ("USD", "historical", 35.0, 10.0, 350.0)
    assert aapl.accumulated_dividend_thb == Decimal("350.00")
    assert aapl.accumulated_dividend_native == Decimal("10.0000")

    # No dated rate -> portfolio rate, flagged
    _wire(monkeypatch, {}, fx_rate=None)
    state = svc.structured_record_income(income_type="Dividend", amount_thb=370.0, source_symbol="AAPL", date="2026-08-15")
    rnd = next(r for r in next(h for h in state.holdings if h.symbol == "AAPL").dividend_rounds if r.ex_date == "2026-08-15")
    assert (rnd.fx_source, rnd.fx_rate, rnd.net_native) == ("portfolio_current", 37.0, 10.0)

    # Neither -> fail closed (a portfolio holding USD can't even be saved without a rate,
    # so exercise the round builder directly)
    _, st = pt._load_or_init("default")
    st.fx_rates = {}
    cash_flow = svc._cash_flow_service
    with _pytest.raises(ValueError, match="บันทึกปันผล AAPL"):
        cash_flow._recorded_dividend_round(st, pt._find_holding(st, "AAPL"), "inc_x", Decimal("100"), "2026-09-15")


def test_edit_recorded_dividend_moves_cash_by_difference_and_rebuilds(clean_portfolio, monkeypatch):
    import pytest as _pytest
    import tools.portfolio as tp
    from tools.portfolio.domain.errors import IncomeRecordNotFoundError, InsufficientCashError
    from tools.portfolio.domain.models import _now_iso

    pt = clean_portfolio
    svc = tp.get_default_service()
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=1000.0, avg_cost_thb=35.0))
    _ledger_buy("tx-ptt", "2023-01-01T10:00:00Z", "PTT", 1000.0, 35.0, "THB", None)
    this_year = _now_iso()[:4]
    state = svc.structured_record_income(income_type="Dividend", amount_thb=1000.0, source_symbol="PTT",
                                         date=f"{this_year}-01-01")
    inc_id = state.income_records[-1].income_id
    cash0 = Decimal(str(next(h for h in state.holdings if h.symbol == "CASH_THB").units))
    assert Decimal(str(state.summary.passive_income_ytd)) == Decimal("1000")

    # Typo fix 1000 -> 1790 and move to last year: cash +790, YTD drops to 0
    state = svc.edit_income(inc_id, amount_thb=1790.0, date=f"{int(this_year) - 1}-12-28", notes="ตรวจกับสลิปแล้ว")
    rec = state.income_records[-1]
    assert (rec.income_id, rec.amount_thb, rec.date, rec.notes) == (inc_id, Decimal("1790.00"), f"{int(this_year) - 1}-12-28", "ตรวจกับสลิปแล้ว")
    assert Decimal(str(next(h for h in state.holdings if h.symbol == "CASH_THB").units)) == cash0 + Decimal("790")
    assert Decimal(str(state.summary.passive_income_ytd)) == Decimal("0")
    ptt = next(h for h in state.holdings if h.symbol == "PTT")
    assert [(r.ex_date, r.net_thb, r.income_id) for r in ptt.dividend_rounds] == [(f"{int(this_year) - 1}-12-28", 1790.0, inc_id)]
    assert ptt.accumulated_dividend_thb == Decimal("1790.00")
    assert state.summary.total_accumulated_dividend == Decimal("1790.00")

    # Lowering needs the cash to take back
    pt._manage_cash_flow_locked(float(cash0 + Decimal("790")) - 100.0, "withdraw", "THB")  # leave 100
    with _pytest.raises(InsufficientCashError):
        svc.edit_income(inc_id, amount_thb=1000.0)
    with _pytest.raises(ValueError, match="ไม่มีการเปลี่ยนแปลง"):
        svc.edit_income(inc_id, amount_thb=1790.0)
    with _pytest.raises(IncomeRecordNotFoundError):
        svc.edit_income("inc_missing", amount_thb=1.0)


# --- Dividends of shares since sold, and this year's total -------------------------------

def _sell_all(pt, symbol, units, price, currency="USD"):
    import tools.portfolio as tp

    return tp.get_default_service().structured_execute_trade(
        symbol=symbol, asset_type="Stock", action="sell", units=units, price=price, currency=currency,
        exchange_rate=35.0 if currency == "USD" else None, portfolio_id="default",
    )


def _aapl_with_two_rounds(pt, monkeypatch, confirmed_from="9999-12-31"):
    """Paid last year and on this year's first day; from ``confirmed_from`` on a dividend waits for the user."""
    monkeypatch.setattr("tools.portfolio.domain.calculations.DIVIDENDS_CONFIRMED_FROM", confirmed_from)
    this_year = date.today().year
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=10.0, avg_cost_usd=150.0))
    _ledger_buy("tx-a", "2023-01-01T10:00:00Z", "AAPL", 10.0, 150.0, "USD", 35.0)
    provider = _wire(monkeypatch, {"AAPL": [
        {"ex_date": f"{this_year - 1}-05-10", "pay_date": f"{this_year - 1}-05-20", "dps": 0.24, "currency": "USD"},
        {"ex_date": f"{this_year - 1}-12-20", "pay_date": f"{this_year}-01-01", "dps": 0.24, "currency": "USD"},
    ]}, fx_rate=35.0)
    pt.sync_dividends_from_history("default")
    return provider


def test_dividends_stay_in_the_totals_after_the_shares_are_sold(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _aapl_with_two_rounds(pt, monkeypatch)
    _, state = pt._load_or_init("default")
    # 10 * 0.24 * 0.85 * 35 = 71.40 each; only the one paid this year is this year's income
    assert (state.summary.total_accumulated_dividend, state.summary.passive_income_ytd) == (Decimal("142.80"), Decimal("71.40"))

    _sell_all(pt, "AAPL", 10.0, 200.0)
    _, state = pt._load_or_init("default")
    assert pt._find_holding(state, "AAPL") is None
    assert (state.summary.total_accumulated_dividend, state.summary.passive_income_ytd) == (Decimal("142.80"), Decimal("71.40"))

    # Syncing again rebuilds them from the ledger instead of dropping or doubling them
    for _ in range(2):
        res = pt.sync_dividends_from_history("default")
        assert res["total_dividend_thb"] == 142.80 and res["fetch_failed"] == []
    _, state = pt._load_or_init("default")
    assert [r.symbol for r in state.closed_dividend_rounds] == ["AAPL", "AAPL"]
    assert state.summary.total_accumulated_dividend == Decimal("142.80")


def test_sync_finds_dividends_of_shares_sold_before_any_sync(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _add_holding(pt, Holding(symbol="BBY", asset_type="Stock", units=10.0, avg_cost_usd=70.0))
    _ledger_buy("tx-b", "2023-01-01T10:00:00Z", "BBY", 10.0, 70.0, "USD", 35.0)
    _ledger_buy("tx-g", "2023-01-01T10:00:00Z", "GOLD-99.99", 1.0, 1900.0, "USD", 35.0)
    _ledger_buy("tx-f", "2023-01-01T10:00:00Z", "KT-FUND-A", 10.0, 10.0, "THB", None)
    _sell_all(pt, "BBY", 10.0, 80.0)
    after_sale = (date.today() + timedelta(days=30)).isoformat()
    provider = _wire(monkeypatch, {"BBY": [
        {"ex_date": "2023-05-10", "pay_date": "2023-05-20", "dps": 1.0, "currency": "USD"},
        {"ex_date": after_sale, "pay_date": after_sale, "dps": 1.0, "currency": "USD"},
    ]}, fx_rate=35.0)

    res = pt.sync_dividends_from_history("default")

    assert provider.queried == ["BBY"] and provider.markets == {"BBY": "US"}  # not the gold or the fund
    assert res["total_dividend_thb"] == 297.50  # 10 * 1.0 * 0.85 * 35, and nothing after the sale
    _, state = pt._load_or_init("default")
    assert state.summary.total_accumulated_dividend == Decimal("297.50")


@pytest.mark.parametrize("answer", [{}, {"AAPL": []}], ids=["left out", "empty"])
@pytest.mark.parametrize("sold", [False, True])
def test_a_failed_lookup_keeps_the_earlier_rounds(clean_portfolio, monkeypatch, answer, sold):
    pt = clean_portfolio
    provider = _aapl_with_two_rounds(pt, monkeypatch)
    if sold:
        _sell_all(pt, "AAPL", 10.0, 200.0)
    monkeypatch.setattr(provider, "fetch_dividend_history", lambda symbols, markets=None: answer)

    res = pt.sync_dividends_from_history("default")

    assert res["fetch_failed"] == ["AAPL"]
    _, state = pt._load_or_init("default")
    assert state.summary.total_accumulated_dividend == Decimal("142.80")


def test_shares_bought_back_take_their_earlier_rounds_with_them(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    _aapl_with_two_rounds(pt, monkeypatch)
    _sell_all(pt, "AAPL", 10.0, 200.0)
    _add_holding(pt, Holding(symbol="AAPL", asset_type="Stock", units=5.0, avg_cost_usd=180.0))

    pt.sync_dividends_from_history("default")

    _, state = pt._load_or_init("default")
    assert state.closed_dividend_rounds == []
    assert len(pt._find_holding(state, "AAPL").dividend_rounds) == 2
    assert state.summary.total_accumulated_dividend == Decimal("142.80")


def test_recorded_dividend_of_sold_shares_counts_once_and_can_be_corrected(clean_portfolio, monkeypatch):
    import tools.portfolio as tp

    pt = clean_portfolio
    svc = tp.get_default_service()
    first_day = f"{date.today().year}-01-01"
    _add_holding(pt, Holding(symbol="PTT", asset_type="Stock", units=100.0, avg_cost_thb=35.0))
    _ledger_buy("tx-ptt", "2023-01-01T10:00:00Z", "PTT", 100.0, 35.0, "THB", None)
    _wire(monkeypatch, {})
    income_id = svc.structured_record_income(
        income_type="Dividend", amount_thb=200.0, source_symbol="PTT", date=first_day
    ).income_records[-1].income_id
    _sell_all(pt, "PTT", 100.0, 40.0, "THB")

    state = svc.edit_income(income_id, amount_thb=180.0)
    assert (state.summary.total_accumulated_dividend, state.summary.passive_income_ytd) == (Decimal("180.00"), Decimal("180.00"))
    state = svc.delete_income(income_id)
    assert state.closed_dividend_rounds == []
    assert (state.summary.total_accumulated_dividend, state.summary.passive_income_ytd) == (Decimal("0.00"), Decimal("0.00"))


def test_removing_a_holding_and_its_trades_removes_its_dividends(clean_portfolio, monkeypatch):
    import tools.portfolio as tp

    pt = clean_portfolio
    _aapl_with_two_rounds(pt, monkeypatch)
    _sell_all(pt, "AAPL", 10.0, 200.0)
    state = tp.get_default_service().structured_remove_holding("AAPL")
    assert state.closed_dividend_rounds == []
    assert state.summary.total_accumulated_dividend == Decimal("0.00")


def test_adapter_leaves_out_a_symbol_it_could_not_look_up(monkeypatch):
    from tools.portfolio.adapters import dividend_yfinance_adapter as mod

    def broken(symbol):
        raise RuntimeError("no network")

    monkeypatch.setattr(mod.yf, "Ticker", broken)
    assert mod.DividendYFinanceAdapter().fetch_dividend_history(["AAPL"], markets={"AAPL": "US"}) == {}


@pytest.mark.parametrize("sold", [False, True])
def test_a_confirmed_dividend_survives_a_sync_and_waits_again_once_undone(clean_portfolio, monkeypatch, sold):
    import tools.portfolio as tp

    pt = clean_portfolio
    svc = tp.get_default_service()._cash_flow_service
    _aapl_with_two_rounds(pt, monkeypatch, confirmed_from="2000-01-01")
    if sold:
        _sell_all(pt, "AAPL", 10.0, 200.0)

    def look():
        _, state = pt._load_or_init("default")
        held = pt._find_holding(state, "AAPL")
        rounds = held.dividend_rounds if held else state.closed_dividend_rounds
        return (
            sorted((r.ex_date, r.status, r.income_id) for r in rounds),
            pt._find_holding(state, "CASH_USD").units,
            state.summary.total_accumulated_dividend,
        )

    waiting = look()
    first, second = (r[0] for r in waiting[0])
    assert [r[1] for r in waiting[0]] == ["upcoming", "upcoming"] and waiting[2] == 0

    income_id = svc.confirm_dividend("AAPL", first).income_records[-1].income_id
    confirmed = look()
    # 10 * 0.24 * 0.85 = 2.04 USD, once
    assert confirmed == ([(first, "received", income_id), (second, "upcoming", None)], waiting[1] + Decimal("2.04"), Decimal("71.40"))
    pt.sync_dividends_from_history("default")
    assert look() == confirmed

    svc.delete_income(income_id)
    assert look() == waiting
    pt.sync_dividends_from_history("default")
    assert look() == waiting


def test_income_typed_in_by_hand_settles_a_dividend_that_was_waiting(clean_portfolio, monkeypatch):
    import tools.portfolio as tp

    pt = clean_portfolio
    _aapl_with_two_rounds(pt, monkeypatch, confirmed_from="2000-01-01")
    tp.get_default_service().structured_record_income(
        income_type="Dividend", amount_thb=70.0, source_symbol="AAPL", date=f"{date.today().year - 1}-05-21"
    )
    _, state = pt._load_or_init("default")
    assert sorted(r.status for r in pt._find_holding(state, "AAPL").dividend_rounds) == ["received", "upcoming"]


def test_a_trade_made_while_dividends_are_looked_up_is_kept(clean_portfolio, monkeypatch):
    """The lookup holds no lock, and its result is applied to the portfolio as it is afterwards."""
    pt = clean_portfolio
    provider = _aapl_with_two_rounds(pt, monkeypatch)
    look_up = provider.fetch_dividend_history

    def trade_meanwhile(symbols, markets=None):
        _add_holding(pt, Holding(symbol="NEW", asset_type="Stock", units=1.0, avg_cost_usd=10.0))
        _sell_all(pt, "AAPL", 10.0, 200.0)
        return look_up(symbols, markets)

    monkeypatch.setattr(provider, "fetch_dividend_history", trade_meanwhile)
    res = pt.sync_dividends_from_history("default")

    _, state = pt._load_or_init("default")
    assert pt._find_holding(state, "NEW") is not None and pt._find_holding(state, "AAPL") is None
    assert [r.symbol for r in state.closed_dividend_rounds] == ["AAPL", "AAPL"]
    assert state.summary.total_accumulated_dividend == Decimal("142.80")
    assert res["fetch_failed"] == ["NEW"]  # bought after the question was asked: next time


def test_a_dated_rate_once_found_is_not_replaced_by_todays(clean_portfolio, monkeypatch):
    pt = clean_portfolio
    provider = _aapl_with_two_rounds(pt, monkeypatch)
    _wire(monkeypatch, provider.data, fx_rate=None)  # the exchange rate source is down

    res = pt.sync_dividends_from_history("default")

    assert res["total_dividend_thb"] == 142.80 and res["fx_estimated_rounds"] == []
