"""What each reader does with company data of an earlier day, when Yahoo gives nothing newer."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

from application.company_data.ports import CompanyDataUnavailableError
from core.company_data.models import CompanyAnswer, Part
from tests.tools.market.test_equity_quant_currency import _INFO, _run, patched  # noqa: F401
from tools.market import latest_price
from tools.market.company_data import yahoo_source
from tools.market.company_data.sqlite_store import SqliteCompanyStore
from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag
from tools.market.equity_report_formatter import _translate_flag, build_data_quality_flag_labels

INFO = {
    "quoteType": "EQUITY", "maxAge": 1, "shortName": "Test Company", "sector": "Technology", "trailingPE": 20.0, "forwardPE": 18.0,
    "currentPrice": 40.0, "targetMeanPrice": 45.0, "revenueGrowth": 0.1, "lastFiscalYearEnd": 1767139200, "recommendationKey": "buy",
}


@pytest.fixture
def keep(tmp_path, monkeypatch):
    """Yahoo is down; `keep(symbol, content, days)` puts an answer of so many days ago into the store and gives its day."""
    path = str(tmp_path / "company.sqlite")
    monkeypatch.setenv("COMPANY_DATA_DB_PATH", path)

    def down(symbol, session=None):
        raise RuntimeError("down")

    monkeypatch.setattr(yahoo_source, "read_info", down)

    def put(symbol, content=INFO, days=10):
        answer = CompanyAnswer(symbol, Part.PROFILE, "yahoo", datetime.now(timezone.utc) - timedelta(days=days), True, dict(content))
        SqliteCompanyStore(path).save(answer)
        return answer.day

    return put


@pytest.fixture
def ticker(monkeypatch):
    """The price of now, which is asked for apart from company data."""
    found = NS(fast_info={"lastPrice": 50.0}, recommendations=None, insider_transactions=None, calendar={})
    monkeypatch.setattr("yfinance.Ticker", lambda symbol, session=None: found)
    return found


@pytest.mark.parametrize("tool", ["technical.ingest_stock_momentum", "consensus.ingest_stock_consensus"])
def test_texts_name_the_day_and_take_the_price_of_now(keep, ticker, tool):
    from importlib import import_module

    module, name = tool.split(".")
    day = keep("AAA")
    text = getattr(import_module(f"tools.market.{module}"), name).func("AAA", "US")
    assert f"ทุกค่านอกจากราคาปัจจุบันเป็นของวันที่ {day}" in text
    assert "50.00 USD" in text and "40.00 USD" not in text


@pytest.mark.parametrize("last, price", [(12.5, 12.5), (0, None), (None, None)])
def test_no_price_is_no_price(ticker, last, price):
    ticker.fast_info = {"lastPrice": last}
    assert latest_price.get_latest_price("AAA") == price
    ticker.fast_info = {}
    assert latest_price.get_latest_price("AAA") is None


def test_position_review_says_so_and_leaves_out_the_quoted_pe(keep, ticker):
    from application.equity.position_review_service import PositionReviewApplicationService
    from tools.market.adapters.position_review_adapter import YFinancePositionReviewAdapter

    day = keep("AAA")
    profile = YFinancePositionReviewAdapter().get_stock_profile("AAA")
    assert (profile["data_from"], profile["trailing_pe"], profile["forward_pe"], profile["revenue_growth_pct"]) == (day, None, None, 10.0)
    candles = [NS(timestamp=(1767225600 + i * 86400) * 1000, close=100.0 + i) for i in range(300)]
    service = PositionReviewApplicationService(
        ohlcv_service=NS(get_ohlcv=lambda *a, **k: NS(candles=candles)), fundamentals_provider=NS(get_stock_profile=lambda _: profile),
    )
    assert any(day in gap for gap in service.run_position_review("AAA").honest_gaps)


def test_a_reader_with_no_place_for_the_day_takes_nothing(keep, ticker):
    from tools.market.adapters.equity_research import YFinanceAnalystProviderAdapter
    from tools.market.terminal_v2.adapters.yfinance_consensus_adapter import YFinanceConsensusAdapter

    keep("AAA")
    with pytest.raises(CompanyDataUnavailableError):
        YFinanceAnalystProviderAdapter().price_targets("AAA")
    with pytest.raises(ValueError):
        YFinanceConsensusAdapter._info("AAA")


def test_what_hardly_changes_may_be_old(keep):
    from tools.market.adapters.transcript_vault_adapter import YFinanceFiscalCalendarAdapter
    from tools.market.asset_resolver import _fetch_yf_info_blocking

    keep("AAA", days=400)
    assert _fetch_yf_info_blocking("AAA")["quoteType"] == "EQUITY"
    assert YFinanceFiscalCalendarAdapter().fiscal_year_end_month("AAA") == 12


def test_a_peer_with_an_old_pe_is_left_out(keep):
    from tools.market.peer_valuation import _SECTOR_PEER_BASKETS, fetch_peer_metrics

    old, recent = _SECTOR_PEER_BASKETS["Technology"][:2]
    keep(old)
    keep(recent, days=0.3)
    assert fetch_peer_metrics("Technology", "ZZZZ") == [{"symbol": recent, "pe": 20.0}]


def test_the_portfolio_keeps_its_own_figures(keep):
    from tools.portfolio.adapters.price_yfinance_adapter import PriceYFinanceAdapter
    from tools.portfolio.domain.models import Holding, PortfolioState

    day = keep("AAA")
    holding = Holding(symbol="AAA", asset_type="Stock", units=1, avg_cost_usd=1.0, pe_ratio=33.0)
    results = PriceYFinanceAdapter().fetch_fundamentals(PortfolioState(holdings=[holding], last_updated="2026-05-04"), force=True)
    assert day in results["AAA"] and "kept previous" in results["AAA"]
    assert holding.pe_ratio == 33.0


def test_stock_analysis_withholds_its_verdict_on_figures_that_are_too_old(keep, patched):  # noqa: F811
    patched.setattr(yahoo_source, "read_info", lambda symbol: (_ for _ in ()).throw(RuntimeError("down")))
    day = keep("TSM", {"quoteType": "EQUITY", "maxAge": 1, **_INFO})
    d = _run()
    flags = d["data_quality_flags"]
    assert {f"company_data_old:profile:{day}", *(f"company_data_too_old:{of}" for of in ("valuation", "dcf", "reverse_dcf"))} <= set(flags)
    assert not [f for f in flags if f in ("missing_valuation_metrics", "missing_own_pe:peer_relative")]  # not missing but withheld
    assert d["dcf_result"] is None and d["reverse_dcf_result"]["is_actionable"] is False
    assert (d["value_score"], d["peer_relative_score"], d["pe_ratio"]) == (None, None, 23.0)  # the figure itself stays, with its day


def test_stock_analysis_goes_on_with_figures_of_the_last_trading_day(keep, patched):  # noqa: F811
    patched.setattr(yahoo_source, "read_info", lambda symbol: (_ for _ in ()).throw(RuntimeError("down")))
    day = keep("TSM", {"quoteType": "EQUITY", "maxAge": 1, **_INFO}, days=0.3)
    flags = _run()["data_quality_flags"]
    assert f"company_data_old:profile:{day}" in flags and not [f for f in flags if f.startswith("company_data_too_old")]


def test_stock_analysis_names_half_an_answer(patched):  # noqa: F811
    patched.setattr(yahoo_source, "read_info", lambda symbol: {k: v for k, v in _INFO.items() if k != "maxAge"} | {"quoteType": "EQUITY"})
    assert "company_data_half:profile" in _run()["data_quality_flags"]


def test_the_page_shows_the_day_in_words():
    flag = "company_data_old:statements:2026-05-04"
    assert build_data_quality_flag_labels([flag])[flag]["label"] == "งบการเงินเป็นของวันที่ 4 พ.ค. 2026"
    assert "งบการเงินเป็นของวันที่ 4 พ.ค. 2026" in _translate_flag(flag)
    assert categorize_equity_flag(flag) is EquityFlagCategory.DATA_GAP
