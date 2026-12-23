"""Stocks whose share price and accounts are in different currencies, through every reader of the accounts.

Add each new reader of statement figures here: with one currency for both, a wrong label goes unnoticed.
"""
import json
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest

from core.equity_analytics.currency_basis import resolve_currency_basis
from tools.content.briefing_evidence import build_briefing_evidence
from tools.content.youtube_pitcher import _financial_snapshot_reference
from tools.market import financial_autopsy, peer_valuation
from tools.market.asset_resolver import AssetClass, ResolvedAsset
from tools.market.fundamentals_currency import normalize_fundamentals
from tools.market.fx_quote import FxQuote
from tools.market.notebooklm_bundle_formatter import format_financials
from tools.market.terminal_v2.adapters.sec_edgar_adapter import SecEdgarAdapter

# symbol, market, price currency, currency the quote claims, currency of the accounts
STOCKS = [
    ("TSM", "US", "USD", "TWD", "TWD"),
    ("PBR", "US", "USD", "BRL", "USD"),  # the quote is wrong about these accounts
    ("BANPU.BK", "TH", "THB", "USD", "USD"),
    ("PTTEP.BK", "TH", "THB", "USD", "THB"),
    ("AAPL", "US", "USD", "USD", "USD"),
]
END = "2025-12-31"


def _autopsy(monkeypatch, symbol, market, trading, claimed, stated):
    frame = lambda **rows: pd.DataFrame({END: list(rows.values())}, index=[k.replace("_", " ") for k in rows])
    monkeypatch.setattr(financial_autopsy, "_AUTOPSY_SUCCESS_CACHE", {})
    monkeypatch.setattr(financial_autopsy, "_AUTOPSY_ERROR_CACHE", {})
    monkeypatch.setattr(financial_autopsy, "_fetch_autopsy_raw", lambda *a: (
        {"currency": trading, "financialCurrency": claimed, "marketCap": 5000.0},
        frame(Total_Revenue=1000.0, Net_Income=200.0), frame(Free_Cash_Flow=250.0), frame(Total_Debt=500.0),
        None, None, stated,
    ))
    asset = ResolvedAsset(
        raw_symbol=symbol, provider_symbol=symbol, market=market, confidence="high", eligible_for_financial_autopsy=True,
        asset_class=AssetClass.STOCK_TH if market == "TH" else AssetClass.STOCK_US,
    )
    return financial_autopsy.get_financial_autopsy(asset).snapshot


@pytest.mark.parametrize(("symbol", "market", "trading", "claimed", "accounts"), STOCKS)
def test_report_labels_accounts_and_market_value_apart(monkeypatch, symbol, market, trading, claimed, accounts):
    snap = _autopsy(monkeypatch, symbol, market, trading, claimed, {END: accounts})
    assert (snap.currency, snap.statement_currency) == (trading, accounts)
    assert snap.market_cap_formatted == f"5,000.00 {trading}"
    assert [snap.revenue_formatted, snap.net_income_formatted, snap.fcf_formatted, snap.total_debt_formatted] == [
        f"{v}.00 {accounts}" for v in ("1,000", "200", "250", "500")
    ]


@pytest.mark.parametrize(("symbol", "market", "trading", "claimed", "accounts"), STOCKS)
def test_video_evidence_uses_the_currency_of_the_accounts(monkeypatch, symbol, market, trading, claimed, accounts):
    ref = _financial_snapshot_reference(_autopsy(monkeypatch, symbol, market, trading, claimed, {END: accounts}))
    assert (ref.revenue, ref.market_cap) == (f"1,000.00 {accounts}", f"5,000.00 {trading}")
    pitch = SimpleNamespace(pitch_id="p", investigation_mode="stock", source_event_ids=[], primary_anchor_event_id="")
    bundle = build_briefing_evidence(pitch=pitch, matched_sources=[], macro_snapshot=None, financial_snapshots=[ref])
    units = {e.unit for e in bundle.evidence_items if e.metric_name.startswith(symbol) and "Payout" not in e.metric_name}
    assert units == {accounts}


def test_unconfirmed_currency_is_not_guessed(monkeypatch):
    snap = _autopsy(monkeypatch, "TSM", "US", "USD", "TWD", None)
    assert snap.statement_currency is None
    assert snap.revenue_formatted == "1,000.00 reported currency"
    assert _autopsy(monkeypatch, "AAPL", "US", "USD", "USD", None).statement_currency == "USD"


@pytest.mark.parametrize(("symbol", "market", "trading", "claimed", "accounts"), STOCKS)
def test_valuation_gets_every_figure_in_the_price_currency(monkeypatch, symbol, market, trading, claimed, accounts):
    snap = _autopsy(monkeypatch, symbol, market, trading, claimed, {END: accounts})
    result = normalize_fundamentals(
        {"currency": trading, "financialCurrency": claimed, "totalDebt": 100.0}, snap, trading,
        fx_fetcher=lambda a, b: FxQuote(a, b, Decimal("0.5"), END, f"{a}{b}=X"),
    )
    assert result.basis.is_usable
    assert result.info["totalDebt"] == (100.0 if claimed == trading else 50.0)
    assert result.autopsy.periods[0].total_debt == (500.0 if accounts == trading else 250.0)
    assert (result.autopsy.currency, result.autopsy.statement_currency) == (trading, trading)


@pytest.mark.parametrize(("financial", "stated", "revenue"), [
    ("USD", "CAD", 1000), (None, "CAD", 1000),  # the quote names one currency, the accounts another
    ("TWD", "USD", 1000), ("TWD", "TWD", 30),  # revenue contradicts the stated currency
    ("TWD", "EUR", None), ("TWD", None, None),
])
def test_contradicting_currencies_stop_the_valuation(financial, stated, revenue):
    basis = resolve_currency_basis("USD", financial, Decimal("0.03"), revenue, 1000, stated)
    assert (basis.status, basis.is_usable) == ("statement_currency_unknown", False)


def _facts(tmp_path, unit, debt_unit=None):
    row = lambda value, u: {"units": {u: [{"val": value, "end": END if u == unit else "2020-12-31", "filed": "2026-02-10", "form": "10-K"}]}}
    path = tmp_path / "facts.json"
    path.write_text(json.dumps({"entityName": "X", "facts": {"us-gaap": {
        "Revenues": row(1000, unit), "NetCashProvidedByUsedInOperatingActivities": row(300, unit),
        "PaymentsToAcquirePropertyPlantAndEquipment": row(100, unit), "LongTermDebtNoncurrent": row(600, debt_unit or unit),
    }}}), encoding="utf-8")
    return SecEdgarAdapter(facts_fixture_path=path).get_company_facts("NVDA")


@pytest.mark.parametrize(("unit", "revenue"), [("CAD", "CAD 1,000"), ("USD", "$1,000")])
def test_sec_figures_carry_the_currency_filed_in(tmp_path, monkeypatch, unit, revenue):
    from tools.macro import terminal_v2_tools
    from tools.market.terminal_v2.application.cache import serialize_cache_object

    facts = _facts(tmp_path, unit)
    assert facts.reporting_currency == unit
    monkeypatch.setattr(terminal_v2_tools, "get_terminal_data_service", lambda: SimpleNamespace(get_sec_financials=lambda s: facts))
    assert f"`{revenue}`" in terminal_v2_tools.fetch_sec_financial_facts.invoke({"symbol": "X"})
    text = format_financials(SimpleNamespace(
        ticker="X", market="US", sec_financials=serialize_cache_object(facts), financials=None, latest_analysis=None,
    ))
    assert f"Summary Metrics ({unit})" in text and f"**Revenue:** `{revenue}" in text


def test_sec_figure_left_in_an_old_currency_is_not_combined(tmp_path):
    facts = _facts(tmp_path, "CAD", debt_unit="USD")
    assert (facts.revenue_usd, facts.long_term_debt_usd, facts.debt_to_ocf_ratio) == (1000.0, None, None)


def test_peer_ratio_mixing_two_currencies_is_dropped(monkeypatch):
    quotes = {"PTTEP.BK": ("THB", "USD"), "PTT.BK": ("THB", "THB")}
    monkeypatch.setattr(peer_valuation, "_TH_SECTOR_PEER_BASKETS", {"Energy": list(quotes)})
    monkeypatch.setattr(peer_valuation, "_get_peer_info_cached", lambda s: {
        "currency": quotes[s][0], "financialCurrency": quotes[s][1], "trailingPE": 9.0, "enterpriseToEbitda": 5.0,
    })
    assert [(p["pe"], p["ev_ebitda"]) for p in peer_valuation.fetch_peer_metrics("Energy", "X", "TH")] == [(9.0, None), (9.0, 5.0)]
