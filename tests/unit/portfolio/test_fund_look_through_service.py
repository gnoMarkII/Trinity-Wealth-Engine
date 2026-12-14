"""Unit tests for FundLookThroughService Single Source of Truth PVD proxy overrides."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional
from unittest.mock import MagicMock

from application.portfolio.fund_look_through_service import FundLookThroughService
from tools.portfolio.ports.thai_fund_port import (
    FundConstituentsData,
    FundHoldingItem,
    FundSectorItem,
)


@dataclass
class _StubProxyFundConfig:
    fund_code: str
    proxy_symbol: Optional[str] = None


@dataclass
class _StubPlanConfig:
    funds: List[_StubProxyFundConfig] = field(default_factory=list)


@dataclass
class _StubHolding:
    symbol: str
    asset_type: str = "PVD"
    market_value_thb: float = 100000.0
    company_name: str = ""
    sector: str = ""


@dataclass
class _StubSummary:
    market_value_thb: float = 100000.0


@dataclass
class _StubPortfolioState:
    holdings: List[_StubHolding] = field(default_factory=list)
    pvd_plan_config: Optional[_StubPlanConfig] = None
    summary: _StubSummary = field(default_factory=_StubSummary)


class _FakePortfolioReader:
    def __init__(self, states: Dict[str, _StubPortfolioState], portfolio_ids: Optional[List[str]] = None) -> None:
        self._states = states
        self._portfolio_ids = portfolio_ids if portfolio_ids is not None else list(states.keys())

    def get_current_portfolio_state(self, refresh_prices: bool = False, portfolio_id: str = "default"):
        if portfolio_id not in self._states:
            raise KeyError(f"Unknown portfolio {portfolio_id}")
        return self._states[portfolio_id]

    def list_portfolio_ids(self) -> List[str]:
        return list(self._portfolio_ids)


class _FakeFundPort:
    def __init__(self, payload_by_symbol: Dict[str, FundConstituentsData]) -> None:
        self.payload_by_symbol = payload_by_symbol
        self.calls: List[str] = []

    def fetch_constituents(self, symbol: str):
        self.calls.append(symbol)
        return self.payload_by_symbol.get(symbol)


def _sample_constituents(symbol: str, company: str = "Sea Ltd", ticker: str = "SE") -> FundConstituentsData:
    return FundConstituentsData(
        fund_id=f"ID_{symbol}",
        symbol=symbol,
        as_of_date="2026-12-01",
        master_fund_name=f"Master {symbol}",
        master_fund_ticker="MAS",
        top_holdings=[
            FundHoldingItem(name=company, percent=Decimal("10.0"), ticker=ticker, asset_type="EQUITY"),
        ],
        sector_breakdown=[
            FundSectorItem(sector_name_th="เทคโนโลยี", sector_name_en="Technology", percent=Decimal("25.0")),
        ],
        asset_allocation={"equity": Decimal("100.0")},
    )


def test_get_fund_constituents_uses_pvd_plan_config_override_without_mutating_cache():
    cached_payload = _sample_constituents("B-ASEAN", company="DBS Group", ticker="D05")
    reader = _FakePortfolioReader(
        states={
            "port_pvd": _StubPortfolioState(
                holdings=[_StubHolding(symbol="PVD_SINSA_ASEN")],
                pvd_plan_config=_StubPlanConfig(
                    funds=[_StubProxyFundConfig(fund_code="pvd_sinsa_asen", proxy_symbol="B-ASEAN")]
                ),
            )
        }
    )
    fund_port = _FakeFundPort({"B-ASEAN": cached_payload})
    svc = FundLookThroughService(portfolio_reader=reader, fund_port=fund_port)

    result = svc.get_fund_constituents("PVD_SINSA_ASEN", portfolio_id="port_pvd")
    dto = svc.get_fund_constituents_dto("PVD_SINSA_ASEN", portfolio_id="port_pvd")

    assert fund_port.calls == ["B-ASEAN", "B-ASEAN"]
    assert result is not None
    assert result.symbol == "PVD_SINSA_ASEN"
    assert result.top_holdings[0].ticker == "D05"
    assert cached_payload.symbol == "B-ASEAN"
    assert dto is not None
    assert dto.symbol == "PVD_SINSA_ASEN"
    assert dto.top_holdings[0].ticker == "D05"


def test_get_fund_constituents_scans_portfolios_and_prefers_portfolio_holding_symbol():
    reader = _FakePortfolioReader(
        portfolio_ids=["default", "port_pvd"],
        states={
            "default": _StubPortfolioState(
                holdings=[],
                pvd_plan_config=_StubPlanConfig(
                    funds=[_StubProxyFundConfig(fund_code="PVD_SINSA_CUSTOM", proxy_symbol="OLD-PROXY")]
                ),
            ),
            "port_pvd": _StubPortfolioState(
                holdings=[_StubHolding(symbol="PVD_SINSA_CUSTOM")],
                pvd_plan_config=_StubPlanConfig(
                    funds=[_StubProxyFundConfig(fund_code="PVD_SINSA_CUSTOM", proxy_symbol="NEW-PROXY")]
                ),
            ),
        },
    )
    fund_port = _FakeFundPort(
        {
            "OLD-PROXY": _sample_constituents("OLD-PROXY", ticker="OLD"),
            "NEW-PROXY": _sample_constituents("NEW-PROXY", ticker="NEW"),
        }
    )
    svc = FundLookThroughService(portfolio_reader=reader, fund_port=fund_port)

    dto = svc.get_fund_constituents_dto("PVD_SINSA_CUSTOM")

    assert fund_port.calls == ["NEW-PROXY"]
    assert dto is not None
    assert dto.symbol == "PVD_SINSA_CUSTOM"
    assert dto.top_holdings[0].ticker == "NEW"


def test_get_portfolio_look_through_uses_proxy_override_for_pvd_holdings():
    reader = _FakePortfolioReader(
        states={
            "port_pvd": _StubPortfolioState(
                holdings=[
                    _StubHolding(symbol="PVD_SINSA_ASEN", market_value_thb=60000.0),
                    _StubHolding(symbol="PVD_FALLBACK", market_value_thb=40000.0),
                ],
                pvd_plan_config=_StubPlanConfig(
                    funds=[
                        _StubProxyFundConfig(fund_code="PVD_SINSA_ASEN", proxy_symbol="B-ASEAN"),
                        _StubProxyFundConfig(fund_code="PVD_FALLBACK", proxy_symbol=None),
                    ]
                ),
                summary=_StubSummary(market_value_thb=100000.0),
            )
        }
    )
    fund_port = _FakeFundPort(
        {
            "B-ASEAN": _sample_constituents("B-ASEAN", company="Sea Ltd", ticker="SE"),
            "PVD_FALLBACK": _sample_constituents("PVD_FALLBACK", company="PTT", ticker="PTT.BK"),
        }
    )
    svc = FundLookThroughService(portfolio_reader=reader, fund_port=fund_port)

    report = svc.get_portfolio_look_through("port_pvd")

    assert fund_port.calls == ["B-ASEAN", "PVD_FALLBACK"]
    tickers = {h.ticker: h for h in report.holdings_exposure}
    assert "SE" in tickers
    assert tickers["SE"].source_funds[0][0] == "PVD_SINSA_ASEN"
    assert "PTT" in tickers
    assert tickers["PTT"].market == "TH"
    assert tickers["PTT"].source_funds[0][0] == "PVD_FALLBACK"


def test_get_fund_constituents_fail_open_with_magicmock_and_exceptions():
    mock_reader = MagicMock()
    mock_reader.get_current_portfolio_state.side_effect = RuntimeError("vault unavailable")
    fund_port = _FakeFundPort({"SCBS&P500E": _sample_constituents("SCBS&P500E", ticker="MSFT")})

    svc = FundLookThroughService(portfolio_reader=mock_reader, fund_port=fund_port)
    dto = svc.get_fund_constituents_dto("SCBS&P500E")

    assert fund_port.calls == ["SCBS&P500E"]
    assert dto is not None
    assert dto.symbol == "SCBS&P500E"
    assert dto.top_holdings[0].ticker == "MSFT"

    # Non-raising MagicMock (truthy attributes must not crash _build_pvd_proxy_map)
    truthy_mock_reader = MagicMock()
    svc2 = FundLookThroughService(portfolio_reader=truthy_mock_reader, fund_port=fund_port)
    dto2 = svc2.get_fund_constituents_dto("SCBS&P500E")
    assert dto2 is not None
    assert dto2.top_holdings[0].ticker == "MSFT"
