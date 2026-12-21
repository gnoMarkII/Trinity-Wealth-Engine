"""Tests for Portfolio Funds & Look-Through Routes."""
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_fund_look_through_service, get_fund_performance_service
from application.portfolio.fund_performance_ports import (
    FundCompareValidationError,
    FundDataUnavailableError,
    FundNotFoundError,
)
from schemas.fund_performance_schemas import (
    FundCompareItemDTO,
    FundCompareResponseDTO,
    FundNavPointDTO,
    FundPerformanceDTO,
    FundReturnMetricsDTO,
    FundRiskMetricsDTO,
    FundSearchItemDTO,
)
from schemas.portfolio_advisory_schemas import (
    FundConstituentsDTO,
    FundHoldingItemDTO,
    FundSectorItemDTO,
    LookThroughHoldingExposureDTO,
    PortfolioLookThroughReportDTO,
    TrueSectorExposureDTO,
)


@pytest.fixture
def mock_fund_dto():
    return FundConstituentsDTO(
        fund_id="F00000SP500",
        symbol="SCBS&P500E",
        as_of_date="2026-03-31",
        master_fund_name="iShares Core S&P 500 ETF",
        master_fund_ticker="IVV",
        top_holdings=[
            FundHoldingItemDTO(name="Microsoft Corporation", percent=7.1, ticker="MSFT", asset_type="EQUITY"),
            FundHoldingItemDTO(name="Apple Inc.", percent=6.9, ticker="AAPL", asset_type="EQUITY"),
        ],
        sector_breakdown=[
            FundSectorItemDTO(sector_name_th="เทคโนโลยี", sector_name_en="Information Technology", percent=31.5),
        ],
        asset_allocation={"equity": 99.04, "cash": 0.96},
    )


@pytest.fixture
def mock_look_through_dto():
    return PortfolioLookThroughReportDTO(
        portfolio_id="default",
        evaluated_at="2026-10-18T10:00:00Z",
        total_nav_thb=1000000.0,
        holdings_exposure=[
            LookThroughHoldingExposureDTO(
                ticker="MSFT",
                company_name="Microsoft Corporation",
                market="US",
                direct_value_thb=50000.0,
                direct_weight_pct=5.0,
                indirect_value_thb=21000.0,
                indirect_weight_pct=2.1,
                total_value_thb=71000.0,
                total_weight_pct=7.1,
                source_funds=[("SCBS&P500E", 21000.0)],
                is_cap_breached=False,
                is_hidden_concentration=False,
            )
        ],
        top_overlapped_stocks=[],
        sector_exposure=[
            TrueSectorExposureDTO(
                sector_name="Information Technology",
                sector_name_th="เทคโนโลยี",
                total_value_thb=350000.0,
                weight_pct=35.0,
                direct_stocks_pct=20.0,
                funds_pct=15.0,
                is_crowded=True,
            )
        ],
        hidden_concentration_warnings=[],
        cap_breached_count=0,
    )


def test_get_fund_constituents_success(authed_client, mock_fund_dto):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.get_fund_constituents_dto.return_value = mock_fund_dto
    app.dependency_overrides[get_fund_look_through_service] = lambda: mock_svc

    try:
        resp = authed_client.get("/api/portfolio/funds/SCBS&P500E/constituents")
        assert resp.status_code == 200
        data = resp.json()
        assert data["symbol"] == "SCBS&P500E"
        assert data["master_fund_ticker"] == "IVV"
        assert len(data["top_holdings"]) == 2
        assert data["top_holdings"][0]["ticker"] == "MSFT"
    finally:
        app.dependency_overrides.pop(get_fund_look_through_service, None)


def test_get_fund_constituents_not_found(authed_client):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.get_fund_constituents_dto.return_value = None
    app.dependency_overrides[get_fund_look_through_service] = lambda: mock_svc

    try:
        resp = authed_client.get("/api/portfolio/funds/UNKNOWN/constituents")
        assert resp.status_code == 404
    finally:
        app.dependency_overrides.pop(get_fund_look_through_service, None)


def test_get_portfolio_look_through_success(authed_client, mock_look_through_dto):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.get_portfolio_look_through_dto.return_value = mock_look_through_dto
    app.dependency_overrides[get_fund_look_through_service] = lambda: mock_svc

    try:
        resp = authed_client.get("/api/portfolio/default/look-through")
        assert resp.status_code == 200
        data = resp.json()
        assert data["portfolio_id"] == "default"
        assert len(data["holdings_exposure"]) == 1
        assert data["holdings_exposure"][0]["ticker"] == "MSFT"
        assert len(data["sector_exposure"]) == 1
        assert data["sector_exposure"][0]["is_crowded"] is True
    finally:
        app.dependency_overrides.pop(get_fund_look_through_service, None)


def _sample_perf_dto(symbol: str = "KT70/30-NT", is_stale: bool = False) -> FundPerformanceDTO:
    return FundPerformanceDTO(
        symbol=symbol,
        name_th="กรุงไทย 70/30",
        resolution_source="EXACT",
        latest_nav=12.5,
        latest_nav_date="2026-12-18",
        daily_percent_change=0.4,
        currency="THB",
        currency_source="DEFAULT",
        timeframe="3Y",
        effective_start_date="2024-01-02",
        effective_end_date="2026-12-18",
        observations=250,
        data_quality="FULL",
        is_stale=is_stale,
        fetched_at="2026-12-18T12:00:00Z",
        return_basis="NAV_PRICE_ONLY",
        dividend_policy="NOT_INDICATED",
        returns=FundReturnMetricsDTO(return_1y_pct=8.5, cagr_3y_pct=6.2),
        risk=FundRiskMetricsDTO(annualized_vol_pct=9.1, max_drawdown_pct=-7.4, sharpe_proxy=0.46),
        nav_series=[FundNavPointDTO(date="2026-12-18", nav=12.5, drawdown_pct=-1.2)],
    )


def test_get_fund_constituents_supports_slash_and_portfolio_id(authed_client, mock_fund_dto):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.get_fund_constituents_dto.return_value = mock_fund_dto
    app.dependency_overrides[get_fund_look_through_service] = lambda: mock_svc

    try:
        resp = authed_client.get("/api/portfolio/funds/KT70%2F30-NT/constituents?portfolio_id=pvd_main")
        assert resp.status_code == 200
        mock_svc.get_fund_constituents_dto.assert_called_once_with(
            symbol="KT70/30-NT",
            portfolio_id="pvd_main",
        )
    finally:
        app.dependency_overrides.pop(get_fund_look_through_service, None)


def test_get_fund_performance_success_and_encoded_symbols(authed_client):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.get_fund_performance_dto.return_value = _sample_perf_dto("PRINCIPAL VNEQ-A", is_stale=True)
    app.dependency_overrides[get_fund_performance_service] = lambda: mock_svc

    try:
        resp = authed_client.get("/api/portfolio/funds/PRINCIPAL%20VNEQ-A/performance?timeframe=3Y&portfolio_id=p1")
        assert resp.status_code == 200
        body = resp.json()
        assert body["symbol"] == "PRINCIPAL VNEQ-A"
        assert body["is_stale"] is True
        assert body["return_basis"] == "NAV_PRICE_ONLY"
        mock_svc.get_fund_performance_dto.assert_called_once_with(
            symbol="PRINCIPAL VNEQ-A",
            timeframe="3Y",
            portfolio_id="p1",
            include_benchmark=False,
        )
    finally:
        app.dependency_overrides.pop(get_fund_performance_service, None)


def test_get_fund_performance_slash_symbol(authed_client):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.get_fund_performance_dto.return_value = _sample_perf_dto("KT70/30-NT")
    app.dependency_overrides[get_fund_performance_service] = lambda: mock_svc

    try:
        resp = authed_client.get("/api/portfolio/funds/KT70%2F30-NT/performance?include_benchmark=true")
        assert resp.status_code == 200
        mock_svc.get_fund_performance_dto.assert_called_once_with(
            symbol="KT70/30-NT",
            timeframe="3Y",
            portfolio_id=None,
            include_benchmark=True,
        )
    finally:
        app.dependency_overrides.pop(get_fund_performance_service, None)


def test_get_fund_performance_404_503_422(authed_client):
    from api.main import app
    mock_svc = MagicMock()
    app.dependency_overrides[get_fund_performance_service] = lambda: mock_svc

    try:
        # Invalid timeframe -> 422
        assert authed_client.get("/api/portfolio/funds/B-GLOBAL/performance?timeframe=10Y").status_code == 422

        # Not found -> 404
        mock_svc.get_fund_performance_dto.side_effect = FundNotFoundError("not found")
        assert authed_client.get("/api/portfolio/funds/UNKNOWN/performance").status_code == 404

        # Upstream unavailable -> 503
        mock_svc.get_fund_performance_dto.side_effect = FundDataUnavailableError("upstream down")
        assert authed_client.get("/api/portfolio/funds/B-GLOBAL/performance").status_code == 503
    finally:
        app.dependency_overrides.pop(get_fund_performance_service, None)


def test_search_and_compare_routes(authed_client):
    from api.main import app
    mock_svc = MagicMock()
    mock_svc.search_funds.return_value = [
        FundSearchItemDTO(symbol="B-GLOBAL", name="บัวหลวงโกลบอล", fund_id="FID1")
    ]
    mock_svc.compare_funds_dto.return_value = FundCompareResponseDTO(
        timeframe="3Y",
        correlation_window="3Y",
        funds=[
            FundCompareItemDTO(symbol="B-GLOBAL", status="OK"),
            FundCompareItemDTO(symbol="K-CHANGE-A(A)", status="OK"),
        ],
    )
    app.dependency_overrides[get_fund_performance_service] = lambda: mock_svc

    try:
        # Static /search must not collide with {symbol:path}
        r_search = authed_client.get("/api/portfolio/funds/search?q=GLOBAL&limit=5")
        assert r_search.status_code == 200
        assert r_search.json()[0]["symbol"] == "B-GLOBAL"

        # Valid compare
        r_cmp = authed_client.post(
            "/api/portfolio/funds/compare",
            json={"symbols": ["B-GLOBAL", "K-CHANGE-A(A)"], "timeframe": "3Y"},
        )
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["funds"]) == 2

        # Too few symbols -> 422
        assert authed_client.post("/api/portfolio/funds/compare", json={"symbols": ["B-GLOBAL"]}).status_code == 422

        # Duplicate fund_id -> 422
        mock_svc.compare_funds_dto.side_effect = FundCompareValidationError("same fund_id")
        assert authed_client.post(
            "/api/portfolio/funds/compare",
            json={"symbols": ["B-GLOBAL", "PVD_SINSA_GLOB"]},
        ).status_code == 422

        # Unavailable -> 503
        mock_svc.compare_funds_dto.side_effect = FundDataUnavailableError("down")
        assert authed_client.post(
            "/api/portfolio/funds/compare",
            json={"symbols": ["A", "B"]},
        ).status_code == 503
    finally:
        app.dependency_overrides.pop(get_fund_performance_service, None)
