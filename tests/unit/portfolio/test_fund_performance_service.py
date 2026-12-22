"""Unit tests for application/portfolio/fund_performance_service.py."""
from datetime import date, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from application.portfolio.fund_performance_ports import (
    FundCompareValidationError,
    FundDataUnavailableError,
    FundNotFoundError,
)
from application.portfolio.fund_performance_service import FundPerformanceService
from core.portfolio.fund_performance_models import FundFacts, FundNavHistory


def _series(days: int = 40):
    start = date(2025, 1, 1)
    return tuple(
        ((start + timedelta(days=i)).isoformat(), Decimal("10.0000") + Decimal(i) * Decimal("0.05"))
        for i in range(days)
    )


def _mock_reader(portfolios: dict):
    reader = MagicMock()
    reader.get_current_portfolio_state.side_effect = lambda portfolio_id="default": portfolios[portfolio_id]
    reader.list_portfolio_ids.return_value = list(portfolios.keys())
    return reader


def test_single_fetch_nav_history_and_holding_badge():
    series = _series(40)
    fund_port = MagicMock()
    fund_port.fetch_nav_history.return_value = FundNavHistory(
        status="OK",
        requested_symbol="B-GLOBAL",
        resolved_symbol="B-GLOBAL",
        fund_id="FID1",
        resolution_source="EXACT",
        series=series,
        fetched_at="2026-12-20T00:00:00Z",
    )
    fund_port.get_fund_name.return_value = "กองทุนเปิดบัวหลวงโกลบอล (ไม่จ่ายเงินปันผล)"

    state_p1 = SimpleNamespace(
        holdings=[
            SimpleNamespace(symbol="B-GLOBAL", market_value_thb=25000, status="active"),
            SimpleNamespace(symbol="MSFT", market_value_thb=75000, status="active"),
        ],
        pvd_plan_config=None,
    )
    svc = FundPerformanceService(_mock_reader({"p1": state_p1}), fund_port)
    dto = svc.get_fund_performance_dto("B-GLOBAL", timeframe="3Y", portfolio_id="p1")

    fund_port.fetch_nav_history.assert_called_once_with("B-GLOBAL")
    assert not hasattr(fund_port, "fetch_nav") or fund_port.fetch_nav.call_count == 0
    assert dto.resolution_source == "EXACT"
    assert dto.resolved_proxy_symbol is None
    assert dto.is_stale is False
    assert dto.is_held_in_portfolio is True
    assert dto.portfolio_weight_pct == 25.0
    assert dto.dividend_policy == "NON_PAYING"
    assert dto.latest_nav == float(series[-1][1])


def test_plan_override_and_builtin_pvd_provenance():
    series = _series(30)
    fund_port = MagicMock()
    fund_port.fetch_nav_history.return_value = FundNavHistory(
        status="STALE",
        requested_symbol="K-CHANGE-A(A)",
        resolved_symbol="K-CHANGE-A(A)",
        fund_id="FID2",
        resolution_source="EXACT",
        series=series,
        fetched_at="2026-12-10T00:00:00Z",
    )
    fund_port.get_fund_name.return_value = "เค ช่วงโกลบอล"

    state_pvd = SimpleNamespace(
        holdings=[SimpleNamespace(symbol="PVD_US_EQ", market_value_thb=100000, status="active")],
        pvd_plan_config=SimpleNamespace(
            funds=[SimpleNamespace(fund_code="PVD_US_EQ", proxy_symbol="K-CHANGE-A(A)")]
        ),
    )
    svc = FundPerformanceService(_mock_reader({"pvd1": state_pvd}), fund_port)
    dto = svc.get_fund_performance_dto("PVD_US_EQ", timeframe="1Y", portfolio_id="pvd1")

    fund_port.fetch_nav_history.assert_called_once_with("K-CHANGE-A(A)")
    assert dto.symbol == "PVD_US_EQ"
    assert dto.resolved_proxy_symbol == "K-CHANGE-A(A)"
    assert dto.resolution_source == "PLAN_OVERRIDE"
    assert dto.is_stale is True
    assert dto.is_held_in_portfolio is True
    assert dto.portfolio_weight_pct == 100.0

    # When portfolio_id is None, holding fields are None
    dto_no_pid = svc.get_fund_performance_dto("PVD_US_EQ", timeframe="1Y", portfolio_id=None)
    assert dto_no_pid.is_held_in_portfolio is None
    assert dto_no_pid.portfolio_weight_pct is None


def test_builtin_pvd_provenance_preserved():
    fund_port = MagicMock()
    fund_port.fetch_nav_history.return_value = FundNavHistory(
        status="OK",
        requested_symbol="PVD_SINSA_GLOB",
        resolved_symbol="B-GLOBAL",
        fund_id="FID1",
        resolution_source="BUILTIN_PVD",
        series=_series(25),
        fetched_at="2026-12-20T00:00:00Z",
    )
    fund_port.get_fund_name.return_value = "บัวหลวงโกลบอล"

    svc = FundPerformanceService(_mock_reader({"default": SimpleNamespace(holdings=[], pvd_plan_config=None)}), fund_port)
    dto = svc.get_fund_performance_dto("PVD_SINSA_GLOB", timeframe="1Y", portfolio_id="default")
    assert dto.resolution_source == "BUILTIN_PVD"
    assert dto.resolved_proxy_symbol == "B-GLOBAL"
    assert dto.is_held_in_portfolio is False


def test_not_found_and_unavailable_raise_domain_errors():
    fund_port = MagicMock()
    svc = FundPerformanceService(_mock_reader({"default": SimpleNamespace(holdings=[], pvd_plan_config=None)}), fund_port)

    fund_port.fetch_nav_history.return_value = FundNavHistory(status="NOT_FOUND", requested_symbol="NOPE")
    with pytest.raises(FundNotFoundError):
        svc.get_fund_performance_dto("NOPE")

    fund_port.fetch_nav_history.return_value = FundNavHistory(status="UNAVAILABLE", requested_symbol="DOWN")
    with pytest.raises(FundDataUnavailableError):
        svc.get_fund_performance_dto("DOWN")


def test_search_and_compare_validation_and_duplicate_fund_id():
    fund_port = MagicMock()
    fund_port.search_funds.return_value = [
        {"symbol": "B-GLOBAL", "name": "บัวหลวงโกลบอล", "fund_id": "FID1"}
    ]
    fund_port.get_fund_name.return_value = "บัวหลวงโกลบอล"
    fund_port.fetch_constituents.side_effect = RuntimeError("fail-open")

    svc = FundPerformanceService(
        _mock_reader({"default": SimpleNamespace(holdings=[], pvd_plan_config=None)}),
        fund_port,
    )

    hits = svc.search_funds("GLOBAL", limit=10)
    assert len(hits) == 1 and hits[0].symbol == "B-GLOBAL"

    # Too few / duplicate symbols -> 422 validation error
    with pytest.raises(FundCompareValidationError):
        svc.compare_funds_dto(["B-GLOBAL"])
    with pytest.raises(FundCompareValidationError):
        svc.compare_funds_dto(["B-GLOBAL", "b-global"])

    # Two distinct symbols resolving to the same fund_id -> 422 validation error
    def same_fid(sym):
        return FundNavHistory(
            status="OK",
            requested_symbol=sym,
            resolved_symbol="B-GLOBAL",
            fund_id="FID1",
            resolution_source="BUILTIN_PVD" if sym.startswith("PVD_") else "EXACT",
            series=_series(30),
        )

    fund_port.fetch_nav_history.side_effect = same_fid
    with pytest.raises(FundCompareValidationError, match="fund_id=FID1"):
        svc.compare_funds_dto(["B-GLOBAL", "PVD_SINSA_GLOB"])

    # Valid compare with 1 failed fund (2 usable remain) + fail-open constituents -> 200
    def partial_ok(sym):
        if sym == "FUND-A":
            return FundNavHistory(status="OK", requested_symbol=sym, resolved_symbol=sym, fund_id="F1", resolution_source="EXACT", series=_series(30))
        if sym == "FUND-B":
            return FundNavHistory(status="STALE", requested_symbol=sym, resolved_symbol=sym, fund_id="F2", resolution_source="EXACT", series=_series(30))
        return FundNavHistory(status="UNAVAILABLE", requested_symbol=sym)

    fund_port.fetch_nav_history.side_effect = partial_ok
    cmp_dto = svc.compare_funds_dto(["FUND-A", "FUND-B", "FUND-C"], timeframe="1Y")
    assert len(cmp_dto.funds) == 3
    assert len(cmp_dto.normalized_series) > 0
    assert cmp_dto.overlapping_holdings == []


def test_benchmark_overlay_and_advisory_batch():
    fund_series = _series(40)
    fx_series = tuple((d, Decimal("35.0000")) for d, _ in fund_series)
    master_series = tuple((d, Decimal("400.0000") + Decimal(i) * Decimal("1.5")) for i, (d, _) in enumerate(fund_series))

    fund_port = MagicMock()
    fund_port.fetch_nav_history.return_value = FundNavHistory(
        status="OK",
        requested_symbol="SCBS&P500E",
        resolved_symbol="SCBS&P500E",
        fund_id="F_SP",
        resolution_source="EXACT",
        series=fund_series,
        fetched_at="2026-12-20T00:00:00Z",
    )
    fund_port.get_fund_name.return_value = "ไทยพาณิชย์ เอสแอนด์พี 500"
    fund_port.fetch_constituents.return_value = SimpleNamespace(
        master_fund_ticker="IVV",
        master_price_symbol="IVV",
        master_fund_name="iShares Core S&P 500 ETF",
        top_holdings=[SimpleNamespace(name="Microsoft", ticker="MSFT", percent=Decimal("20.0"))],
    )
    bench_port = MagicMock()
    bench_port.fetch_adjusted_benchmark_series.return_value = master_series
    bench_port.fetch_daily_fx_series.return_value = fx_series

    svc = FundPerformanceService(
        _mock_reader({"default": SimpleNamespace(holdings=[], pvd_plan_config=None)}),
        fund_port,
        benchmark_port=bench_port,
    )
    dto = svc.get_fund_performance_dto("SCBS&P500E", timeframe="1Y", include_benchmark=True)
    assert dto.benchmark_overlay is not None
    assert dto.benchmark_overlay.status == "AVAILABLE"
    assert dto.benchmark_overlay.master_ticker == "IVV"
    assert dto.benchmark_overlay.fx_converted is True

    # Missing FX hides overlay
    bench_port.fetch_daily_fx_series.return_value = ()
    dto_no_fx = svc.get_fund_performance_dto("SCBS&P500E", timeframe="1Y", include_benchmark=True)
    assert dto_no_fx.benchmark_overlay is not None
    assert dto_no_fx.benchmark_overlay.status == "UNAVAILABLE_NO_FX"

    # Batch held-fund evaluation for advisory
    summary, warnings = svc.evaluate_held_funds_for_advisory(
        symbols=["FUND-A", "FUND-B"],
        portfolio_id="default",
        weights_by_symbol={"FUND-A": Decimal("10.0"), "FUND-B": Decimal("15.0")},
    )
    assert len(summary) == 2
    assert any(w.guardrail_code == "FUND_HIGH_OVERLAP" for w in warnings)


def test_fund_facts_flow_to_dto_and_fail_open():
    fund_port = MagicMock()
    fund_port.fetch_nav_history.return_value = FundNavHistory(
        status="OK", requested_symbol="F", resolved_symbol="F", fund_id="FID9", resolution_source="EXACT", series=_series(40)
    )
    fund_port.get_fund_name.return_value = "กองทุนทดสอบ"
    fund_port.fetch_fund_facts.return_value = FundFacts(
        dividend_policy="PAYING", currency="THB", fx_hedging="HEDGED", dividends=(("2025-01-20", Decimal("0.5")),)
    )
    fund_port.fetch_constituents.return_value = SimpleNamespace(
        master_fund_ticker="IWVL", master_fund_name="World Value", master_price_symbol="IWVL.L", top_holdings=[]
    )
    bench_port = MagicMock()
    bench_port.fetch_adjusted_benchmark_series.return_value = _series(40)
    svc = FundPerformanceService(
        _mock_reader({"default": SimpleNamespace(holdings=[], pvd_plan_config=None)}), fund_port, benchmark_port=bench_port
    )

    dto = svc.get_fund_performance_dto("F", timeframe="MAX", include_benchmark=True)
    fund_port.fetch_fund_facts.assert_called_once_with("FID9")
    assert (dto.return_basis, dto.dividend_data_quality, dto.dividend_policy) == ("TOTAL_RETURN", "COMPLETE", "PAYING")
    bench_port.fetch_adjusted_benchmark_series.assert_called_once_with("IWVL.L", "max")
    bench_port.fetch_daily_fx_series.assert_not_called()
    assert dto.benchmark_overlay.master_ticker == "IWVL"
    assert dto.benchmark_overlay.tracking_difference_pct > 0  # only the reinvested dividend differs

    fund_port.fetch_fund_facts.side_effect = RuntimeError("down")
    assert svc.get_fund_performance_dto("F").return_basis == "NAV_PRICE_ONLY"
