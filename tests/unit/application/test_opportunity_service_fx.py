"""Opportunity service never substitutes a default USD/THB rate (fail-closed FX)."""
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from application.portfolio.opportunity_service import PortfolioOpportunityService


@pytest.mark.parametrize(
    "fx_rates, expected",
    [({}, None), ({"USDTHB": 34.25}, Decimal("34.25"))],
)
def test_opportunity_fx_is_real_rate_or_none(monkeypatch, fx_rates, expected):
    state = SimpleNamespace(
        summary=SimpleNamespace(total_value_thb=100000.0, available_cash_thb=1000.0),
        fx_rates=fx_rates,
        holdings=[],
        allocation_targets=[],
    )
    reader = MagicMock()
    reader.get_current_portfolio_state.return_value = state
    pool = MagicMock()
    pool.discover_candidates.return_value = []
    svc = PortfolioOpportunityService(
        portfolio_reader=reader, fund_port=MagicMock(), equity_reader=MagicMock(),
        policy_reader=MagicMock(), macro_reader=MagicMock(), watchlist_reader=MagicMock(),
        candidate_pool_service=pool,
    )
    seen = {}

    def fake_evaluate_all(**kwargs):
        seen["fx"] = kwargs["usd_thb_fx_rate"]
        return MagicMock()

    import application.portfolio.opportunity_service as mod

    monkeypatch.setattr(mod.OpportunityEvaluator, "evaluate_all", staticmethod(fake_evaluate_all))
    monkeypatch.setattr(svc, "_convert_report_to_dto", lambda report: MagicMock())
    svc.get_opportunities(force_refresh=True)
    assert seen["fx"] == expected
