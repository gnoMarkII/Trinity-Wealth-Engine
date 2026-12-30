"""The target lines on the price chart come from the newest analysis, not from the first one looked at."""
import json
from types import SimpleNamespace

from application.equity.service import EquityValuationApplicationService
from tests.analyses import views


class _Ledger:
    def __init__(self):
        self.rows = []

    def latest(self, ticker):
        return max(self.rows, key=lambda r: r["evaluated_at"], default=None)

    def record(self, **row):
        self.rows.append({
            **row,
            "scenarios_json": json.dumps(row["scenarios"]),
            "input_snapshot_json": json.dumps(row["input_snapshot"]),
            "corporate_action_evidence_json": "[]",
        })


def _analysis(day, base, price=100.0, has_dcf=True):
    case = SimpleNamespace(model_dump=lambda: {"target_price": base, "upside_pct": 5.0})
    dcf = SimpleNamespace(scenarios={"base": case}, wacc_pct=9.0, valuation_verdict="fair", observable_refs=[])
    return SimpleNamespace(
        market="US",
        analysis_date=day,
        quant_signals=SimpleNamespace(
            evaluated_at=f"{day}T08:00:00Z", raw_analysis_price=price, dcf_result=dcf if has_dcf else None
        ),
    )


def _service(first):
    ledger, sidecar = _Ledger(), SimpleNamespace()
    sidecar.latest = lambda ticker: sidecar.analysis
    sidecar.analysis = first
    return EquityValuationApplicationService(ledger, sidecar), ledger, sidecar


def test_newer_analysis_replaces_the_saved_targets_once():
    service, ledger, sidecar = _service(_analysis("2026-08-15", 358.12))
    assert service.get_targets("TEST")["scenarios"][0]["target_price"] == 358.12
    sidecar.analysis = _analysis("2026-12-20", 55.33, price=60.0)
    result = service.get_targets("TEST")
    assert result["scenarios"][0]["target_price"] == 55.33
    assert result["current_price_at_eval"] == 60.0
    service.get_targets("TEST")
    assert len(ledger.rows) == 2


def test_older_analysis_does_not_replace_a_newer_record():
    service, ledger, sidecar = _service(_analysis("2026-12-20", 55.33))
    service.get_targets("TEST")
    sidecar.analysis = _analysis("2026-08-15", 358.12)
    assert service.get_targets("TEST")["scenarios"][0]["target_price"] == 55.33
    assert len(ledger.rows) == 1


def test_newer_analysis_without_dcf_shows_no_old_targets():
    service, _, sidecar = _service(_analysis("2026-08-15", 358.12))
    service.get_targets("TEST")
    sidecar.analysis = _analysis("2026-12-20", None, has_dcf=False)
    result = service.get_targets("TEST")
    assert result["status"] == "unavailable" and result["scenarios"] == []


def test_case_without_a_target_price_is_not_drawn_at_zero():
    service, _, _ = _service(_analysis("2026-12-20", None))
    assert service.get_targets("TEST")["scenarios"] == []


def test_stock_found_through_its_analysis_keeps_the_company_name():
    from unittest.mock import MagicMock

    from application.portfolio.candidate_pool_service import CandidatePoolService

    equity, watchlist, portfolio = MagicMock(), MagicMock(), MagicMock()
    equity.get_all_equity_sidecars.return_value = views({
        "TEST": {"market": "US", "quant_signals": {"company_name": "Example Company", "peer_sector": "Technology"}}
    })
    portfolio.get_structured_portfolio_state.return_value = None
    pool = CandidatePoolService(portfolio, MagicMock(), equity, watchlist)
    assert [c.company_name for c in pool.discover_candidates() if c.symbol == "TEST"] == ["Example Company"]
