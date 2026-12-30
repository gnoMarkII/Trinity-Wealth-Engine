"""Unit tests for PortfolioDailySnapshotWorker and batch snapshot endpoint."""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from api.auth import require_session
from api.dependencies import get_portfolio_service
from api.main import app
from api.workers.portfolio_snapshot_worker import PortfolioDailySnapshotWorker
from core.market_calendar import BANGKOK_TZ
from tools.portfolio.domain.models import PortfolioMeta, _now_iso
from tools.portfolio.service import PortfolioService


MORNING = datetime(2026, 12, 24, 9, 0, tzinfo=BANGKOK_TZ)
PRICES_OK = {"MSFT": "458.91 USD", "USDTHB": "34.0000 (live)", "PVD_X": "Statement NAV unavailable"}


def _worker_for(refresh_info, history=(), portfolio_ids=("default",), at=MORNING):
    """Worker over a fake service; ``refresh_info`` maps portfolio id to its price statuses or an exception."""
    service = MagicMock(spec=PortfolioService)
    service.list_portfolios.return_value = [
        PortfolioMeta(id=pid, name=pid, is_default=pid == "default", created_at=_now_iso()) for pid in portfolio_ids
    ]
    service.get_structured_performance_history.return_value = list(history)
    service.record_performance_snapshot.return_value = "recorded"

    def refresh(refresh_prices, fetch_fundamentals, portfolio_id):
        info = refresh_info[portfolio_id]
        if isinstance(info, Exception):
            raise info
        return SimpleNamespace(price_refresh_info=info)

    service.get_structured_portfolio_state.side_effect = refresh
    clock = SimpleNamespace(now=at)
    return PortfolioDailySnapshotWorker(service=service, clock=lambda: clock.now), service, clock


@pytest.fixture(autouse=True)
def bypass_auth():
    """Bypass auth session dependency in router tests."""
    app.dependency_overrides[require_session] = lambda: None
    yield
    app.dependency_overrides.pop(require_session, None)


def test_snapshot_all_skips_already_snapshotted_today():
    """Test that snapshot_all_portfolios skips portfolios with a snapshot recorded today."""
    today_str = MORNING.date().isoformat()
    mock_service = MagicMock(spec=PortfolioService)
    mock_service.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="Default Portfolio", is_default=True, created_at=_now_iso()),
        PortfolioMeta(id="retirement", name="Retirement", is_default=False, created_at=_now_iso()),
    ]

    # 'default' has snapshot today, 'retirement' only has yesterday
    def mock_get_history(days: int = 2, portfolio_id: str = "default"):
        if portfolio_id == "default":
            return [{"Date": today_str, "NAV": 100000.0}]
        return [{"Date": "2026-01-01", "NAV": 50000.0}]

    mock_service.get_structured_performance_history.side_effect = mock_get_history
    mock_service.record_performance_snapshot.return_value = "Snapshot recorded successfully"

    worker = PortfolioDailySnapshotWorker(service=mock_service, clock=lambda: MORNING)
    results = worker.snapshot_all_portfolios(refresh_prices=False, force=False)

    assert "default" in results
    assert "Already snapshotted" in results["default"]
    assert "retirement" in results
    assert results["retirement"] == "Snapshot recorded successfully"

    # Verify record_performance_snapshot was called only for 'retirement'
    mock_service.record_performance_snapshot.assert_called_once_with(
        refresh_prices=False,
        portfolio_id="retirement",
    )


def test_snapshot_all_force_records_even_if_already_snapshotted():
    """Test that force=True bypasses the daily check."""
    mock_service = MagicMock(spec=PortfolioService)
    mock_service.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="Default Portfolio", is_default=True, created_at=_now_iso())
    ]
    mock_service.get_structured_portfolio_state.return_value = SimpleNamespace(price_refresh_info=PRICES_OK)
    mock_service.record_performance_snapshot.return_value = "Forced snapshot recorded"

    worker = PortfolioDailySnapshotWorker(service=mock_service)
    results = worker.snapshot_all_portfolios(refresh_prices=True, force=True)

    assert results["default"] == "Forced snapshot recorded"
    # Prices are fetched before the snapshot, not while it holds the portfolio lock.
    mock_service.get_structured_portfolio_state.assert_called_once_with(
        refresh_prices=True, fetch_fundamentals=True, portfolio_id="default"
    )
    mock_service.record_performance_snapshot.assert_called_once_with(
        refresh_prices=False,
        portfolio_id="default",
    )


def test_nothing_is_recorded_before_the_us_closing_prices_are_out():
    worker, service, clock = _worker_for({"default": PRICES_OK}, at=MORNING.replace(hour=5, minute=59))
    assert worker.snapshot_all_portfolios(refresh_prices=True) == {}
    service.get_structured_portfolio_state.assert_not_called()

    clock.now = MORNING.replace(hour=6, minute=0)
    assert worker.snapshot_all_portfolios(refresh_prices=True) == {"default": "recorded"}


@pytest.mark.parametrize(
    ("cutoff", "records"),
    [("2026-12-23T18:00:00Z", True), ("2026-12-23T23:00:00Z", False)],  # 01:00 and 06:00 in Bangkok
)
def test_a_night_snapshot_does_not_stand_in_for_the_morning_one(cutoff, records):
    worker, service, _ = _worker_for({"default": PRICES_OK}, history=[{"Date": "2026-12-24", "Cutoff_UTC": cutoff}])
    worker.snapshot_all_portfolios(refresh_prices=True)
    assert service.record_performance_snapshot.called is records


@pytest.mark.parametrize(
    "problem",
    [
        {**PRICES_OK, "MSFT": "fetch failed (kept previous)"},
        {**PRICES_OK, "MSFT": "timeout (kept previous)"},
        {**PRICES_OK, "USDTHB": "34.0000 (fetch failed \u2014 kept previous)"},
        TimeoutError(),
    ],
)
def test_missing_prices_are_retried_then_recorded_with_previous_ones(problem, caplog):
    worker, service, clock = _worker_for({"default": problem})
    for _ in range(2):
        assert worker.snapshot_all_portfolios(refresh_prices=True) == {"default": "Waiting for prices"}
        clock.now += timedelta(minutes=30)
    service.record_performance_snapshot.assert_not_called()

    assert worker.snapshot_all_portfolios(refresh_prices=True) == {"default": "recorded"}
    assert "recording with previous prices" in caplog.text

    clock.now += timedelta(days=1)
    assert worker.snapshot_all_portfolios(refresh_prices=True) == {"default": "Waiting for prices"}


def test_one_portfolio_without_prices_does_not_hold_back_another():
    worker, service, _ = _worker_for(
        {"default": RuntimeError("lock"), "other": PRICES_OK, "cash_only": {}},
        portfolio_ids=("default", "other", "cash_only"),
    )
    assert worker.snapshot_all_portfolios(refresh_prices=True) == {
        "default": "Waiting for prices", "other": "recorded", "cash_only": "recorded",
    }


def test_a_snapshot_that_could_not_be_saved_is_reported(caplog):
    worker, service, _ = _worker_for({"default": PRICES_OK})
    service.record_performance_snapshot.return_value = "Error: disk full"
    assert worker.snapshot_all_portfolios(refresh_prices=True) == {"default": "Error: disk full"}
    assert "not recorded for default" in caplog.text


@pytest.mark.asyncio
async def test_the_running_worker_fetches_prices_then_rebuilds_the_yearly_reports():
    calls = []
    worker = PortfolioDailySnapshotWorker(
        service=MagicMock(spec=PortfolioService), rebuild_yearly_reports=lambda: calls.append("yearly"),
        compare_second_source=lambda: calls.append("second source"),
    )

    def record(refresh_prices, force):
        calls.append((refresh_prices, force))
        worker._running = False

    worker.snapshot_all_portfolios = record
    worker.sync_dividends_once_a_day = lambda: calls.append("dividends")
    worker._interval = 0
    worker._running = True
    with patch("api.workers.portfolio_snapshot_worker.asyncio.sleep", new=AsyncMock()):
        await worker._loop()
    assert calls == [(True, False), "dividends", "yearly", "second source"]


def test_saved_history_gets_one_row_a_day_under_the_bangkok_date(isolated_portfolio, tmp_vault, monkeypatch):
    """At 01:00 in Bangkok it is still yesterday in UTC, which used to add a row at every check."""
    from tools.portfolio.adapters.markdown.performance_adapter import MarkdownPerformanceAdapter
    from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
    from tools.portfolio.services import performance_service as perf_mod
    from tools.portfolio.services.portfolio_state_service import PortfolioStateService

    clock = SimpleNamespace(now=datetime(2025, 12, 24, 1, 0, tzinfo=BANGKOK_TZ))

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now.astimezone(tz)

    monkeypatch.setattr(perf_mod, "datetime", FrozenDatetime)
    repo = MarkdownVaultRepositoryAdapter()
    performance = perf_mod.PortfolioPerformanceService(
        repo=repo, price_provider=None, perf_repo=MarkdownPerformanceAdapter()
    )
    states = PortfolioStateService(repo=repo)
    service = SimpleNamespace(
        list_portfolios=lambda: [SimpleNamespace(id="default")],
        get_structured_performance_history=lambda days, portfolio_id: performance.get_structured_performance_history(
            portfolio_id=portfolio_id
        ),
        get_structured_portfolio_state=states.get_structured_portfolio_state,
        record_performance_snapshot=performance.record_performance_snapshot,
    )
    worker = PortfolioDailySnapshotWorker(service=service, clock=lambda: clock.now)

    assert "2025-12-24" in performance.record_performance_snapshot(refresh_prices=False)  # the button, at night
    for hour in (2, 5, 6, 7, 12, 23):
        clock.now = clock.now.replace(hour=hour)
        worker.snapshot_all_portfolios(refresh_prices=True)

    rows = performance.get_structured_performance_history()
    assert [(r["Date"], r["Cutoff_UTC"][:13]) for r in rows] == [
        ("2025-12-24", "2025-12-23T18"), ("2025-12-24", "2025-12-23T23"),
    ]


@pytest.mark.asyncio
async def test_worker_lifecycle():
    """Test starting and stopping worker lifecycle cleanly."""
    mock_service = MagicMock(spec=PortfolioService)
    mock_service.list_portfolios.return_value = []

    worker = PortfolioDailySnapshotWorker(service=mock_service, check_interval_seconds=0.1)
    assert not worker._running

    worker.start()
    assert worker._running
    assert worker._task is not None

    await worker.stop()
    assert not worker._running


def test_router_performance_snapshot_all_endpoint():
    """Test POST /api/portfolio/actual/performance/snapshot-all endpoint."""
    mock_service = MagicMock(spec=PortfolioService)
    mock_service.list_portfolios.return_value = [
        PortfolioMeta(id="default", name="Default Portfolio", is_default=True, created_at=_now_iso())
    ]
    mock_service.get_structured_performance_history.return_value = []
    mock_service.record_performance_snapshot.return_value = "Recorded snapshot"

    app.dependency_overrides[get_portfolio_service] = lambda: mock_service
    client = TestClient(app)

    try:
        response = client.post("/api/portfolio/actual/performance/snapshot-all?refresh_prices=false&force=true")
        assert response.status_code == 200
        data = response.json()
        assert "default" in data
        assert data["default"] == "Recorded snapshot"
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_statements_are_refreshed_once_a_day():
    now = [MORNING]
    refresh = MagicMock()
    worker = PortfolioDailySnapshotWorker(MagicMock(), clock=lambda: now[0], refresh_statements=refresh)
    worker.refresh_statements_once_a_day()
    worker.refresh_statements_once_a_day()
    assert refresh.call_count == 1
    now[0] = MORNING + timedelta(days=1)
    worker.refresh_statements_once_a_day()
    assert refresh.call_count == 2


def test_dividends_are_synced_once_a_morning_even_when_the_day_already_has_a_snapshot():
    worker, service, clock = _worker_for(
        {"default": PRICES_OK}, history=[{"Date": "2026-12-24", "NAV": 1.0}], at=MORNING.replace(hour=5, minute=59)
    )
    service.sync_dividends_from_history.return_value = {"fetch_failed": []}
    worker.sync_dividends_once_a_day()
    service.sync_dividends_from_history.assert_not_called()

    clock.now = MORNING
    worker.sync_dividends_once_a_day()
    worker.sync_dividends_once_a_day()
    service.sync_dividends_from_history.assert_called_once_with(portfolio_id="default")
    clock.now += timedelta(days=1)
    worker.sync_dividends_once_a_day()
    assert service.sync_dividends_from_history.call_count == 2


@pytest.mark.parametrize("problem", [{"fetch_failed": ["AAPL"]}, TimeoutError()])
def test_a_failed_dividend_sync_is_retried_without_holding_back_other_portfolios(problem, caplog):
    worker, service, _ = _worker_for({}, portfolio_ids=("default", "other"))

    def sync(portfolio_id):
        if portfolio_id == "other":
            return {"fetch_failed": []}
        if isinstance(problem, Exception):
            raise problem
        return problem

    service.sync_dividends_from_history.side_effect = sync
    for _ in range(5):
        worker.sync_dividends_once_a_day()
    asked = [c.kwargs["portfolio_id"] for c in service.sync_dividends_from_history.call_args_list]
    assert (asked.count("default"), asked.count("other")) == (3, 1)
    assert "attempt 3/3" in caplog.text


def test_a_gold_price_that_cannot_be_read_does_not_stop_the_worker(caplog):
    asked = []

    def down():
        asked.append(1)
        raise RuntimeError("down")

    PortfolioDailySnapshotWorker(service=MagicMock(), record_gold_price=down).record_gold_price()
    PortfolioDailySnapshotWorker(service=MagicMock()).record_gold_price()
    assert asked == [1]
    assert "will retry at the next check" in caplog.text
