"""The AI costs routes. All notes are made up."""
from datetime import datetime, timezone
from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

from api.db.adapters import SqliteAiBudgetAdapter
from api.dependencies import get_ai_cost_service
from api.main import app
from application.resilience.ai_cost_service import AiCostService, budget_use
from tools.telemetry.ai_costs import AiCostLog

URL = "/api/health/ai-costs"


def note(at, tokens_out, kind="real", model="gemini-3.5-flash-lite"):
    return json.dumps({
        "at": at, "kind": kind, "task": "arena", "model": model, "tokens_in": 0, "tokens_out": tokens_out, "cached": 0, "audio_in": 0,
    })


def no_rate():
    raise OSError("no portfolio")


@pytest.fixture
def serve(tmp_path, authed_client, monkeypatch):
    monkeypatch.setenv("AI_USAGE_DIR", str(tmp_path))
    (tmp_path / "2026-12.jsonl").write_text(
        note("2026-12-29T05:00:00+00:00", 1_000_000) + "\n" + note("2026-12-30T05:00:00+00:00", 2_000_000, "trial") + "\nbroken\n", "utf-8",
    )
    (tmp_path / "2027-01.jsonl").write_text(note("2027-01-02T05:00:00+00:00", 400_000) + "\n", "utf-8")

    def make(now="2026-12-30T17:30:00+00:00", rate=lambda: Decimal("32")):
        service = AiCostService(
            AiCostLog(), SqliteAiBudgetAdapter(db_path=str(tmp_path / "budget.sqlite")), rate,
            lambda: datetime.fromisoformat(now).astimezone(timezone.utc),
        )
        app.dependency_overrides[get_ai_cost_service] = lambda: service
        return authed_client

    yield make
    app.dependency_overrides.pop(get_ai_cost_service, None)


def test_they_need_a_session(client):
    assert client.get(URL).status_code == 401
    assert client.get(f"{URL}/budget").status_code == 401
    assert client.put(f"{URL}/budget", json={"usd": 1}).status_code == 401


def test_a_month_shows_costs_and_the_budget_that_is_left(serve):
    served = serve()
    body = served.get(URL).json()
    assert (body["month"], body["months"], body["counted_since"]) == ("2026-12", ["2027-01", "2026-12"], "2026-12-29")
    assert (body["total"]["cost"], body["total"]["real"], body["total"]["trial"]) == (7.5, 2.5, 5.0)
    assert (body["unreadable_lines"], body["thb_per_usd"], body["prices_are_old"]) == (1, 32.0, False)
    assert body["budget"] == {"usd": None, "spent_usd": 7.5, "used_pct": None, "level": "none"}
    assert served.put(f"{URL}/budget", json={"usd": 9.37}).json() == {"usd": 9.37, "spent_usd": 7.5, "used_pct": 80, "level": "near"}
    assert served.get(f"{URL}/budget").json()["level"] == "near"
    assert served.get(URL).json()["budget"]["usd"] == 9.37
    assert served.put(f"{URL}/budget", json={"usd": None}).json()["level"] == "none"


def test_it_works_as_the_app_puts_it_together(authed_client, tmp_path, monkeypatch):
    monkeypatch.setenv("AI_USAGE_DIR", str(tmp_path))
    monkeypatch.setattr("api.dependencies.PortfolioService.get_structured_portfolio_state", lambda *a, **k: SimpleNamespace(fx_rates={"USDTHB": 31.5}))
    try:
        assert authed_client.put(f"{URL}/budget", json={"usd": 12.5}).json()["usd"] == 12.5
        body = authed_client.get(URL).json()
        assert (body["total"]["calls"], body["budget"]["usd"], body["thb_per_usd"]) == (0, 12.5, 31.5)
    finally:
        authed_client.put(f"{URL}/budget", json={"usd": None})


def test_an_older_month_has_no_budget_and_a_new_one_starts_at_zero(serve):
    served = serve("2027-01-31T17:00:00+00:00", no_rate)  # already February in Thailand
    served.put(f"{URL}/budget", json={"usd": 5})
    now = served.get(URL).json()
    assert (now["month"], now["total"]["calls"], now["budget"]["used_pct"], now["thb_per_usd"]) == ("2027-02", 0, 0, None)
    old = served.get(URL, params={"month": "2027-01"}).json()
    assert (old["total"]["cost"], old["budget"], old["counted_since"]) == (1.0, None, None)


def test_prices_not_checked_for_long_are_said_to_be_old(serve):
    assert serve("2027-03-29T05:00:00+00:00").get(URL).json()["prices_are_old"] is False
    assert serve("2027-03-30T05:00:00+00:00").get(URL).json()["prices_are_old"] is True


@pytest.mark.parametrize("usd", [0, -1, 10_001, 1.234, "x"])
def test_a_budget_that_makes_no_sense_is_refused(serve, usd):
    assert serve().put(f"{URL}/budget", json={"usd": usd}).status_code == 422


def test_a_wrong_month_is_refused(serve):
    for month in ("2026-13", "../x", "2026-1"):
        assert serve().get(URL, params={"month": month}).status_code == 422


@pytest.mark.parametrize("spent, pct, level", [("7.99", 79, "ok"), ("8", 80, "near"), ("9.99", 99, "near"), ("10", 100, "over"), ("25", 250, "over")])
def test_the_warning_starts_at_80_and_100_percent(spent, pct, level):
    use = budget_use(Decimal(10), Decimal(spent))
    assert (use.used_pct, use.level) == (pct, level)
