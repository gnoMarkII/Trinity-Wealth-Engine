from datetime import date

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from api import config
from api.auth import require_session
from api.dependencies import get_arena_service
from api.routers.arena_router import router
from tests.application.arena.test_service import START, League


@pytest.fixture
def league(tmp_path):
    return League(str(tmp_path / "arena.sqlite"))


@pytest.fixture
def web(league):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_session] = lambda: None
    app.dependency_overrides[get_arena_service] = lambda: league.service
    return TestClient(app)


def test_the_routes_need_a_login(league):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_arena_service] = lambda: league.service
    assert TestClient(app).get("/api/arena").status_code == 401


def test_a_season_from_start_to_stop(web, league):
    empty = web.get("/api/arena").json()
    assert (empty["enabled"], empty["season"], empty["next_start"]["season"]) == (True, None, "2027-01-04")
    started = web.post("/api/arena/season", json={"practice": False})
    assert (started.status_code, started.json()["first_month"]) == (202, "2027-01")
    assert web.post("/api/arena/season", json={}).status_code == 409

    league.at(START)
    league.at(date(2027, 1, 5), 8)
    shown = web.get("/api/arena").json()
    assert shown["season"]["booked_to"] == "2027-01-04" and shown["season"]["too_early"]
    assert {r["id"] for r in shown["standings"]} == set(shown["chart"]["lines"])
    monkey = web.get("/api/arena/contestants/monkey").json()
    assert len(monkey["holdings"]) == 12 and isinstance(monkey["value"], float)

    assert web.post("/api/arena/season/stop").status_code == 204
    assert web.post("/api/arena/season/stop").status_code == 409
    assert web.get("/api/arena").json()["season"]["status"] == "stopped"


def test_unknown_contestant_and_bad_settlements(web, league):
    assert web.get("/api/arena/contestants/monkey").status_code == 404
    good = {"symbol": "T01", "price": "12.50", "source": "made-up notice"}
    assert web.post("/api/arena/settlements", json=good).status_code == 409
    for change in ({"price": "-1"}, {"source": ""}, {"symbol": "../x"}, {"price": "NaN"}):
        assert web.post("/api/arena/settlements", json={**good, **change}).status_code == 422


def test_starting_is_refused_while_switched_off(web, league):
    league.service = league.make(enabled=False)
    refused = web.post("/api/arena/season", json={"practice": True})
    assert refused.status_code == 409 and "ARENA_ENABLED" in refused.json()["detail"]


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("false", False), ("true", True), ("1", True)])
def test_the_league_is_off_unless_asked_for(monkeypatch, value, on):
    monkeypatch.delenv("ARENA_ENABLED", raising=False)
    if value is not None:
        monkeypatch.setenv("ARENA_ENABLED", value)
    assert config.arena_enabled() is on
