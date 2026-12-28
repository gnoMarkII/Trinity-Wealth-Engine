import pytest

from tests.application.arena.league import START, League


@pytest.fixture
def league(tmp_path):
    return League(str(tmp_path / "arena.sqlite"))


@pytest.fixture
def running(league):
    league.service.start_season(practice=False)
    assert league.at(START)["opened_round"] == 1
    return league
