"""Everything that keeps state opens the same database file."""
from api.config import get_state_db_path
from tools._sqlite import state_db_path
from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter
from tools.portfolio.adapters.sqlite_mirror_decorator import SqliteMirroredPortfolioRepository


def test_one_default_for_all(monkeypatch, tmp_path):
    monkeypatch.delenv("WEBUI_STATE_DB_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    assert get_state_db_path() == state_db_path() == SqliteMirroredPortfolioRepository(None).db_path == "data/webui_state.sqlite"
    SQLiteCacheAdapter().get("US", "DEMO")
    assert [f.name for f in (tmp_path / "data").iterdir()] == ["webui_state.sqlite"]


def test_the_environment_names_another_file(monkeypatch, tmp_path):
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", str(tmp_path / "other.sqlite"))
    assert get_state_db_path() == SqliteMirroredPortfolioRepository(None).db_path == str(tmp_path / "other.sqlite")
