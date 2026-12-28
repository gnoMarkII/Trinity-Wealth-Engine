"""Running the scripts that update the economy, with harmless ones in their place."""
import pytest

from application.arena.ports import ResearchUnavailableError
from tools.arena.adapters import economy_refresh


@pytest.fixture
def scripts(monkeypatch, tmp_path):
    monkeypatch.setattr(economy_refresh, "ROOT", tmp_path)
    monkeypatch.setattr(economy_refresh, "LOOK_EVERY", 0.05)
    monkeypatch.setattr(economy_refresh, "SAY_SO_EVERY", 0.0)
    def put(sectors, report):
        monkeypatch.setattr(economy_refresh, "SECTORS", ("-c", sectors))
        monkeypatch.setattr(economy_refresh, "REPORT", ("-c", report))
    return put


def test_report_is_written_even_without_new_sectors(scripts, tmp_path, caplog):
    scripts("print('no prices'); raise SystemExit(1)", "import time; time.sleep(0.5); open('done', 'w').close()")
    said = []
    economy_refresh.refresh_economy(lambda: said.append(1))
    assert (tmp_path / "done").exists() and said
    assert "no prices" in caplog.text


def test_a_report_that_fails_or_hangs_is_reported(scripts, monkeypatch):
    scripts("pass", "raise SystemExit(1)")
    with pytest.raises(ResearchUnavailableError, match="exit 1"):
        economy_refresh.refresh_economy(lambda: None)
    scripts("pass", "import time; time.sleep(30)")
    monkeypatch.setattr(economy_refresh, "MOST_SECONDS", 0.6)
    with pytest.raises(ResearchUnavailableError, match="นานเกินไป"):
        economy_refresh.refresh_economy(lambda: None)
