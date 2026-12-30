"""A crash of the background job is told once a day."""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

from scripts import run_arena


def test_a_crash_of_today_is_known(tmp_path, monkeypatch):
    monkeypatch.setattr(run_arena, "PROJECT_ROOT", tmp_path)
    assert not run_arena._has_crashed_today()
    log = tmp_path / "logs" / "arena.jsonl"
    log.parent.mkdir()
    now = datetime.now(timezone.utc)
    for status, at, known in (("crashed", now, True), ("ok", now, False), ("crashed", now - timedelta(days=2), False)):
        log.write_text(json.dumps({"status": status, "started_at": at.isoformat()}) + "\n", encoding="utf-8")
        assert run_arena._has_crashed_today() is known


def test_the_league_uses_only_company_data_fetched_in_its_own_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_arena, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("core.logger.setup_logging", lambda: None)
    monkeypatch.setattr("api.config.arena_enabled", lambda: True)
    monkeypatch.setattr("api.data_health.recording_data_health", nullcontext)
    done = []
    monkeypatch.setattr(
        "tools.market.company_data.bootstrap.get_company_data",
        lambda: SimpleNamespace(accept_only_from_now_on=lambda: done.append("fresh")),
    )
    monkeypatch.setattr(
        "api.dependencies.get_arena_service", lambda: SimpleNamespace(run=lambda: done.append("run") or {"status": "idle"}),
    )
    assert (run_arena.main(), done) == (0, ["fresh", "run"])
