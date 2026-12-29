"""A crash of the background job is told once a day."""
from datetime import datetime, timedelta, timezone
import json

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
