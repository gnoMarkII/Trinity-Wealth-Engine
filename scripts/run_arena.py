"""Do whatever is due in the simulated stock league: book finished sessions, open the month's round.

The web server runs this every 30 minutes (api/workers/arena_worker.py). The Windows task of register_arena_task.ps1
can do so too, for days on which the server is off; extra runs change nothing.
Exit code: 0 done or nothing to do, 1 something has to be tried again.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

# The Windows task runs this with pythonw, which has no console to write to.
for _name in ("stdout", "stderr"):
    if getattr(sys, _name) is None:
        setattr(sys, _name, open(os.devnull, "w", encoding="utf-8"))

from dotenv import load_dotenv  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _append_run_log(record: dict[str, object]) -> None:
    log_path = PROJECT_ROOT / "logs" / "arena.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _has_crashed_today() -> bool:
    """Whether the last line of the log tells of a crash of today, which has been told already."""
    try:
        last = json.loads((PROJECT_ROOT / "logs" / "arena.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        return last["status"] == "crashed" and datetime.fromisoformat(last["started_at"]).astimezone().date() == datetime.now().date()
    except (OSError, ValueError, IndexError, KeyError):
        return False


def _tell_of_crash(name: str) -> None:
    from tools.desktop_notice import show_desktop_notice

    show_desktop_notice("สนามแข่งพอร์ต: งานเบื้องหลังหยุดกลางคัน", f"{name} | จะลองใหม่เอง ถ้ายังไม่หายให้ดู logs/arena.jsonl")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(PROJECT_ROOT)  # the path of the database is relative
    load_dotenv(PROJECT_ROOT / ".env")

    from core.logger import setup_logging

    setup_logging()
    from api.config import arena_enabled

    if not arena_enabled():
        print("[ARENA] | switched off by ARENA_ENABLED in .env")
        return 0

    from api.data_health import recording_data_health
    from api.dependencies import get_arena_service
    from tools.market.company_data.bootstrap import get_company_data

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    get_company_data().accept_only_from_now_on()  # what is decided now rests on what the sources say now
    with recording_data_health():
        result = get_arena_service().run()
    if result["status"] == "problem" or result.get("booked") or result.get("opened_round"):
        _append_run_log({"started_at": started_at, **result})
    print(f"[ARENA] | {result['status']} | {json.dumps(result, ensure_ascii=False)}")
    return 1 if result["status"] == "problem" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        is_new = not _has_crashed_today()
        # Without a console this line is the only trace of a run that could not even start.
        _append_run_log({
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "crashed", "error": type(exc).__name__,
        })
        if is_new:
            _tell_of_crash(type(exc).__name__)
        raise
