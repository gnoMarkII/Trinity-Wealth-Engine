"""Updates everything the AI contestants read about the economy, with the scripts the app already has."""
from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
import time
from typing import Callable, Sequence

from application.arena.ports import ResearchUnavailableError

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
SECTORS = ("scripts/refresh_sector_rotation.py",)
REPORT = ("scripts/run_daily_macro_strategy.py",)
MOST_SECONDS = 18 * 60  # the Windows task ends a run after 25 minutes
LOOK_EVERY = 5.0
SAY_SO_EVERY = 60.0
LAST_WORDS = 2000  # bytes of what a failed script printed


def _run(command: Sequence[str], until: float, still_here: Callable[[], None]) -> int:
    with TemporaryFile() as stream:
        process = subprocess.Popen(  # noqa: S603 - fixed scripts of this project
            [sys.executable, *command], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        said = time.monotonic()
        try:
            while True:
                try:
                    code = process.wait(LOOK_EVERY)
                    if code:
                        stream.seek(max(0, stream.tell() - LAST_WORDS))
                        log.warning("[ARENA ECONOMY] | %s | exit %d | %s", command[0], code, stream.read().decode("utf-8", "replace"))
                    return code
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    if now > until:
                        raise ResearchUnavailableError("อัปเดตรายงานเศรษฐกิจนานเกินไป") from None
                    if now - said > SAY_SO_EVERY:
                        still_here()
                        said = now
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def refresh_economy(still_here: Callable[[], None]) -> None:
    """The sectors first, because the report reads them. Without new sectors the last ones are used."""
    until = time.monotonic() + MOST_SECONDS
    _run(SECTORS, until, still_here)
    if code := _run(REPORT, until, still_here):
        raise ResearchUnavailableError(f"สร้างรายงานเศรษฐกิจไม่สำเร็จ (exit {code})")
    log.info("[ARENA ECONOMY] | new report written")
