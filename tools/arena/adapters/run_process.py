"""Runs the work of the stock league in a process of its own.

Working out the random books keeps a processor busy, which would slow every page if it shared the web server's process.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Optional, Sequence

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
COMMAND = (sys.executable, "scripts/run_arena.py")
MOST_SECONDS = 25 * 60


class ArenaProcess:
    def __init__(self, command: Sequence[str] = COMMAND, most_seconds: float = MOST_SECONDS) -> None:
        self._command = command
        self._most_seconds = most_seconds
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._closed = False

    def run(self) -> bool:
        """Waits until the work is done. False when something has to be tried again."""
        with self._lock:
            if self._closed:
                return True
            process = self._process = subprocess.Popen(  # noqa: S603 - a fixed script of this project
                self._command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=True,  # a group that _end can stop as one; Windows has no such thing and ignores it
            )
        try:
            code = process.wait(self._most_seconds)
        except subprocess.TimeoutExpired:
            _end(process)
            log.warning("[ARENA] | stopped after %d s | going on with the next run", self._most_seconds)
            return False
        if code and not self._closed:
            log.warning("[ARENA] | exit %d | see logs/arena.jsonl", code)
        # A script can still end well when only what it had started was stopped
        return code == 0 and not self._closed

    def close(self) -> None:
        """Ends the work at once. What is saved stays, and the next run carries on from there."""
        with self._lock:
            self._closed = True
            if self._process is not None and self._process.poll() is None:
                _end(self._process)


def _end(process: subprocess.Popen[bytes]) -> None:
    """Ends it with the scripts it has started; kill() alone would leave those running."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603, S607
            ["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    elif process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # it ended by itself just now
    if process.poll() is None:
        process.kill()
    process.wait()
