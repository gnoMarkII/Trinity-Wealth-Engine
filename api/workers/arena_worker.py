"""Lets the simulated stock league do what is due for as long as the server runs."""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Callable, Optional

log = logging.getLogger(__name__)


class ArenaWorker:
    """Runs the league's work every half hour, and at once when it is woken. Never two runs at a time."""

    def __init__(
        self,
        is_playing: Callable[[], bool],
        run: Callable[[], bool],
        cancel: Callable[[], None],
        check_interval_seconds: float = 1800.0,
        retry_seconds: float = 600.0,
        first_after_seconds: float = 10.0,
        remind: Callable[[], None] = lambda: None,
    ) -> None:
        self._is_playing = is_playing
        self._run = run
        self._cancel = cancel
        self._interval = check_interval_seconds
        self._retry = retry_seconds
        self._first_after = first_after_seconds
        self._remind = remind
        self._woken = threading.Event()
        self._stopping = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="arena_worker", daemon=True)
        self._thread.start()
        log.info("ArenaWorker started (check_interval=%.0fs)", self._interval)

    def wake(self) -> None:
        """Something new is waiting. During a run it is remembered, and the next run follows at once."""
        self._woken.set()

    async def stop(self) -> None:
        if self._thread is None:
            return
        self._stopping = True
        self._woken.set()
        await asyncio.to_thread(self._cancel)
        await asyncio.to_thread(self._thread.join, 10.0)
        self._thread = None
        log.info("ArenaWorker stopped")

    def _loop(self) -> None:
        wait = self._first_after
        while True:
            self._woken.wait(wait)
            self._woken.clear()
            if self._stopping:
                return
            try:
                self._remind()
            except Exception:
                log.exception("[ARENA] | the reminder was not sent")
            try:
                done = self._run() if self._is_playing() else True
            except Exception:
                log.exception("[ARENA] | the run could not be started")
                done = False
            wait = self._interval if done else self._retry
