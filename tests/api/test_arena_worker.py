"""The background work of the stock league: when it runs, that it never runs twice at once, and that it ends."""
import asyncio
import os
from pathlib import Path
import sys
import threading
import time

from fastapi.testclient import TestClient
import pytest

from api import main as api_main
from api.workers.arena_worker import ArenaWorker
from tools.arena.adapters.run_process import ArenaProcess


def until(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)


class Work:
    def __init__(self):
        self.runs = self.at_once = self.most_at_once = 0
        self.playing = True
        self.hold = threading.Event()
        self.hold.set()
        self.result = True

    def run(self):
        self.runs += 1
        self.at_once += 1
        self.most_at_once = max(self.most_at_once, self.at_once)
        self.hold.wait(10)
        self.at_once -= 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def make():
    made = []

    def build(work, interval=60.0, retry=60.0, first=0.0):
        worker = ArenaWorker(lambda: work.playing, work.run, work.hold.set, interval, retry, first)
        made.append(worker)
        worker.start()
        return worker
    yield build
    for worker in made:
        asyncio.run(worker.stop())


def test_it_runs_at_the_start_and_then_waits(make):
    work = Work()
    make(work)
    until(lambda: work.runs == 1)
    time.sleep(0.1)
    assert work.runs == 1


def test_it_comes_back_after_the_interval_and_sooner_after_a_problem(make):
    work = Work()
    make(work, interval=0.02)
    until(lambda: work.runs >= 3)
    for problem in (False, RuntimeError("could not start")):
        failing = Work()
        failing.result = problem
        make(failing, retry=0.02)
        until(lambda: failing.runs >= 3)
        assert failing.most_at_once == 1


def test_waking_it_during_a_run_adds_one_run_and_never_a_second_at_once(make):
    work = Work()
    work.hold.clear()
    worker = make(work)
    until(lambda: work.runs == 1)
    for _ in range(5):
        worker.wake()
    work.hold.set()
    until(lambda: work.runs == 2)
    time.sleep(0.1)
    assert (work.runs, work.most_at_once) == (2, 1)


def test_nothing_runs_without_a_season(make):
    work = Work()
    work.playing = False
    worker = make(work)
    time.sleep(0.1)
    assert work.runs == 0
    work.playing = True
    worker.wake()
    until(lambda: work.runs == 1)


def test_stopping_ends_a_run_that_is_under_way():
    work = Work()
    work.hold.clear()
    worker = ArenaWorker(lambda: True, work.run, work.hold.set, first_after_seconds=0)
    worker.start()
    until(lambda: work.runs == 1)
    asyncio.run(worker.stop())
    assert (work.runs, work.at_once) == (1, 0)


def python(code):
    return (sys.executable, "-c", code)


def test_the_process_tells_whether_all_was_done():
    assert ArenaProcess(python("")).run() is True
    assert ArenaProcess(python("raise SystemExit(1)")).run() is False


def test_a_process_that_takes_too_long_is_ended():
    began = time.monotonic()
    assert ArenaProcess(python("import time; time.sleep(60)"), most_seconds=1).run() is False
    assert time.monotonic() - began < 20


def test_closing_ends_the_process_and_what_it_started(tmp_path: Path):
    beats = tmp_path / "beats"
    child = f"import time\nwhile True:\n open({str(beats)!r}, 'a').write('x'); time.sleep(0.05)"
    process = ArenaProcess(python(f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"))
    done = []
    thread = threading.Thread(target=lambda: done.append(process.run()))
    thread.start()
    until(beats.exists)
    process.close()
    thread.join(10)
    assert done == [False]
    size = os.path.getsize(beats)
    time.sleep(0.5)
    assert os.path.getsize(beats) == size
    assert process.run() is True  # closed for good: nothing is started any more


@pytest.mark.parametrize("enabled", [True, False])
def test_the_server_starts_it_only_when_the_league_is_on(monkeypatch, tmp_path, enabled):
    for name, value in {
        "WEBUI_STATE_DB_PATH": str(tmp_path / "state.sqlite"), "ENABLE_BACKGROUND_WORKERS": "true", "ENABLE_JOB_WORKERS": "false",
        "SCHEDULER_ENABLED": "true", "ARENA_ENABLED": str(enabled).lower(),
    }.items():
        monkeypatch.setenv(name, value)
    events = []

    class Stub:
        def __init__(self, name=None, **_):
            self.name = name

        def start(self):
            events.append(f"start {self.name}") if self.name else None

        async def stop(self):
            events.append(f"stop {self.name}") if self.name else None

    for path in (
        "earnings_call_outbox_worker.EarningsCallOutboxWorker", "portfolio_snapshot_worker.PortfolioDailySnapshotWorker",
        "investor_workflow_worker.InvestorWorkflowWorker", "notification_outbox_worker.NotificationOutboxWorker",
    ):
        monkeypatch.setattr(f"api.workers.{path}", Stub)
    monkeypatch.setattr("api.workers.arena_worker.ArenaWorker", lambda **_: Stub("arena"))
    with TestClient(api_main.app):
        pass
    assert events == (["start arena", "stop arena"] if enabled else [])


def test_the_reminder_is_asked_for_without_a_season_and_its_failure_stops_nothing():
    work, asked = Work(), []
    work.playing = False

    def remind():
        asked.append(1)
        raise OSError("no screen")

    worker = ArenaWorker(lambda: work.playing, work.run, work.hold.set, 0.02, 0.02, 0.0, remind)
    worker.start()
    until(lambda: len(asked) >= 2)
    work.playing = True
    until(lambda: work.runs >= 1)
    asyncio.run(worker.stop())
    assert work.at_once == 0
