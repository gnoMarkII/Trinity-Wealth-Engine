import pytest

from scripts import run_backend


class _Stop(Exception):
    pass


def _run(monkeypatch, *, port_taken: bool, rounds: int, lasted: float = 5.0) -> tuple[int, int]:
    """Run the loop for some rounds; return how often the server started and how often the user was told."""
    clock, started, told, waits = [0.0], [], [], []

    def serve():
        started.append(1)
        clock[0] += lasted
        return 1

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == rounds:
            raise _Stop

    monkeypatch.setattr(run_backend, "end_children_with_this_process", object)
    monkeypatch.setattr(run_backend, "port_is_taken", lambda: port_taken)
    monkeypatch.setattr(run_backend, "serve_once", serve)
    monkeypatch.setattr(run_backend, "show_desktop_notice", lambda *args: told.append(args))
    monkeypatch.setattr(run_backend.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(run_backend.time, "sleep", sleep)
    with pytest.raises(_Stop):
        run_backend.main()
    return len(started), len(told)


def test_a_server_that_keeps_failing_is_restarted_but_reported_once(monkeypatch):
    assert _run(monkeypatch, port_taken=False, rounds=3) == (3, 1)


def test_each_crash_of_a_server_that_had_been_running_is_reported(monkeypatch):
    assert _run(monkeypatch, port_taken=False, rounds=3, lasted=3600) == (3, 3)


def test_no_second_server_starts_while_the_port_is_in_use(monkeypatch):
    assert _run(monkeypatch, port_taken=True, rounds=3) == (0, 0)
