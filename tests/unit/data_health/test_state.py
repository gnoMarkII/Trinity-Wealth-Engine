from datetime import datetime, timedelta, timezone

from core.data_health.state import Outcome, Report, SourceState

T0 = datetime(2026, 12, 24, 3, 0, tzinfo=timezone.utc)
WEEK = timedelta(days=7)


def state_after(*answers):
    """answers: (hours after T0, outcome, item)"""
    state = SourceState()
    for hours, outcome, item in answers:
        state.apply(Report("x", outcome, T0 + timedelta(hours=hours), item, "Timeout"))
    return state


def at(hours):
    return T0 + timedelta(hours=hours)


def test_a_source_never_asked_is_unknown_not_fine():
    assert SourceState().status(T0, WEEK) == "unknown"
    assert not SourceState().needs_attention(T0, WEEK, owned=True)


def test_an_old_good_answer_is_not_called_fine():
    state = state_after((0, Outcome.OK, ""))
    assert state.status(at(1), WEEK) == "ok"
    assert state.status(at(24 * 8), WEEK) == "idle"


def test_half_an_answer_shows_until_a_whole_one_and_is_no_outage():
    halves = [(minute, Outcome.HALF, name) for minute, name in enumerate(("AAA", "BBB", "CCC", "DDD"))]
    state = state_after(*halves)
    assert state.status(at(10), WEEK) == "partial" and not state.needs_attention(at(10), WEEK, owned=False)
    state = state_after(*halves, *((9, Outcome.OK, name) for name in ("AAA", "BBB", "CCC", "DDD")))
    assert state.status(at(10), WEEK) == "ok"


def test_a_failure_that_recovers_does_not_warn():
    failed = state_after((0, Outcome.OK, ""), (1, Outcome.FAILED, ""))
    assert failed.status(at(1.1), WEEK) == "failed"
    assert not failed.needs_attention(at(1.1), WEEK, owned=True)
    assert failed.needs_attention(at(2.5), WEEK, owned=True)
    failed.apply(Report("x", Outcome.OK, at(3)))
    assert failed.status(at(3), WEEK) == "ok"
    assert not failed.needs_attention(at(3), WEEK, owned=True)


def test_a_repeated_failure_warns_at_once():
    assert state_after((0, Outcome.FAILED, ""), (0.1, Outcome.FAILED, "")).needs_attention(at(0.2), WEEK, owned=False)


def test_one_symbol_does_not_hide_or_clear_another():
    state = state_after((0, Outcome.FAILED, "UNH"), (0.1, Outcome.FAILED, "UNH"), (0.2, Outcome.OK, "AAPL"))
    assert state.status(at(1), WEEK) == "partial"
    assert list(state.current_problems(at(1))) == ["UNH"]
    assert state.needs_attention(at(1), WEEK, owned=True)
    assert not state.needs_attention(at(1), WEEK, owned=False)


def test_several_symbols_in_a_row_mean_the_source_is_down():
    state = state_after((0, Outcome.OK, "AAPL"), *[(1, Outcome.FAILED, s) for s in ("UNH", "PEP", "O")])
    assert state.status(at(1), WEEK) == "failed"


def test_a_mistyped_symbol_is_not_an_outage():
    state = state_after((0, Outcome.OK, "AAPL"), (48, Outcome.FAILED, "APPL"))
    assert state.status(at(48), WEEK) == "partial"


def test_nothing_but_empty_answers_means_the_source_is_down():
    state = state_after((0, Outcome.OK, "AAPL"), *[(1, Outcome.EMPTY, s) for s in "ABCD"])
    assert state.status(at(1), WEEK) == "ok"
    state.apply(Report("x", Outcome.EMPTY, at(1), "E"))
    assert state.status(at(1), WEEK) == "failed"
    assert state.needs_attention(at(1), WEEK, owned=False)


def test_a_suspect_price_stays_in_sight_after_the_next_refresh():
    state = state_after((0, Outcome.SUSPECT, "UNH"), (1, Outcome.OK, "UNH"))
    assert state.status(at(1), WEEK) == "partial"
    assert state.needs_attention(at(1), WEEK, owned=True)
    state.apply(Report("x", Outcome.OK, at(24 * 3 + 1), "UNH"))
    assert state.status(at(24 * 3 + 1), WEEK) == "ok"


def test_an_item_nobody_asks_for_again_is_forgotten():
    state = state_after((0, Outcome.OK, "AAPL"), (0, Outcome.FAILED, "SOLD"), (24 * 7, Outcome.OK, "AAPL"))
    assert state.status(at(24 * 7), WEEK) == "ok"


def test_survives_storage():
    state = state_after((0, Outcome.OK, "A"), (1, Outcome.FAILED, "B"), (2, Outcome.FAILED, "B"), (3, Outcome.EMPTY, "C"))
    assert SourceState.from_dict(state.to_dict()) == state
