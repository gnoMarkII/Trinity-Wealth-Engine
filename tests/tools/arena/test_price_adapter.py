from datetime import date
from decimal import Decimal as D

import pandas as pd
import pytest

from application.arena.ports import PricesUnavailableError
from core.arena.models import Bar
from core.data_health import recorder
from core.data_health.state import Outcome
from tools.arena.adapters import price_adapter
from tools.arena.adapters.price_adapter import YahooArenaPrices, as_traded

DAYS = pd.to_datetime(["2027-03-01", "2027-03-02", "2027-03-03"])
FIELDS = ["Open", "Close", "Dividends", "Stock Splits"]
NAN = float("nan")


def table(*rows):
    return pd.DataFrame(rows, index=DAYS[: len(rows)], columns=FIELDS)


def test_prices_before_a_split_are_turned_back_into_what_was_traded():
    # A 10-for-1 split on 2 March: Yahoo already shows the day before at a tenth
    bars = as_traded(table([10, 11, 0.02, 0], [12, 12.5, 0.01, 10], [13, 13, 0, 0]))
    assert bars[date(2027, 3, 1)] == Bar(D(100), D(110), D("0.2"), D(1))
    assert bars[date(2027, 3, 2)] == Bar(D(12), D("12.5"), D("0.01"), D(10))


def test_two_splits_both_count():
    bars = as_traded(table([1, 1, 0, 0], [1, 1, 0, 2], [1, 1, 0, 3]))
    assert [bars[d.date()].close for d in DAYS] == [6, 3, 1]


def test_days_without_a_close_are_left_out_and_a_missing_open_is_said():
    bars = as_traded(table([5, NAN, 0, 0], [NAN, 6, 0, 0]))
    assert bars == {date(2027, 3, 2): Bar(None, D(6))}


def test_missing_symbols_are_asked_for_again(monkeypatch):
    asked = []

    def download(names, **settings):
        asked.append(names)
        assert settings["auto_adjust"] is False and "end" not in settings
        good = names if len(asked) > 1 else names[:1]
        return pd.concat({n: table([5, 5, 0, 0] if n in good else [NAN] * 4) for n in names}, axis=1)

    monkeypatch.setattr(price_adapter.yf, "download", download)
    found = YahooArenaPrices().fetch(["AA", "TT.B"], date(2027, 3, 1))
    assert asked == [["AA", "TT-B"], ["TT-B"]] and set(found) == {"AA", "TT.B"}


@pytest.fixture
def reported():
    notes = []
    recorder.set_sink(notes.append)
    yield notes
    recorder.set_sink(None)


@pytest.mark.parametrize("answer", ["error", "empty", "no prices"])
def test_a_failing_source_is_said(monkeypatch, reported, answer):
    def download(*_, **__):
        if answer == "error":
            raise OSError("no network")
        return pd.DataFrame() if answer == "empty" else pd.concat({"AA": table([NAN] * 4)}, axis=1)

    monkeypatch.setattr(price_adapter.yf, "download", download)
    with pytest.raises(PricesUnavailableError):
        YahooArenaPrices().fetch(["AA"], date(2027, 3, 1))
    assert [(r.dataset, r.outcome) for r in reported] == [("arena.prices", Outcome.FAILED if answer == "error" else Outcome.EMPTY)]
