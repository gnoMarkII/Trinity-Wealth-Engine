"""The made-up portfolios are told the same as before, to the last figure and word."""
import json

import pytest

from tests.unit.portfolio.advice_cases import CASES, KEPT, advice

BEFORE = json.loads(KEPT.read_text(encoding="utf-8"))


def test_every_portfolio_has_a_kept_answer():
    assert list(BEFORE) == list(CASES)


@pytest.mark.parametrize("name", CASES)
def test_the_advice_is_the_same_as_before(name):
    assert advice(name) == BEFORE[name]


def test_the_portfolios_reach_every_kind_of_advice():
    told = {item["action_code"] for report in BEFORE.values() for item in report.get("holdings_advisory", [])}
    assert told == {
        "URGENT_REDUCE", "TRIM_OVERWEIGHT", "LET_WINNER_RUN", "ACCUMULATE_NOW", "BREAKOUT_BUY", "ACCUMULATE_ON_DIP",
        "HOLD_WITHIN_BAND", "HOLD_LOCKED_VEHICLE", "QUARANTINED_DATA_ANOMALY", "WAIT_PRICE_REFRESH",
    }
