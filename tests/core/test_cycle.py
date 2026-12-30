"""Margins of made-up companies, oldest year first."""
from decimal import Decimal

import pytest

from core.equity_analytics.cycle import margin_after_the_peak


def _of(*margins):
    return [Decimal(m) for m in margins]


def test_a_peak_after_a_fall_into_a_loss_goes_back_to_the_middle():
    assert margin_after_the_peak(_of(20, 45, 30, 25, 30, -40, 5, 28), Decimal(70)) == Decimal("26.5")


@pytest.mark.parametrize("margins, now", [
    (_of(20, 45, 30, 25, 30, -40, 5, 28), 30),  # not high now
    (_of(30, 25, 20, 22, 35, 50), 65),  # high, yet it never lost money
    (_of(10, -5, 8, 12, 9), 40),  # a loss, but no deep fall
    (_of(40, -20, 30), 70),  # too few years
    (_of(-60, -30, 10, -25, -20), 40),  # the middle is a loss: a company that has just begun to earn
])
def test_others_are_left_alone(margins, now):
    assert margin_after_the_peak(margins, Decimal(now)) is None


def test_only_ten_years_count():
    assert margin_after_the_peak(_of(40, -20, *[20] * 10), Decimal(70)) is None
