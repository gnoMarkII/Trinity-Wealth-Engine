"""The forward DCF, the sector figures and the price levels say the same as before, to the last digit."""
import json

import pytest

from tests.unit.market.stock_figure_cases import CASES, KEPT, NAMES, figures

BEFORE = json.loads(KEPT.read_text(encoding="utf-8"))


def test_every_case_has_a_kept_answer():
    assert {kind: list(answers) for kind, answers in BEFORE.items()} == {kind: list(cases) for kind, cases in CASES.items()}


@pytest.mark.parametrize("kind, name", NAMES)
def test_the_figures_are_the_same_as_before(kind, name):
    assert figures(kind, name) == BEFORE[kind][name]


def test_the_cases_reach_every_kind_of_answer():
    values = {answer["valuation_verdict"] for answer, _ in BEFORE["forward_dcf"].values() if answer}
    assert values == {"undervalued", "fairly_valued", "overvalued", "unavailable"}
    levels = [answer for answer, _ in BEFORE["tactical_setup"].values() if answer["status"] == "available"]
    assert {level["price_stage"] for level in levels} == {
        "STAGE_1_BASE", "STAGE_2_MARKUP", "STAGE_3_DISTRIBUTION", "STAGE_4_MARKDOWN", "UNKNOWN",
    }
    assert {level["pullback_entry_status"] for level in levels} == {
        "below_stop", "in_buy_zone", "between_zone_and_target", "at_or_above_target", "unavailable",
    }
    assert {level["breakout_entry_status"] for level in levels} == {"pre_trigger", "eligible", "chased", "expired"}
