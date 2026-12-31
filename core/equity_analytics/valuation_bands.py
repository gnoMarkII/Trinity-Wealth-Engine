"""Valuation policy bands: upside verdict / stance gate, and bear-bull scenario margin shifts.

Architecture Layer: core/equity_analytics (pure domain).

One policy number: a name priced more than 15 % above its 12-month value is "overvalued", and the
same line stops every buy stance (buy now, breakout, dip plan). Changing it here moves both.
"""
from decimal import ROUND_HALF_UP, Decimal

UNDERVALUED_UPSIDE_PCT = 15.0
OVERVALUED_UPSIDE_PCT = -15.0


def upside_verdict(upside_pct: float) -> str:
    """undervalued / fairly_valued / overvalued for an upside in percent."""
    if upside_pct > UNDERVALUED_UPSIDE_PCT:
        return "undervalued"
    if upside_pct < OVERVALUED_UPSIDE_PCT:
        return "overvalued"
    return "fairly_valued"


# Reverse DCF implied-growth solver range (percent a year). A price outside it is "bounded_extreme":
# the implied growth reported is the bound itself, not a measurement.
IMPLIED_GROWTH_LOWER_BOUND_PCT = -20.0
IMPLIED_GROWTH_UPPER_BOUND_PCT = 60.0
# A price below what even -20 %/yr explains is a distress question the model cannot answer: its
# valuation score never rises above neutral (no buy strength from it).
BELOW_DCF_RANGE_MAX_VALUATION_SCORE = 60.0
# The same question the other way round: dear only by a year of unusually low profit, or by a price to book that an
# unusual return makes high.
UNCERTAIN_VALUE_MIN_VALUATION_SCORE = 40.0

SCENARIO_MARGIN_SHOCK_MAX = 0.03     # 3 margin points for margins of 20 % and above
SCENARIO_MARGIN_SHOCK_MIN = 0.01     # never less than 1 point
SCENARIO_MARGIN_SHOCK_SHARE = 0.15   # otherwise 15 % of the margin itself


def scenario_margin_shock(margin: float) -> float:
    """Bear / bull operating-margin shift, in decimal margin points.

    A flat 3 points takes a 5 % margin insurer to 2 % (value near zero) while barely moving a 50 %
    margin franchise; the shift scales with the margin between 1 and 3 points instead.
    """
    shock = Decimal(str(max(0.0, margin))) * Decimal(str(SCENARIO_MARGIN_SHOCK_SHARE))
    shock = max(Decimal(str(SCENARIO_MARGIN_SHOCK_MIN)), min(Decimal(str(SCENARIO_MARGIN_SHOCK_MAX)), shock))
    return float(shock.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
