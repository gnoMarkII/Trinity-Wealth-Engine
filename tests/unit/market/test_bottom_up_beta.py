"""Bottom-up beta: industry table, relevering, Yahoo mapping and selection in the quant tool."""
from datetime import date
from decimal import Decimal

import pytest

from core.equity_analytics.industry_betas import (
    US_UNLEVERED_BETA_CASH_CORRECTED,
    bottom_up_beta,
    relever_beta,
)
from tools.market.dcf_valuation import cost_of_equity_beta
from tools.market.industry_beta_map import (
    YAHOO_INDUSTRY_TO_DAMODARAN,
    YAHOO_SECTOR_TO_DAMODARAN,
    resolve_damodaran_industry,
)


def test_every_mapping_points_at_a_published_industry():
    targets = set(YAHOO_INDUSTRY_TO_DAMODARAN.values()) | set(YAHOO_SECTOR_TO_DAMODARAN.values())
    assert targets <= set(US_UNLEVERED_BETA_CASH_CORRECTED)


def test_table_values_match_source_spot_checks():
    t = US_UNLEVERED_BETA_CASH_CORRECTED
    assert len(t) == 96  # 94 industries + 2 total-market rows
    assert t["Telecom. Services"] == Decimal("0.38")
    assert t["Beverage (Soft)"] == Decimal("0.58")
    assert t["Semiconductor"] == Decimal("1.50")


def test_relever_matches_hand_calculation_for_att():
    # 0.38 x (1 + 0.79 x 1.13) = 0.7192 -> 0.72
    assert relever_beta(Decimal("0.38"), Decimal("1.13"), Decimal("0.21")) == Decimal("0.72")


def test_relever_caps_debt_to_equity():
    assert relever_beta(Decimal("0.5"), Decimal("12"), Decimal("0.2")) == relever_beta(
        Decimal("0.5"), Decimal("3"), Decimal("0.2")
    )


def test_bottom_up_staleness_and_unknown_industry():
    assert not bottom_up_beta("Telecom. Services", Decimal("1"), Decimal("0.2"), today=date(2026, 12, 19)).is_stale
    assert bottom_up_beta("Telecom. Services", Decimal("1"), Decimal("0.2"), today=date(2027, 6, 1)).is_stale
    assert bottom_up_beta("No Such Industry", Decimal("1"), Decimal("0.2")) is None


@pytest.mark.parametrize("industry, sector, expected", [
    ("Telecom Services", "Communication Services", ("Telecom. Services", "industry")),
    ("Beverages - Non-Alcoholic", "Consumer Defensive", ("Beverage (Soft)", "industry")),
    ("Brand New Industry", "Utilities", ("Utility (General)", "sector")),
    (None, None, (None, None)),
])
def test_resolution_order(industry, sector, expected):
    assert resolve_damodaran_industry(industry, sector) == expected


def test_override_is_used_as_is_and_skips_blume():
    beta, flags = cost_of_equity_beta(-0.02, 0.72)
    assert beta == Decimal("0.72") and flags == []
    beta, flags = cost_of_equity_beta(-0.02, None)
    assert beta == Decimal("0.32") and flags == ["blume_adjusted_beta:dcf"]
