"""Completeness & mapping tests for backend equity data-quality flag labels."""
from tools.market.equity_flag_registry import EQUITY_FLAG_CATEGORIES
from tools.market.equity_report_formatter import (
    DATA_QUALITY_FLAG_TRANSLATIONS,
    build_data_quality_flag_labels,
)

VALID_UI_CATEGORIES = {
    "critical_fallback",
    "model_methodology",
    "market_warning",
    "low_impact_fallback",
}


def test_every_registry_flag_has_non_empty_thai_translation():
    missing = sorted(set(EQUITY_FLAG_CATEGORIES) - set(DATA_QUALITY_FLAG_TRANSLATIONS))
    assert missing == [], f"Registry flags missing Thai translations: {missing}"

    for key in EQUITY_FLAG_CATEGORIES:
        label, subtext = DATA_QUALITY_FLAG_TRANSLATIONS[key]
        assert isinstance(label, str) and label.strip(), f"Empty label for {key}"
        assert isinstance(subtext, str) and subtext.strip(), f"Empty subtext for {key}"


def test_build_data_quality_flag_labels_maps_categories_correctly():
    flags = [
        "dcf_unified_with_reverse:dcf",
        "erp_policy_constant:dcf",
        "execution_exception",
        "rich_market_valuation_low_erp:dcf",
        "management_credibility_penalty:scorecard",
        "unknown_custom_flag:foo",
    ]
    labels = build_data_quality_flag_labels(flags)

    assert "unknown_custom_flag:foo" not in labels
    for key, entry in labels.items():
        assert entry["category"] in VALID_UI_CATEGORIES, f"Invalid UI category for {key}: {entry['category']}"
        assert entry["label"].strip()
        assert entry["subtext"].strip()

    assert labels["execution_exception"]["category"] == "critical_fallback"
    assert labels["erp_policy_constant:dcf"]["category"] == "model_methodology"
    assert labels["rich_market_valuation_low_erp:dcf"]["category"] == "market_warning"
    assert labels["dcf_unified_with_reverse:dcf"]["category"] == "low_impact_fallback"
