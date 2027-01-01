"""Test market_tools: ticker normalization, currency-aware formatting, TH/US market routing"""
import pytest


import tools.market.core as core



# --- Pure helpers ---




class TestCurrencyFor:
    def test_th_returns_thb(self):
        assert core._currency_for("TH") == "THB"

    def test_us_returns_usd(self):
        assert core._currency_for("US") == "USD"


class TestFmtLargeWithCurrency:
    def test_default_currency_usd(self):
        assert core._fmt_large(1_500_000_000) == "1.50B USD"

    def test_custom_currency_thb(self):
        assert core._fmt_large(1_500_000_000, "THB") == "1.50B THB"

    def test_trillion(self):
        assert core._fmt_large(2.5e12, "USD") == "2.50T USD"

    def test_million(self):
        assert core._fmt_large(5_000_000, "THB") == "5.00M THB"

    def test_none_returns_na(self):
        assert core._fmt_large(None, "THB") == "N/A"
