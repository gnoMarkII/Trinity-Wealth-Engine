"""Yahoo statements: quarter names follow the company's fiscal year."""
from types import SimpleNamespace

import pandas as pd
import pytest

from tools.market.financials.adapters.thai_set_provider import ThaiSetFinancialProvider


def _ticker(quarters, years):
    def frame(ends):
        return pd.DataFrame({pd.Timestamp(end): {"Total Revenue": 1.0} for end in ends})

    empty = pd.DataFrame()
    return SimpleNamespace(
        quarterly_income_stmt=frame(quarters), income_stmt=frame(years), quarterly_balance_sheet=empty,
        balance_sheet=empty, quarterly_cashflow=empty, cashflow=empty,
    )


@pytest.mark.parametrize(("market", "years", "quarters"), [
    ("US", ["2026-01-31", "2025-01-31"], {"2026-10-31": "2027-Q3", "2026-01-31": "2026-Q4", "2025-10-31": "2026-Q3"}),
    # The year that just closed has no annual statement yet.
    ("US", ["2025-05-31"], {"2026-08-31": "2027-Q1", "2026-05-31": "2026-Q4", "2026-02-28": "2026-Q3"}),
    ("US", ["2025-12-31"], {"2026-09-30": "2026-Q3", "2025-12-31": "2025-Q4"}),
    ("TH", ["2025-09-30"], {"2025-12-31": "2026-Q1", "2025-09-30": "2025-Q4"}),
    ("TH", [], {"2026-03-31": "2026-Q1", "2025-12-31": "2025-Q4"}),  # December is assumed
])
def test_quarters_follow_the_fiscal_year(market, years, quarters):
    provider = ThaiSetFinancialProvider(market=market, ticker_factory=lambda symbol: _ticker(quarters, years))
    periods = provider.fetch_statements("X", "X").quarterly[0].periods
    assert {p.period_end_date: p.period_key for p in periods} == quarters
