"""US statements: fiscal quarters, press-release EPS, and the work done per load."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tools.market.financials.adapters.composite_us_provider import CompositeUsFinancialProvider
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, statement_to_dataframe
from tools.market.financials.adapters.sec_8k_subclient import Sec8KSubclient


def _statement(rows):
    return SimpleNamespace(to_dataframe=lambda: pd.DataFrame(rows))


def _filing(form, end, filed, column, revenue, cash_flow):
    statements = SimpleNamespace(
        income_statement=lambda: _statement([{"concept": "us-gaap_Revenues", end: revenue}]),
        balance_sheet=lambda: None,
        cash_flow_statement=lambda: _statement([
            {"concept": "us-gaap_NetCashProvidedByUsedInOperatingActivities", f"{end} ({column})": cash_flow},
        ]),
    )
    return SimpleNamespace(
        form=form, period_of_report=end, filing_date=filed, url=None, accession_no=end,
        sgml=lambda: None, xbrl=lambda: SimpleNamespace(statements=statements),
    )


def _provider(annual, quarterly, releases=()):
    edgar = EdgarSubclient()
    edgar.get_company_filings = MagicMock(return_value=(annual, quarterly, list(releases)))
    return CompositeUsFinancialProvider(edgar_subclient=edgar)


def _values(categories, statement, key):
    periods = next(c for c in categories if c.statement_type == statement).periods
    return {p.period_key: p.items[key].value if key in p.items else None for p in periods}


MAY_YEAR = [
    _filing("10-Q", "2025-08-31", "2025-09-10", "Q1", 10.0, 8.0),
    _filing("10-Q", "2025-11-30", "2025-12-10", "YTD", 11.0, 10.0),
    _filing("10-Q", "2026-02-28", "2026-03-10", "YTD", 12.0, 17.0),
]


def test_quarters_of_a_may_year_end_are_complete_and_standalone():
    result = _provider([_filing("10-K", "2026-05-31", "2026-06-20", "FY", 47.0, 32.0)], MAY_YEAR).fetch_statements("X", "X")

    assert _values(result.quarterly, "income", "revenue") == {
        "2026-Q4": 14.0, "2026-Q3": 12.0, "2026-Q2": 11.0, "2026-Q1": 10.0,
    }
    # The February filing reports nine months; only its own three months may be shown.
    assert _values(result.quarterly, "cash_flow", "operating_cash_flow") == {
        "2026-Q4": 15.0, "2026-Q3": 7.0, "2026-Q2": 2.0, "2026-Q1": 8.0,
    }


def test_year_to_date_total_is_never_shown_as_a_first_quarter():
    # No annual report: December is assumed, which makes the February period look like Q1.
    result = _provider([], MAY_YEAR[2:]).fetch_statements("X", "X")
    assert _values(result.quarterly, "cash_flow", "operating_cash_flow") == {"2026-Q1": None}
    assert any("December" in warning for warning in result.warnings)


def _release(html, filed="2026-01-25", items="2.02,9.01"):
    attachment = MagicMock(document="ex991.htm", description="Press Release", url=None)
    attachment.download.return_value = html
    return SimpleNamespace(filing_date=filed, attachments=[attachment], items=items, url=None, sgml=MagicMock())


def _table(*rows):
    return "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows) + "</table>"


@pytest.mark.parametrize(("year_end", "rows", "expected"), [
    # Prior year first, with the day and the year in separate rows.
    ("2025-12-31", [("Quarter Ended December 31,", "Year Ended December 31,"), ("2024", "2025", "2024", "2025"),
                    ("Diluted net income per share", "$", "2.15", "$", "2.82", "$", "8.04", "$", "10.81")], (None, 2.82)),
    # A loss in parentheses above bare Basic/Diluted share counts.
    ("2025-12-27", [("Three Months Ended", "Twelve Months Ended"),
                    ("(In Millions, Except Per Share)", "Dec 27, 2025", "Dec 28, 2024", "Dec 27, 2025", "Dec 28, 2024"),
                    ("Loss per share-basic", "(0.12)", "(0.03)", "(0.06)", "(4.38)"),
                    ("Loss per share-diluted", "(0.12)", "(0.03)", "(0.06)", "(4.38)"),
                    ("Weighted average shares outstanding:",), ("Basic", "856", "319", "530", "280"),
                    ("Diluted", "856", "319", "530", "280")], (-0.12, -0.12)),
    # Another period's table must not be used.
    ("2025-12-31", [("Three Months Ended September 30,",), ("2025", "2024"),
                    ("Diluted earnings per share", "1.00", "2.00")], (None, None)),
    # The full year comes first.
    ("2025-12-31", [("Year Ended December 31,", "Quarter Ended December 31,"), ("2025", "2025"),
                    ("Diluted earnings per share", "9.00", "2.00")], (None, None)),
    ("2025-12-31", [("Twelve Months Ended", "Three Months Ended"), ("December 31, 2025", "December 31, 2025"),
                    ("Diluted earnings per share", "9.00", "2.00")], (None, None)),
])
def test_q4_eps_comes_from_the_right_column(year_end, rows, expected):
    filed = "2026-01-25"
    basic, diluted, _ = Sec8KSubclient().extract_q4_eps([_release(_table(*rows), filed)], 2025, year_end)
    assert (basic, diluted) == expected


def test_press_release_is_parsed_once_per_load_and_far_ones_are_not_downloaded():
    near = _release(_table(("nothing", "here")), "2026-04-05")
    far = _release(_table(("nothing", "here")), "2020-01-05")
    _provider(
        [_filing("10-K", "2026-05-31", "2026-06-20", "FY", 47.0, 32.0)], MAY_YEAR, [near, far],
    ).fetch_statements("X", "X")
    assert near.attachments[0].download.call_count == 1
    near.sgml.assert_called_once()
    far.sgml.assert_not_called()


def test_only_earnings_releases_are_listed(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test test@example.com")
    groups = {"8-K": [SimpleNamespace(items=i) for i in ("5.02", "2.02,9.01", "", None)]}
    company = SimpleNamespace(get_filings=lambda form: groups.get(form[0], []))
    _, _, releases = EdgarSubclient(company_factory=lambda ticker: company).get_company_filings("X")
    assert [r.items for r in releases] == ["2.02,9.01", "", None]


def test_failed_prefetch_does_not_stop_the_load():
    broken = SimpleNamespace(sgml=MagicMock(side_effect=OSError("reset")))
    fine = SimpleNamespace(sgml=MagicMock())
    EdgarSubclient().prefetch([broken, fine])
    fine.sgml.assert_called_once()


class _LibraryStatement:
    """Mirrors how edgartools builds a statement table."""

    def __init__(self, raw):
        self.raw = raw
        self.full_lookups = 0

    def get_raw_data(self):
        return self.raw

    def _add_metadata_columns(self, df):
        self.full_lookups += 1
        df["preferred_sign"] = -1
        return df

    def to_dataframe(self):
        df = self._add_metadata_columns(pd.DataFrame({"concept": ["Capex"], "2025": [5.0]}))
        df["2025"] = df["2025"] * df["preferred_sign"]
        return df


def test_display_sign_is_kept_without_the_full_lookup():
    statement = _LibraryStatement([{"concept": "Capex", "preferred_signs": {"2025": -1}}])
    assert statement_to_dataframe(statement)["2025"].tolist() == [-5.0]
    assert statement.full_lookups == 0


def test_changed_library_internals_fall_back_to_the_full_lookup():
    statement = _LibraryStatement(raw=None)
    assert statement_to_dataframe(statement)["2025"].tolist() == [-5.0]
    assert statement.full_lookups == 1


@pytest.mark.parametrize(("filed", "expected"), [("2026-12-08", False), ("2026-12-09", True), ("2026-12-10", True)])
def test_new_filings_are_judged_by_new_york_date(filed, expected):
    provider = _provider([], [SimpleNamespace(filing_date=filed)])
    # 02:00 UTC on the 10th is still the 9th in New York.
    assert provider.has_new_filings("X", datetime(2026, 12, 10, 2, tzinfo=timezone.utc)) is expected


def test_new_filing_check_is_unknown_when_sec_does_not_answer():
    provider = _provider([], [])
    provider._edgar_client.get_company_filings.return_value = None
    assert provider.has_new_filings("X", datetime.now(timezone.utc)) is None
