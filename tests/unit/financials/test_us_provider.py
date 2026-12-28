"""US statements: fiscal quarters, press-release EPS, and the work done per load."""
from datetime import date, datetime, timezone
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tools.market.financials.adapters.composite_us_provider import CompositeUsFinancialProvider
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, statement_to_dataframe
from tools.market.financials.adapters.sec_8k_subclient import Sec8KSubclient
from tools.market.financials.domain.models import FinancialCellDTO
from tools.market.financials.domain.stock_splits import SPLITS_UNCHECKED_WARNING, parse_split, restate_per_share


def _statement(rows):
    return SimpleNamespace(to_dataframe=lambda: pd.DataFrame(rows))


def _filing(form, end, filed, column, revenue, cash_flow):
    statements = SimpleNamespace(
        income_statement=lambda: _statement([{"concept": "us-gaap_Revenues", end: revenue}]),
        balance_sheet=lambda: None,
        cash_flow_statement=lambda: _statement([
            {"concept": "us-gaap_NetCashProvidedByUsedInOperatingActivities", f"{end} ({column})": cash_flow},
            {"concept": "us-gaap_PaymentsToAcquirePropertyPlantAndEquipment", f"{end} ({column})": 1.0},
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
    # A heading row that mentions diluted shares: its years are not earnings.
    ("2025-12-31", [("Three months ended December 31 (Quarter Ended)", "Twelve months ended December 31"),
                    ("(In millions, diluted, per-share amounts)", "2025", "2024", "2025", "2024"),
                    ("Earnings", "1,671", "1,429", "6,814", "5,009")], (None, None)),
    # Another period's table must not be used.
    ("2025-12-31", [("Three Months Ended September 30,",), ("2025", "2024"),
                    ("Diluted earnings per share", "1.00", "2.00")], (None, None)),
    # The full year comes first.
    ("2025-12-31", [("Year Ended December 31,", "Quarter Ended December 31,"), ("2025", "2025"),
                    ("Diluted earnings per share", "9.00", "2.00")], (None, None)),
    ("2025-12-31", [("Twelve Months Ended", "Three Months Ended"), ("December 31, 2025", "December 31, 2025"),
                    ("Diluted earnings per share", "9.00", "2.00")], (None, None)),
    # Continuing operations come first, under a heading; the EPS of the whole company is the one wanted.
    ("2025-12-31", [("Three months ended December 31", "Twelve months ended December 31"), ("2025", "2024", "2025", "2024"),
                    ("Earnings per share from continuing operations",), ("Diluted earnings per share", "1.10", "1.00", "4.10", "4.00"),
                    ("Basic earnings per share", "1.20", "1.05", "4.20", "4.05"),
                    ("Net earnings per share",), ("Diluted earnings per share", "1.30", "1.00", "4.30", "4.00"),
                    ("Basic earnings per share", "1.40", "1.05", "4.40", "4.05")], (1.40, 1.30)),
    # The same, named on every row.
    ("2025-12-31", [("Three Months Ended December 31,",), ("2025", "2024"),
                    ("Earnings per share from continuing operations - basic", "0.50", "1.00"),
                    ("Loss per share from discontinued operations - basic", "(0.10)", "0.20"),
                    ("Earnings per share - basic", "0.40", "1.20"),
                    ("Earnings per share - assuming dilution", "0.39", "1.19")], (0.40, 0.39)),
    ("2025-12-31", [("Three Months Ended December 31,",), ("2025", "2024"),
                    ("Diluted earnings per share from continuing operations", "0.50", "1.00")], (None, 0.50)),
])
def test_q4_eps_comes_from_the_right_column(year_end, rows, expected):
    filed = "2026-01-25"
    basic, diluted, _, _ = Sec8KSubclient().extract_q4_eps([_release(_table(*rows), filed)], 2025, year_end)
    assert (basic, diluted) == expected


def test_press_release_is_parsed_once_per_load_and_far_ones_are_not_downloaded():
    near = _release(_table(("nothing", "here")), "2026-03-20")  # within reach of two quarters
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


def _split(day, ratio):
    return parse_split(date.fromisoformat(day), ratio)


def test_eps_filed_before_a_split_is_restated_and_later_filings_are_not():
    def filing(end, filed, eps):
        made = _filing("10-Q", end, filed, "Q1", 10.0, 8.0)
        income = _statement([{"concept": "us-gaap_EarningsPerShareDiluted", end: eps}])
        statements = SimpleNamespace(
            income_statement=lambda: income, balance_sheet=lambda: None, cash_flow_statement=lambda: None,
        )
        made.xbrl = lambda: SimpleNamespace(statements=statements)
        return made

    edgar = EdgarSubclient()
    edgar.get_company_filings = MagicMock(return_value=([], [
        filing("2025-09-30", "2025-10-22", 5.87), filing("2026-09-30", "2026-10-21", 0.87),
    ], []))
    provider = CompositeUsFinancialProvider(edgar_subclient=edgar, split_source=lambda s: [_split("2025-11-17", 10.0)])
    income = next(c for c in provider.fetch_statements("X", "X").quarterly if c.statement_type == "income")
    newer, older = (p.items["eps_diluted"] for p in income.periods)

    assert (newer.value, newer.is_derived) == (0.87, False)
    assert (older.value, older.is_derived) == (0.587, True)
    assert older.derivation == "Filed as 5.87, restated for the 10-for-1 split on 2025-11-17"
    assert newer.yoy_growth_pct == pytest.approx(48.2, abs=0.1)


@pytest.mark.parametrize(("ratio", "expected"), [
    (10.0, Fraction(10)), (1.5, Fraction(3, 2)), (0.125, Fraction(1, 8)),
    (1.253, None), (1.061, None), (0.9535, None), (0.0, None),  # spin-offs and bad data
])
def test_only_real_splits_count(ratio, expected):
    split = _split("2026-01-02", ratio)
    assert (split and split.ratio) == expected


def test_reverse_split_raises_eps_and_filing_on_the_split_day_is_left_alone():
    items = {"eps_diluted": FinancialCellDTO(value=-0.5)}
    restate_per_share(items, date(2026, 1, 2), [_split("2026-01-02", 0.125)])
    assert items["eps_diluted"].value == -0.5
    restate_per_share(items, date(2026, 1, 1), [_split("2026-01-02", 0.125)])
    assert items["eps_diluted"].value == -4.0


def test_unreadable_splits_are_reported_and_a_new_split_counts_as_news():
    since = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    provider = _provider([], [_filing("10-Q", "2026-09-30", "2026-10-21", "Q3", 1.0, 1.0)])
    provider._split_source = lambda symbol: None
    assert SPLITS_UNCHECKED_WARNING in provider.fetch_statements("X", "X").warnings
    # Unknown, not "nothing new": renewing would move the sync date past a split nobody saw.
    assert provider.has_new_filings("X", since) is None
    provider._split_source = lambda symbol: []
    assert provider.has_new_filings("X", since) is False
    provider._split_source = lambda symbol: [_split("2026-12-10", 4.0)]
    assert provider.has_new_filings("X", since) is True


def _fcf(rows, operating, calculated, filed="2025-10-29", end="2025-09-30", continuing=None):
    adjustments, reported, _, explanation, reason = Sec8KSubclient().extract_fcf_reconciliation(
        [_release(_table(*rows), filed)], end, operating, calculated, continuing_cash_flow=continuing,
    )
    return reported, adjustments, explanation, reason


def test_reported_fcf_is_read_from_the_column_with_the_same_operating_cash_flow():
    # Quarters are named "Q3 2025", without a month.
    rows = [("", "Q1 2025", "Q2 2025", "Q3 2025", "TTM"),
            ("Net cash provided by operating activities", "36,150", "27,747", "48,414", "151,424"),
            ("Less: purchases of property and equipment", "(17,197)", "(22,446)", "(23,953)", "(77,872)"),
            ("Free cash flow", "18,953", "5,301", "24,461", "73,552")]
    assert _fcf(rows, 48_414e6, 24_461e6)[:2] == (24_461e6, 0.0)
    assert _fcf(rows, 40_000e6, 20_000e6)[3] == "FCF_RECONCILIATION_FAILED"  # the company states one, for other periods


def test_reported_fcf_may_start_from_the_cash_flow_of_continuing_operations():
    rows = [("Cash flows from operating activities", "2,100", "6,000"), ("Add: gross additions to property", "(300)", "(900)"),
            ("Less: separation cash expenditures", "(50)", "(150)"), ("Free cash flow", "1,850", "5,250")]
    assert _fcf(rows, 2_000e6, 1_700e6)[3] == "FCF_RECONCILIATION_FAILED"
    reported, adjustments, explanation, _ = _fcf(rows, 2_000e6, 1_700e6, continuing=2_100e6)
    assert (reported, adjustments) == (1_850e6, 150e6)
    assert "discontinued operations, left out by the company (+100.0M)" in explanation


def test_cash_flow_of_continuing_operations_is_counted_per_quarter(monkeypatch):
    def filing(form, end, filed, column, total, continuing):
        filing = _filing(form, end, filed, column, 10.0, total)
        rows = [("NetCashProvidedByUsedInOperatingActivities", total), ("PaymentsToAcquirePropertyPlantAndEquipment", 1.0),
                ("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", continuing)]
        filing.xbrl().statements.cash_flow_statement = lambda: _statement(
            [{"concept": f"us-gaap_{tag}", f"{end} ({column})": amount} for tag, amount in rows])
        return filing

    asked = {}

    def read(self, releases, end, operating, calculated, exhibits=None, continuing_cash_flow=None):
        asked.setdefault(end, []).append((operating, continuing_cash_flow))
        return None, None, None, None, "FCF_RECONCILIATION_NOT_FOUND"

    monkeypatch.setattr(Sec8KSubclient, "extract_fcf_reconciliation", read)
    _provider([filing("10-K", "2025-12-31", "2026-02-01", "FY", 50.0, 58.0)], [
        filing("10-Q", "2025-03-31", "2025-04-20", "Q1", 10.0, 11.0),
        filing("10-Q", "2025-06-30", "2025-07-20", "YTD", 22.0, 25.0),
        filing("10-Q", "2025-09-30", "2025-10-20", "YTD", 35.0, 40.0),
    ]).fetch_statements("X", "X")
    assert asked == {"2025-12-31": [(50.0, 58.0), (15.0, 18.0)], "2025-03-31": [(10.0, 11.0)],
                     "2025-06-30": [(12.0, 14.0)], "2025-09-30": [(13.0, 15.0)]}


def test_release_without_a_free_cash_flow_amount_is_not_a_failure():
    rows = [("Operating cash flow of $4.6 billion",), ("Free cash flow growth", "9%")]
    assert _fcf(rows, 100e6, 50e6)[3] == "FCF_RECONCILIATION_NOT_FOUND"


def test_every_line_between_operating_and_free_cash_flow_is_counted():
    rows = [("GAAP net cash provided by operating activities", "813"),
            ("Additions to property, plant, and equipment (gross capital expenditures)", "(6,203)"),
            ("Proceeds from capital-related government incentives", "819"),
            ("Partner contributions, net", "897"),
            ("Net purchase of property, plant, and equipment (net capital expenditures)", "(4,487)"),
            ("Payments on finance leases", "(6)"),
            ("Adjusted free cash flow", "(3,680)"),
            ("GAAP net cash used for investing activities", "81")]
    reported, adjustments, explanation, _ = _fcf(rows, 813e6, -5_390e6)
    assert (reported, adjustments) == (-3_680e6, 1_710e6)
    assert "Partner contributions, net (+897.0M)" in explanation


@pytest.mark.parametrize(("less", "free_cash_flow"), [("(85)", "1,136"), ("(85)", "966"), ("85", "966")])
def test_less_lines_are_read_the_way_that_adds_up(less, free_cash_flow):
    rows = [("Cash flows from operating activities", "1,318"), ("Add: gross additions to property", "(267)"),
            ("Less: Corporate restructuring", less), ("Free cash flow", free_cash_flow)]
    assert _fcf(rows, 1_318e6, 1_051e6)[0] == float(free_cash_flow.replace(",", "")) * 1e6


def test_fcf_that_does_not_add_up_is_unavailable_and_a_cash_flow_statement_above_is_ignored():
    rows = [("Cash flows from operating activities:",), ("Adjustments to reconcile net income:", "999"),
            ("Net cash provided by operating activities", "2,026,257"), ("Proceeds from issuance of debt", "35,746"),
            ("Net cash provided by operating activities", "2,026,257"), ("Purchases of property and equipment", "(407,729"),
            ("Non-GAAP free cash flow", "1,618,528")]
    assert _fcf(rows, 2_026_257e3, 1_618_528e3)[:2] == (1_618_528e3, 0.0)
    assert _fcf(rows[:-1] + [("Non-GAAP free cash flow", "900,000")], 2_026_257e3, 1_618_528e3)[3] == "FCF_RECONCILIATION_FAILED"


def test_large_filings_are_read_in_processes_and_fall_back_when_those_fail(monkeypatch):
    import tools.market.financials.adapters.edgar_subclient as module

    class Broken:
        started = 0

        def __init__(self, max_workers):
            Broken.started += 1

        def __enter__(self):
            raise OSError("no processes")

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(module, "ProcessPoolExecutor", Broken)
    filings = [_filing("10-Q", f"2025-0{m}-30", "2025-10-01", "Q1", float(m), 1.0) for m in (3, 6, 9)]

    def revenues():
        return [s.income.iloc[0, 1] for s in EdgarSubclient().read_statements(filings)]

    assert revenues() == [3.0, 6.0, 9.0] and Broken.started == 0
    monkeypatch.setattr(module, "_WORTH_PROCESSES_SECONDS", -1.0)
    assert revenues() == [3.0, 6.0, 9.0] and Broken.started == 1
    assert EdgarSubclient().read_statements([]) == []


def test_unreadable_statement_keeps_the_ones_read_before_it():
    from tools.market.financials.adapters.edgar_subclient import read_statements

    filing = _filing("10-K", "2025-12-31", "2026-02-01", "FY", 5.0, 1.0)
    filing.xbrl().statements.balance_sheet = MagicMock(side_effect=ValueError("bad"))
    read = read_statements(filing)
    assert read.income is not None and read.balance_sheet is None and read.cash_flow is None
