"""US statements: total revenue, reporting currency, and amendments without accounts."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tools.market.financials.adapters.composite_us_provider import CompositeUsFinancialProvider
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, statement_currency
from tools.market.financials.domain.models import FinancialCellDTO, FinancialPeriodDTO
from tools.market.financials.domain.normalizer import extract_canonical_cell_from_df, resolve_sub_line_items
from tools.market.financials.domain.validator import validate_periods

COL = "2025-12-31 (FY)"
CONTRACTS = "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax"


def _revenue(*rows):
    df = pd.DataFrame(
        [{"concept": c, "standard_concept": std, "dimension": dim, COL: value} for c, std, dim, value in rows]
    )
    value, concept = extract_canonical_cell_from_df(df, "revenue", COL)
    items = {"revenue": FinancialCellDTO(value=value, source_concept=concept)}
    resolve_sub_line_items("income", items, df=df, target_col=COL)
    return items["revenue"]


@pytest.mark.parametrize(("rows", "expected"), [
    # JPM: trading income is labelled "Revenue" by the library.
    ([("us-gaap_PrincipalTransactionsRevenue", "Revenue", False, 27.2), ("us-gaap_NoninterestIncome", None, False, 87.0),
      ("us-gaap_InterestIncomeExpenseNet", None, False, 95.4), ("us-gaap_RevenuesNetOfInterestExpense", None, False, 182.4)], 182.4),
    # BRK-B: premiums come before the total.
    ([("us-gaap_PremiumsEarnedNet", "Revenue", False, 177.8), ("us-gaap_Revenues", "Revenue", False, 371.4)], 371.4),
    # AFL: losses on investments make the total smaller than its premiums.
    ([("us-gaap_PremiumsEarnedNet", "Revenue", False, 3.304), ("us-gaap_Revenues", "Revenue", False, 3.271)], 3.271),
    # GM: sales leave out the finance arm.
    ([(CONTRACTS, "Revenue", False, 168.0), ("us-gaap_Revenues", "Revenue", False, 185.0)], 185.0),
    # AAPL and GOOGL have a single line.
    ([(CONTRACTS, "Revenue", False, 416.2)], 416.2),
    ([("us-gaap_Revenues", "Revenue", False, 402.8)], 402.8),
    # Segment rows and a company's own tag of the same name are not the total.
    ([(CONTRACTS, "Revenue", False, 100.0), ("us-gaap_Revenues", None, True, 60.0), ("abc_Revenues", None, False, 70.0)], 100.0),
    # One half of a bank's revenue is not its total.
    ([(CONTRACTS, "Revenue", False, 100.0), ("us-gaap_InterestIncomeExpenseNet", None, False, -5.0)], 100.0),
])
def test_revenue_is_the_total_of_the_income_statement(rows, expected):
    cell = _revenue(*rows)
    assert (cell.value, cell.is_derived) == (expected, False)


def test_bank_without_a_total_adds_up_its_two_parts():
    cell = _revenue(
        (CONTRACTS, "Revenue", False, 4.0),
        ("us-gaap_InterestIncomeExpenseNet", None, False, 16.65), ("us-gaap_NoninterestIncome", None, False, 11.89),
    )
    assert (cell.value, cell.source_type, cell.is_derived) == (28.54, "derived", True)
    assert cell.derivation == "Net Interest Income + Noninterest Income"


def _line(key, *rows):
    df = pd.DataFrame([{"concept": c, "standard_concept": std, "dimension": dim, COL: value} for c, std, dim, value in rows])
    return extract_canonical_cell_from_df(df, key, COL)[0]


@pytest.mark.parametrize(("key", "rows", "expected"), [
    # JPM: bonds held to maturity come before the total under the same library label.
    ("total_assets", [("us-gaap_DebtSecuritiesHeldToMaturity", "Assets", False, 270.1), ("us-gaap_Assets", "Assets", False, 4424.9)], 4424.9),
    ("total_liabilities", [("us-gaap_UnearnedPremiums", "Liabilities", False, 31.3), ("us-gaap_Liabilities", "Liabilities", False, 502.5)], 502.5),
    # A statement without the total shows none, never one of its parts.
    ("total_liabilities", [("us-gaap_SecuredDebt", "Liabilities", False, 12.9)], None),
    ("total_assets", [("us-gaap_Assets", "Assets", True, 60.0), ("us-gaap_Assets", "Assets", False, 100.0)], 100.0),
    # Staff pay of a bank is not cost of goods; a shop's cost of sales still is.
    ("cost_of_revenue", [("us-gaap_LaborAndRelatedExpense", "CostOfGoodsAndServicesSold", False, 54.5)], None),
    ("cost_of_revenue", [("us-gaap_CostOfRevenue", "CostOfGoodsAndServicesSold", False, 535.0)], 535.0),
    # UNH and GE: profit of minority owners, or of continuing operations, comes first.
    ("net_income", [("us-gaap_ProfitLoss", "NetIncome", False, 12.8), ("us-gaap_NetIncomeLoss", "NetIncome", False, 12.1)], 12.1),
    ("net_income", [("us-gaap_IncomeLossFromContinuingOperations", "NetIncomeLoss", False, 8.6),
                    ("us-gaap_NetIncomeLoss", None, True, 1.0), ("us-gaap_NetIncomeLoss", None, False, 8.7)], 8.7),
    ("net_income", [("us-gaap_ProfitLoss", "NetIncomeLoss", False, 5.0)], 5.0),
    ("long_term_investments", [("us-gaap_PremiumsAndOtherReceivablesNet", "LongTermInvestments", False, 44.3)], None),
])
def test_a_part_is_never_shown_as_the_total(key, rows, expected):
    assert _line(key, *rows) == expected


def _balance(**tags):
    df = pd.DataFrame([{"concept": f"us-gaap_{t}", "standard_concept": None, "dimension": False, COL: v} for t, v in tags.items()])
    keys = ("total_assets", "total_liabilities", "stockholders_equity", "noncontrolling_interests", "total_equity")
    period = FinancialPeriodDTO(period_key="2025-FY", fiscal_year=2025, period_end_date="2025-12-31", period_kind="instant", form_type="10-K")
    for key in keys:
        value, concept = extract_canonical_cell_from_df(df, key, COL)
        period.items[key] = FinancialCellDTO(
            value=value, source_concept=concept, source_type="unavailable" if value is None else "reported",
        )
    resolve_sub_line_items("balance_sheet", period.items, df=df, target_col=COL)
    return period.items["total_liabilities"], validate_periods([], [period], [])[1]


EQUITY = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"


def test_missing_total_liabilities_are_what_equity_leaves_over():
    # WMT: part of the equity can be handed back and is shown outside total equity.
    cell, warnings = _balance(Assets=284.668e9, RedeemableNoncontrollingInterestEquityCarryingAmount=0.293e9, **{EQUITY: 105.887e9})
    assert (cell.value, cell.source_type, cell.is_derived) == (178.488e9, "derived", True)
    assert cell.derivation == "Total Assets - Total Equity - Redeemable Equity"
    assert warnings == []
    cell, _ = _balance(Assets=195.736e9, **{EQUITY: 53.019e9})
    assert (cell.value, cell.derivation) == (142.717e9, "Total Assets - Total Equity")
    assert _balance(Assets=195.736e9)[0].value is None


def test_second_total_that_balances_is_the_real_one():
    # BRK-B 2022: the first "Total liabilities" leaves out deferred taxes.
    rows = [("us-gaap_Assets", "Total assets", 948.452e9), ("us-gaap_Liabilities", "Total liabilities", 390.815e9),
            ("brka_LiabilitiesIncludingDeferredIncomeTaxes", "Total liabilities", 467.835e9)]
    items = {key: FinancialCellDTO(value=v) for key, v in
             (("total_assets", 948.452e9), ("total_liabilities", 390.815e9), ("total_equity", 480.617e9))}
    df = pd.DataFrame([{"concept": c, "label": label, "dimension": False, COL: v} for c, label, v in rows])
    resolve_sub_line_items("balance_sheet", items, df=df, target_col=COL)
    cell = items["total_liabilities"]
    assert (cell.value, cell.source_concept, cell.is_derived) == (467.835e9, rows[2][0], False)


def test_redeemable_equity_does_not_look_like_a_gap():
    # UNH reports total liabilities itself.
    tags = {"Assets": 309.581e9, "Liabilities": 207.883e9, EQUITY: 100.090e9}
    cell, warnings = _balance(RedeemableNoncontrollingInterestEquityCarryingAmount=1.608e9, **tags)
    assert (cell.value, cell.is_derived, warnings) == (207.883e9, False, [])
    assert len(_balance(**tags)[1]) == 1


UNITS = {"Unit_x7": {"measure": "iso4217:CAD"}, "eur": {"measure": "iso4217:EUR"}, "s": {"measure": "shares"}}


def _statement(rows, unit="Unit_x7"):
    end = next(k for k in rows[0] if k != "concept")[:10]
    return SimpleNamespace(
        to_dataframe=lambda: pd.DataFrame(rows),
        get_raw_data=lambda: [{"concept": r["concept"], "units": {f"duration_2025-01-01_{end}": unit}} for r in rows],
    )


def test_currency_comes_from_the_units_of_the_statement():
    xbrl = SimpleNamespace(units=UNITS)
    statement = SimpleNamespace(get_raw_data=lambda: [
        {"units": {"duration_2025-01-01_2025-12-31": "Unit_x7", "duration_2024-01-01_2024-12-31": "eur"}},
        {"units": {"duration_2025-01-01_2025-12-31": "s"}}, {"units": None}, {},
    ])
    assert statement_currency(xbrl, statement, "2025-12-31") == "CAD"
    assert statement_currency(xbrl, statement, "2024-12-31") == "EUR"
    assert statement_currency(xbrl, statement, "2023-12-31") is None
    assert statement_currency(SimpleNamespace(), statement, "2025-12-31") is None


def _filing(form, end, filed, revenue, unit="Unit_x7"):
    income = _statement([{"concept": "us-gaap_Revenues", end: revenue}], unit) if revenue else None
    statements = SimpleNamespace(
        income_statement=lambda: income, balance_sheet=lambda: None, cash_flow_statement=lambda: None,
    )
    return SimpleNamespace(
        form=form, period_of_report=end, filing_date=filed, url=None, accession_no=f"{form} {end}",
        sgml=MagicMock(), xbrl=lambda: SimpleNamespace(statements=statements, units=UNITS),
    )


def _annual(*filings):
    edgar = EdgarSubclient()
    edgar.get_company_filings = MagicMock(return_value=(list(filings), [], []))
    result = CompositeUsFinancialProvider(edgar_subclient=edgar).fetch_statements("X", "X")
    return result, {p.fiscal_year: p.items["revenue"].value if p.items else None for p in result.annual[0].periods}


def test_amendment_without_accounts_does_not_hide_the_annual_report():
    filings = []
    for year in range(2025, 2019, -1):
        filings.append(_filing("10-K/A", f"{year}-12-31", f"{year + 1}-03-10", None))
        filings.append(_filing("10-K", f"{year}-12-31", f"{year + 1}-02-10", float(year)))
    result, revenue = _annual(*filings)
    assert revenue == {year: float(year) for year in range(2021, 2026)}
    assert (result.currency, result.warnings) == ("CAD", [])
    assert [f.sgml.call_count for f in filings] == [1] * 10 + [0, 0]


def test_amendment_with_accounts_still_replaces_the_original():
    _, revenue = _annual(
        _filing("10-K/A", "2025-12-31", "2026-03-10", 11.0), _filing("10-K", "2025-12-31", "2026-02-10", 10.0),
    )
    assert revenue == {2025: 11.0}


def test_growth_is_not_calculated_across_a_change_of_currency():
    result, _ = _annual(
        _filing("10-K", "2025-12-31", "2026-02-10", 12.0), _filing("10-K", "2024-12-31", "2025-02-10", 10.0, unit="eur"),
        _filing("10-K", "2023-12-31", "2024-02-10", 8.0, unit="eur"),
    )
    assert result.currency == "CAD"
    assert "2023-12-31 (EUR), 2024-12-31 (EUR)" in result.warnings[0]
    assert [p.items["revenue"].yoy_growth_pct for p in result.annual[0].periods] == [None, 25.0, None]


def test_accounting_warnings_do_not_name_a_currency():
    period = FinancialPeriodDTO(period_key="2025-FY", fiscal_year=2025, period_end_date="2025-12-31", period_kind="instant", form_type="10-K")
    period.items = {k: FinancialCellDTO(value=v) for k, v in (("total_assets", 9e9), ("total_liabilities", 1e9), ("total_equity", 1e9))}
    _, warnings, _ = validate_periods([], [period], [])
    assert warnings == ["Reconciliation gap in 2025-FY: Assets (9,000,000,000) != Liab + Total Equity (2,000,000,000)"]


def test_revenue_of_utilities_and_under_a_tag_of_its_own():
    # DUK names its total under the tag of utilities; IMO used its own tag up to 2021.
    cell = _revenue(("us-gaap_RegulatedOperatingRevenueGas", None, False, 2.87),
                    ("us-gaap_RegulatedAndUnregulatedOperatingRevenue", "ElectricUtilityRevenue", False, 32.237))
    assert cell.value == 32.237
    df = pd.DataFrame([{"concept": c, "label": label, "dimension": dim, COL: v} for c, label, dim, v in (
        ("imo_RevenuesIncludingFederalExciseTax", "Revenues", False, 37.508), ("imo_Total", "Total revenues", True, 9.0),
        ("imo_TotalRevenuesAndOtherIncome", "Total revenues and other income", False, 37.59))])
    items = {}
    resolve_sub_line_items("income", items, df=df, target_col=COL)
    assert (items["revenue"].value, items["revenue"].source_concept) == (37.59, "imo_TotalRevenuesAndOtherIncome")


@pytest.mark.parametrize(("equity", "expected", "is_derived"), [
    (94.573e9, 5.427e9, True),  # BLK: the line alone is only the first of its two parts
    (94.000e9, 2.636e9, False),  # parts that do not explain the gap are left alone
])
def test_redeemable_equity_is_added_up_only_when_the_sheet_then_balances(equity, expected, is_derived):
    tag = "us-gaap_TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests"
    df = pd.DataFrame([{"concept": tag, "dimension": axis is not None, "dimension_axis": axis, "dimension_member": member, COL: v}
                       for axis, member, v in ((None, None, 2.636e9), ("entity", "CIPs", 2.636e9), ("class", "Subco", 2.791e9))])
    items = {key: FinancialCellDTO(value=v, source_type="reported") for key, v in
             (("total_assets", 170e9), ("total_liabilities", 70e9), ("total_equity", equity))}
    resolve_sub_line_items("balance_sheet", items, df=df, target_col=COL)
    assert (items["redeemable_equity"].value, items["redeemable_equity"].is_derived) == (expected, is_derived)


@pytest.mark.parametrize(("annual_reports", "loads_older"), [(5, False), (2, True)])
def test_only_recent_pages_of_the_filing_list_are_read(monkeypatch, annual_reports, loads_older):
    from edgar import httprequests

    pages = [{"name": "new.json", "filingTo": "2099-01-01"}, {"name": "old.json", "filingTo": "2001-01-01"}]
    read, listed = [], []
    monkeypatch.setattr(httprequests, "download_json", lambda url: read.append(url.rsplit("/", 1)[1]))
    data = SimpleNamespace(_files=pages, filings="first page", _loaded_all_filings=False)

    def get_filings(form):
        listed.append([p["name"] for p in data._files])
        count = annual_reports if form[0] == "10-K" else 0
        return [SimpleNamespace(form="10-K") for _ in range(count)]

    monkeypatch.setattr("edgar.Company", lambda ticker: SimpleNamespace(data=data, get_filings=get_filings))
    monkeypatch.setattr(EdgarSubclient, "init_identity", lambda self: True)
    annual, _, _ = EdgarSubclient().get_company_filings("JPM")
    assert (len(annual), read, listed[0]) == (annual_reports, ["new.json"], ["new.json"])
    assert (listed[1] == ["new.json", "old.json"]) is loads_older


def test_filing_list_is_read_as_before_when_the_library_changes():
    from tools.market.financials.adapters.edgar_subclient import list_recent_filings_only

    assert list_recent_filings_only(SimpleNamespace()) is None
