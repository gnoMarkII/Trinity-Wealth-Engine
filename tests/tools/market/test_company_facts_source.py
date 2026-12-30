"""Raw Yahoo fields to company facts, and what the stock analysis does with a wrong share count."""
from datetime import date
from decimal import Decimal as D

import pandas as pd
import pytest

from core.equity_analytics.company_facts import CompanyFacts, Money
from tests.tools.market.test_equity_quant_currency import _INFO, _run, patched  # noqa: F401
from tools.market import company_facts_source as source
from tools.market.company_data import yahoo_source
from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag
from tools.market.equity_report_formatter import build_data_quality_flag_labels
from tools.market.peer_valuation import fetch_peer_metrics


def test_every_share_class_is_counted_and_value_carries_its_currency():
    facts = source.read_company_facts({
        "currency": "USD", "financialCurrency": "EUR", "sharesOutstanding": 100, "impliedSharesOutstanding": 210, "marketCap": 1050,
    })
    assert facts == CompanyFacts("USD", "EUR", D(210), Money(D(1050), "USD"))


def test_debt_cash_and_ratios_are_read_with_their_sign():
    facts = source.read_company_facts({
        "totalDebt": 0, "totalCash": 7, "ebitda": -3, "trailingEps": -1.5, "forwardEps": 2, "bookValue": -4, "trailingPE": "Infinity",
        "forwardPE": 12.5, "priceToBook": 3, "debtToEquity": 150.0,
    })
    assert (facts.total_debt, facts.cash, facts.ebitda) == (0, 7, -3)
    assert (facts.trailing_eps, facts.forward_eps, facts.book_value_per_share) == (D("-1.5"), 2, -4)
    assert (facts.trailing_pe, facts.forward_pe, facts.price_to_book, facts.debt_to_equity_pct) == (None, D("12.5"), 3, 150)
    assert source.read_company_facts({"peRatio": 9, "epsTrailingTwelveMonths": 3}).trailing_eps == 3


@pytest.mark.parametrize("currency, accounts, rate, paid, per_share, yield_at_40", [
    ("USD", "USD", 2.2, 2.0, "2.2", "0.05"),  # the yield of the last four quarters
    ("USD", None, None, 2.0, "2.0", "0.05"),
    ("USD", "JPY", 0.8, 300.0, "0.8", "0.02"),  # 300 yen are not 300 dollars
    ("USD", "JPY", None, 300.0, None, None),
    ("USD", "JPY", None, 0.0, "0.0", "0"),
])
def test_a_dividend_is_in_the_currency_of_the_price(currency, accounts, rate, paid, per_share, yield_at_40):
    facts = source.read_company_facts({
        "currency": currency, "financialCurrency": accounts, "dividendRate": rate,
        "trailingAnnualDividendRate": paid, "trailingAnnualDividendYield": paid / 40,
    })
    assert facts.dividend_per_share == (D(per_share) if per_share else None)
    assert facts.dividend_yield_at(D(40)) == (D(yield_at_40) if yield_at_40 else None)


@pytest.mark.parametrize("bad", [None, 0, -5, "n/a", float("nan"), float("inf"), True])
def test_a_figure_that_is_not_one_is_missing_not_zero(bad):
    facts = source.read_company_facts({"impliedSharesOutstanding": bad, "marketCap": bad}, "THB")
    assert (facts.whole_company_shares, facts.market_value) == (None, None)


def test_stock_page_and_peers_read_yahoo_once(monkeypatch):
    calls = []
    monkeypatch.setattr(yahoo_source, "read_info", lambda s: calls.append(s) or {"quoteType": "EQUITY", "maxAge": 1, "trailingPE": 20.0, "enterpriseToEbitda": 10.0})
    source.get_company_info("AAPL")
    fetch_peer_metrics("Technology", "ZZZZ")
    assert calls.count("AAPL") == 1 and len(calls) > 1


def _with_accounts(patched, *, count, balance_sheet, **changed):  # noqa: F811
    """One company in one currency: 1,000 million profit, 10 a share, so really 100 million shares."""
    from tools.market.equity_analysis import inputs

    million = 1_000_000
    result = inputs.get_financial_autopsy(None)
    year = result.snapshot.periods[0].model_copy(update={
        "shares_outstanding": balance_sheet * million, "net_income": 1000 * million, "total_revenue": 5000 * million,
        "operating_income": 1300 * million, "free_cash_flow": 900 * million, "total_debt": 500 * million,
        "interest_expense": 20 * million, "tax_expense": 260 * million, "income_before_tax": 1260 * million,
        "stockholders_equity": 4000 * million,
    })
    ttm = result.snapshot.ttm_period.model_copy(update={
        "net_income": 1000 * million, "total_revenue": 5000 * million, "operating_income": 1300 * million,
        "free_cash_flow": 900 * million, "operating_cash_flow": 1100 * million,
    })
    snapshot = result.snapshot.model_copy(update={"periods": [year], "ttm_period": ttm})
    patched.setattr(inputs, "get_financial_autopsy", lambda *a, **k: result.model_copy(update={"snapshot": snapshot}))
    info = {
        **_INFO, "financialCurrency": "USD", "sharesOutstanding": count * million, "marketCap": 355.06 * count * million,
        "netIncomeToCommon": 1000 * million, "trailingEps": 10.0, "totalRevenue": 5000 * million, "ebitda": 1500 * million,
        "freeCashflow": 900 * million, "operatingCashflow": 1100 * million, "totalDebt": 500 * million, "totalCash": 700 * million,
        **changed,
    }
    patched.setattr(yahoo_source, "read_info", lambda *a, **k: dict(info))


def test_wrong_share_count_gives_no_company_value_and_no_verdict(patched):  # noqa: F811
    _with_accounts(patched, count=48, balance_sheet=100)
    d = _run()
    market = d["atomic_market_snapshot"]
    assert (market["shares_outstanding"], market["market_cap"], market["market_cap_str"], d["fcf_yield_pct"]) == (None,) * 4
    assert market["analysis_price"] == 355.06
    assert d["dcf_result"] is None
    fair = d["reverse_dcf_result"]
    assert (fair["status"], fair["valuation_verdict"], fair["exclusion_reason"]) == ("unavailable", "unavailable", "share_count_conflict")
    assert (fair["is_actionable"], d["deterministic_scorecard"]["valuation_margin_score"]) == (False, None)
    assert "จำนวนหุ้น" in fair["actionability_reason"]
    assert "BUY" not in d["deterministic_scorecard"]["action_stance"]
    flags = d["data_quality_flags"]
    assert {"share_count_conflict:market_data", "share_count_conflict:dcf", "share_count_conflict:reverse_dcf"} <= set(flags)
    assert not any(f.startswith("currency_basis_unusable") for f in flags)


def test_right_share_count_is_valued_without_a_warning(patched):  # noqa: F811
    _with_accounts(patched, count=100, balance_sheet=100)
    d = _run()
    assert d["atomic_market_snapshot"]["market_cap"] == pytest.approx(355.06 * 100_000_000)
    assert d["reverse_dcf_result"]["status"] != "unavailable"
    assert not any(f.startswith("share_count") for f in d["data_quality_flags"])


def test_ratios_are_worked_out_here_not_taken_from_yahoo(patched):  # noqa: F811
    _with_accounts(patched, count=100, balance_sheet=100, enterpriseToEbitda=-2.0, totalDebt=2_000_000_000)
    d = _run()
    # (35,506 + 2,000 - 700) / 1,500 million, with the 2,000 of debt that includes leases and not the table's 500
    assert (d["ev_ebitda"], d["net_debt_ebitda"], d["pe_ratio"]) == (24.54, 0.87, _INFO["trailingPE"])


def test_more_cash_than_the_price_is_not_cheap(patched):  # noqa: F811
    _with_accounts(patched, count=100, balance_sheet=100, enterpriseToEbitda=-2.0, totalCash=50_000_000_000)
    assert _run()["ev_ebitda"] is None


def test_an_insurers_cash_is_not_taken_off_its_price(patched):  # noqa: F811
    _with_accounts(patched, count=100, balance_sheet=100, sector="Financial Services", industry="Insurance - Diversified")
    assert _run()["ev_ebitda"] is None


def test_book_value_of_another_share_class_does_not_become_a_target_price(patched):  # noqa: F811
    _with_accounts(
        patched, count=100, balance_sheet=100, sector="Financial Services", industry="Insurance - Diversified",
        bookValue=60_000.0, priceToBook=0.0059, returnOnEquity=0.12,
    )
    d = _run()
    assert d["pb_ratio"] == 8.88  # 355.06 over 4,000 / 100
    assert d["reverse_dcf_result"]["alternative_target_price_12m"] < 500
    assert "book_value_from_accounts:market_data" in d["data_quality_flags"]


def test_negative_book_value_gives_no_ratio(patched):  # noqa: F811
    _with_accounts(patched, count=100, balance_sheet=100, bookValue=-0.5, priceToBook=-710.0)
    assert _run()["pb_ratio"] is None


def test_warnings_have_thai_words_and_only_a_wrong_count_is_a_problem():
    flags = [f"share_count_{s}:market_data" for s in ("conflict", "partly_confirmed", "unchecked")]
    labels = build_data_quality_flag_labels([*flags, "share_count_conflict:dcf", "share_count_conflict:reverse_dcf", "book_value_from_accounts:market_data"])
    assert len(labels) == 6 and all("หุ้น" in str(label) for label in labels.values())
    assert [categorize_equity_flag(f) for f in flags] == [EquityFlagCategory.ISSUE, EquityFlagCategory.INFO, EquityFlagCategory.DATA_GAP]


def _income(**lines):
    """One value a period, newest first."""
    table = pd.DataFrame(lines, dtype=float).T
    table.columns = [pd.Timestamp(f"{2025 - i}-12-31") for i in range(table.shape[1])]
    return table


def _totals(**lines):
    totals = source.with_total_revenue(_income(**{name.replace("_", " "): values for name, values in lines.items()})).loc["Total Revenue"]
    return [None if pd.isna(value) else value for value in totals]


def test_revenue_is_the_total_and_not_the_operating_revenue():
    assert _totals(Operating_Revenue=[130, 110], Gross_Profit=[80, 70], Cost_Of_Revenue=[20, 15]) == [100, 85]
    assert _totals(Total_Revenue=[99, None], Gross_Profit=[80, 70], Cost_Of_Revenue=[20, 15]) == [99, 85]


def test_a_company_without_a_cost_of_revenue_has_all_costs_in_its_expenses():
    assert _totals(Operating_Revenue=[90, 85], Operating_Income=[20, 15], Operating_Expense=[80, 75]) == [100, 90]


def test_a_bank_has_only_its_operating_revenue():
    assert _totals(Operating_Revenue=[90, 85], Net_Income=[20, 15]) == [90, 85]


@pytest.mark.parametrize("operating, oldest", [([100, 70], 70), ([130, 70], None)])
def test_a_period_with_less_detail_is_not_mixed_with_another_kind_of_revenue(operating, oldest):
    totals = _totals(Operating_Revenue=operating, Gross_Profit=[80, None], Cost_Of_Revenue=[20, None],
                     Operating_Income=[30, 20], Operating_Expense=[50, 40])
    assert totals == [100, oldest]


def test_the_table_that_was_handed_in_is_left_alone():
    table = _income(**{"Gross Profit": [80], "Cost Of Revenue": [20]})
    source.with_total_revenue(table)
    assert "Total Revenue" not in table.index
    assert source.with_total_revenue(None) is None
    assert source.with_total_revenue(pd.DataFrame()).empty


def _operating(**lines):
    table = source.with_operating_income_as_filed(_income(**{name.replace("_", " "): values for name, values in lines.items()}))
    return [None if pd.isna(value) else value for value in table.loc["Operating Income"]], table


def test_operating_income_is_the_filed_one_and_the_other_is_kept():
    values, table = _operating(Operating_Income=[30, 20], Total_Operating_Income_As_Reported=[28, 20])
    assert values == [28, 20]
    assert list(table.loc[source.OPERATING_INCOME_BEFORE_SPECIAL]) == [30, 20]


@pytest.mark.parametrize("filed", [[None, None], [28, None]])
def test_a_filed_operating_income_for_some_periods_only_is_not_mixed_in(filed):
    values, table = _operating(Operating_Income=[30, 20], Total_Operating_Income_As_Reported=filed)
    assert values == [30, 20]
    assert source.OPERATING_INCOME_BEFORE_SPECIAL not in table.index


def test_a_table_without_a_filed_operating_income_is_left_alone():
    table = _income(**{"Operating Income": [30]})
    assert source.with_operating_income_as_filed(table) is table
    assert source.with_operating_income_as_filed(None) is None


def _depreciation(depreciation, amortization, goodwill, in_income=None):
    both = [depreciation + amortization]
    cash = _income(**{"Depreciation And Amortization": both, "Depreciation": [depreciation], "Amortization Of Intangibles": [amortization]})
    income = _income(**({"Depreciation And Amortization In Income Statement": [in_income]} if in_income else {"Net Income": [1]}))
    out = source.without_content_amortization(cash, income, _income(**{"Goodwill": [goodwill]}))
    left = out.loc["Amortization Of Intangibles"].iloc[0]
    return out.loc["Depreciation And Amortization"].iloc[0], None if pd.isna(left) else left


def test_the_cost_of_films_is_not_depreciation():
    assert _depreciation(3, 160, goodwill=None) == (3, None)  # nothing was bought
    assert _depreciation(50, 110, goodwill=250, in_income=50) == (50, None)  # the depreciation is all it reports


def test_amortization_of_what_was_bought_stays():
    assert _depreciation(4, 86, goodwill=2100) == (90, 86)
    assert _depreciation(50, 110, goodwill=250, in_income=160) == (160, 110)
    assert _depreciation(100, 6, goodwill=None) == (106, 6)  # software, next to buildings


def _debt(year_end=50.0, now=130, in_table=65, quarter="2026-09-30", newest=date(2026, 9, 26)):
    table = pd.DataFrame({pd.Timestamp(quarter): [float(in_table)]}, index=["Total Debt"])
    return source.debt_with_leases(year_end, CompanyFacts(total_debt=D(now), latest_quarter=newest), table)


def test_leases_missing_from_the_table_are_added_in_the_same_proportion():
    assert _debt() == 100
    assert _debt(now=65) == 50
    assert _debt(now=60) == 50  # never less than the table


def test_another_quarter_says_nothing_about_leases():
    assert _debt(newest=date(2026, 12, 26)) == 50
    assert _debt(newest=None) == 50
    assert _debt(year_end=None) is None
    assert source.debt_with_leases(50.0, CompanyFacts(total_debt=D(130), latest_quarter=date(2026, 9, 26)), None) == 50
