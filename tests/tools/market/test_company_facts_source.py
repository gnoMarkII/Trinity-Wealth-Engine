"""Raw Yahoo fields to company facts, and what the stock analysis does with a wrong share count."""
from datetime import date
import json
from decimal import Decimal as D

import pandas as pd
import pytest

from core.company_data.four_quarters import AccountsPeriod
from core.equity_analytics.bank_value import UNKNOWN_COUNTRY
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
    labels = build_data_quality_flag_labels([*flags, "share_count_conflict:dcf", "share_count_conflict:reverse_dcf",
                                             "book_value_from_accounts:market_data", "book_value_from_newest_accounts:market_data",
                                             "lender_roe_from_quote:market_data"])
    assert len(labels) == 8 and all("หุ้น" in str(label) for label in labels.values())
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


def _sheet(day, **lines):
    return pd.DataFrame({pd.Timestamp(day): {name.replace("_", " "): value for name, value in lines.items()}}, dtype=float)


def test_common_equity_is_of_the_newest_balance_sheet():
    quarter = _sheet("2026-09-30", Common_Stock_Equity=900, Other_Equity_Interest=100)
    year = _sheet("2025-12-31", Common_Stock_Equity=800, Other_Equity_Interest=100)
    coupons = _sheet("2025-12-31", Otherunder_Preferred_Stock_Dividend=7)


    def read(*tables):
        found = source.read_common_equity(*tables, "GBP")
        return found.amount, found.day

    newest, year_end = date(2026, 9, 30), date(2025, 12, 31)
    assert read(quarter, year, coupons, {}) == (800, newest)
    assert read(quarter, year, None, {}) == (900, newest)
    assert read(None, year, coupons, None) == (700, year_end)
    # The quarter is in another currency than the accounts that the exchange rate is for
    assert read(quarter, year, coupons, {"2026-09-30": "USD", "2025-12-31": "GBP"}) == (700, year_end)
    assert read(_sheet("2026-09-30", Total_Assets=5), None, None, {}) == (None, None)


def test_returns_are_those_of_the_common_holders():
    def table(line, amounts, *, others=None):
        lines = {line: amounts}
        if others:
            lines["Other Equity Interest"] = [200] * len(amounts)
        frame = pd.DataFrame(lines, dtype=float).T
        frame.columns = [pd.Timestamp(f"{2025 - i}-12-31") for i in range(len(amounts))]
        return frame

    sheets = table("Common Stock Equity", [1300, 1200, 1100, 1000], others=True)
    income = pd.concat([table("Net Income", [120, 110, 100, 90]), table("Otherunder Preferred Stock Dividend", [15, 15, 15, 15])])
    quarters = pd.concat([_sheet("2026-09-30", Common_Stock_Equity=1400), _sheet("2025-09-30", Common_Stock_Equity=1200)], axis=1)
    trailing = AccountsPeriod(date(2026, 9, 30), {"net_income": D(145), "operating_cash_flow": None})
    found = source.read_common_equity(quarters, sheets, income, {}, "GBP", trailing)
    assert found.return_pct == 10  # 145 - 15 on (1,400 + 1,200) / 2
    assert found.average_return_pct == pytest.approx((D(105) / 1050 + D(95) / 950 + D(85) / 850) / 3 * 100)
    # A year whose opening balance is not there has no return, and two years are no average of three
    assert source.read_common_equity(quarters, sheets.iloc[:, :3], income, {}, "GBP", None) == source.CommonEquity(
        found.amount, found.day, None, None,
    )


@pytest.mark.parametrize("is_apart, expected", [(True, 9), (False, 10)])
def test_the_dividend_of_preferred_stock_is_taken_out_where_its_equity_is(is_apart, expected):
    days = ["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"]
    apart = {"Preferred_Stock_Equity": 200} if is_apart else {}
    sheets = pd.concat([_sheet(day, Common_Stock_Equity=1000, **apart) for day in days], axis=1)
    income = pd.concat([_sheet(day, Net_Income=100, Preferred_Stock_Dividends=10) for day in days[:3]], axis=1)
    found = source.read_common_equity(None, sheets, income, {}, "USD", AccountsPeriod(date(2025, 12, 31), {"net_income": D(100)}))
    assert (found.return_pct, found.average_return_pct) == (expected, expected)


def _lender(patched, *, own_return, sector="Financial Services", **changed):  # noqa: F811
    from tools.market.equity_analysis import inputs

    _with_accounts(patched, count=100, balance_sheet=100, sector=sector, industry="Insurance - Reinsurance",
                   bookValue=40.0, priceToBook=8.88, returnOnEquity=0.25, **changed)
    result = inputs.get_financial_autopsy(None)
    snapshot = result.snapshot.model_copy(update={"common_return_pct": own_return})
    patched.setattr(inputs, "get_financial_autopsy", lambda *a, **k: result.model_copy(update={"snapshot": snapshot}))
    return _run()


def test_a_lender_is_valued_by_what_its_own_holders_earn(patched):  # noqa: F811
    """Yahoo's 25 % counts the profit of outside owners."""
    d = _lender(patched, own_return=12.0)
    # Cost 4.20 + 1.13 * 4.60 = 9.40 %, growth 2.5 %
    assert d["reverse_dcf_result"]["alternative_intrinsic_value"] == pytest.approx(40 * (12 - 2.5) / (9.40 - 2.5), abs=0.2)
    assert "lender_roe_from_quote:market_data" not in d["data_quality_flags"]


@pytest.mark.parametrize("currency", ["USD", None])
def test_a_lender_in_the_us_carries_no_risk_of_a_country(patched, currency):  # noqa: F811
    d = _lender(patched, own_return=12.0, financialCurrency=currency)
    basis = d["reverse_dcf_result"]["bank_value_basis"]
    assert (basis["country_risk_premium_pct"], basis["reported_roe_pct"], basis["used_roe_pct"]) == (0, 12, 12)
    assert not any("country_risk" in flag for flag in d["data_quality_flags"])


def test_without_accounts_a_lender_keeps_the_quoted_return_and_says_so(patched):  # noqa: F811
    d = _lender(patched, own_return=None)
    assert d["reverse_dcf_result"]["alternative_intrinsic_value"] == pytest.approx(40 * (25 - 2.5) / (9.40 - 2.5), abs=0.6)
    assert "lender_roe_from_quote:market_data" in d["data_quality_flags"]


def test_other_companies_keep_the_quoted_return(patched):  # noqa: F811
    as_quoted, with_own = (_lender(patched, own_return=own, sector="Technology") for own in (None, 12.0))
    assert as_quoted["quality_score"] == with_own["quality_score"]
    assert not any("lender_roe" in flag for d in (as_quoted, with_own) for flag in d["data_quality_flags"])


def _bank_abroad(patched, *, common_equity, currency="GBP", **changed):  # noqa: F811
    """A price in dollars and accounts in another currency at 1.25 dollars; 100 million shares."""
    from tools.market import fundamentals_currency
    from tools.market.equity_analysis import inputs
    from tools.market.fx_quote import FxQuote

    _with_accounts(patched, count=100, balance_sheet=100, sector="Financial Services", industry="Banks - Diversified",
                   financialCurrency=currency, bookValue=99_999.0, priceToBook=0.0036, returnOnEquity=0.12, **changed)
    result = inputs.get_financial_autopsy(None)
    snapshot = result.snapshot.model_copy(update={"statement_currency": currency, "common_equity": common_equity})
    patched.setattr(inputs, "get_financial_autopsy", lambda *a, **k: result.model_copy(update={"snapshot": snapshot}))
    patched.setattr(fundamentals_currency, "fetch_fx_close", lambda a, b: FxQuote(a, b, D("1.25"), "2026-12-18", f"{a}{b}=X"))


def test_a_bank_with_accounts_in_another_currency_gets_its_book_value_from_them(patched):  # noqa: F811
    _bank_abroad(patched, common_equity=20_000_000_000)
    d = _run()
    assert d["pb_ratio"] == 1.42  # 355.06 over 20,000 million pounds * 1.25 / 100 million
    assert "book_value_from_newest_accounts:market_data" in d["data_quality_flags"]
    fair = d["reverse_dcf_result"]
    # 12 % in pounds are 11.92 % in dollars. Cost: 4.20 + 1.13 * 4.60 + 0.78 = 10.18 %, growth 2.5 %
    assert fair["alternative_intrinsic_value"] == pytest.approx(250 * (11.92 - 2.5) / (10.18 - 2.5), abs=0.5)
    assert fair["alternative_upside_12m_pct"] < 0
    assert (fair["alternative_valuation_model"], fair["alternative_withheld_reason"]) == ("justified_pbv", None)


def test_a_bank_of_an_unknown_country_says_so(patched):  # noqa: F811
    _bank_abroad(patched, common_equity=20_000_000_000, currency="TRY")
    d = _run()
    assert d["pb_ratio"] == 1.42
    fair = d["reverse_dcf_result"]
    assert (fair["alternative_intrinsic_value"], fair["alternative_withheld_reason"]) == (None, UNKNOWN_COUNTRY)


@pytest.mark.parametrize("industry, is_valued", [("Banks - Regional", True), ("Credit Services", False)])
def test_of_the_thai_lenders_only_banks_are_valued(patched, industry, is_valued):  # noqa: F811
    from tools.market.equity_analysis import inputs
    from tools.market.equity_quant_tool import compute_equity_quant_signals

    _with_accounts(patched, count=100, balance_sheet=100, sector="Financial Services", industry=industry, currency="THB",
                   financialCurrency="THB", bookValue=400.0, priceToBook=0.89, returnOnEquity=0.09)
    result = inputs.get_financial_autopsy(None)
    snapshot = result.snapshot.model_copy(update={"statement_currency": "THB", "common_equity": 38_000_000_000})
    patched.setattr(inputs, "get_financial_autopsy", lambda *a, **k: result.model_copy(update={"snapshot": snapshot}))
    d = json.loads(compute_equity_quant_signals.invoke({"ticker": "TSM", "market": "TH"}))
    value = d["reverse_dcf_result"]["alternative_intrinsic_value"]
    if is_valued:
        # 9 % on 380 baht. Cost 2.75 + 1.13 * 4.60 + 2.07 = 10.02 %, growth 2.5 %
        assert value == pytest.approx(380 * (9 - 2.5) / (10.02 - 2.5), abs=1)
        assert "hardcoded_th_risk_free:dcf" in d["data_quality_flags"]
    else:
        assert value is None and "th_alt_valuation_disabled:dcf" in d["data_quality_flags"]


@pytest.mark.parametrize("common_equity, changed", [
    (None, {}),
    (-5_000_000_000, {}),
    (20_000_000_000, {"sector": "Technology", "industry": "Semiconductors"}),
])
def test_no_book_value_is_made_up(patched, common_equity, changed):  # noqa: F811
    _bank_abroad(patched, common_equity=common_equity)
    if changed:
        info = {**yahoo_source.read_info("TSM"), **changed}
        patched.setattr(yahoo_source, "read_info", lambda *a, **k: dict(info))
    d = _run()
    assert d["pb_ratio"] is None
    assert not any(flag.startswith("book_value") for flag in d["data_quality_flags"])
