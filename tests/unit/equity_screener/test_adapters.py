"""Screener adapters against recorded-shape answers; nothing here reaches the network."""
from datetime import date, timedelta
from decimal import Decimal
import json

import pandas as pd
import pytest

from application.equity.screener_ports import ScreenerDataError
from tools.market.adapters import sec_frames_adapter as sec
from tools.market.adapters.screener_snapshot_store import FileScreenerSnapshotStore
from tools.market.adapters.yahoo_screener_adapter import (
    PAGE_SIZE,
    YahooAnnualAccountsAdapter,
    YahooDividendAdapter,
    YahooExchangeRateAdapter,
    YahooScreenerAdapter,
)
from tools.market.fx_quote import FxQuote

TODAY = date(2026, 12, 22)


def quote(symbol, **changes):
    return {"symbol": symbol, "longName": symbol, "regularMarketPrice": 10.5, "marketCap": 5e9, "earningsTimestamp": 1, **changes}


def answer(symbols, total=None):
    return {"total": len(symbols) if total is None else total, "quotes": [quote(s) for s in symbols]}


def conditions(query):
    return json.dumps(query.to_dict())


def test_yahoo_labels_listings_and_keeps_provider_order():
    calls = []

    def screen(query, **kwargs):
        text = conditions(query)
        calls.append((text, kwargs))
        if "REIT" in text:
            return answer(["PLD"])
        if '"Asset Management"' in text:
            return answer(["BLK"])
        if '"Real Estate"' in text:
            return answer(["PLD"])
        if '"Financial Services"' in text:
            return answer(["BLK"])
        if '"sector"' in text:
            return answer([])
        return answer(["BLK", "PLD"])

    data = YahooScreenerAdapter(screen, today=lambda: TODAY).fetch_market_data()
    found = {m.symbol: m for m in data.members}
    assert found["PLD"].is_reit and not found["PLD"].is_asset_manager
    assert found["BLK"].is_asset_manager and found["BLK"].sector == "Financial Services"
    assert found["BLK"].price == Decimal("10.5")
    assert data.factor_order["pe"] == ["BLK", "PLD"]
    ascending = {k["sortField"]: k["sortAsc"] for _, k in calls}
    assert ascending["peratio.lasttwelvemonths"] is True
    assert ascending["totalrevenues1yrgrowth.lasttwelvemonths"] is False


def test_yahoo_reads_every_page_and_retries():
    symbols = [f"S{i}" for i in range(PAGE_SIZE + 10)]
    failures = [RuntimeError("HTTP Error 500")]

    def screen(query, size, offset, **_):
        if failures:
            raise failures.pop()
        return answer(symbols[offset : offset + size], len(symbols))

    data = YahooScreenerAdapter(screen, pause=0).fetch_market_data()
    assert data.factor_order["pe"] == symbols


def test_yahoo_refuses_partial_or_failed_answers():
    with pytest.raises(ScreenerDataError, match="1 of 10"):
        YahooScreenerAdapter(lambda *a, **k: answer(["A"], 10), pause=0).fetch_market_data()

    def broken(*_, **__):
        raise RuntimeError("down")

    with pytest.raises(ScreenerDataError):
        YahooScreenerAdapter(broken, pause=0).fetch_market_data()


class FakeTicker:
    def __init__(self):
        column = pd.Timestamp("2025-12-31")
        self.income_stmt = pd.DataFrame({column: {"Operating Revenue": 500.0, "Net Income": 80.0, "Operating Income": 100.0}})
        self.balance_sheet = pd.DataFrame({column: {"Total Assets": 1000.0, "Stockholders Equity": float("nan")}})
        self.cashflow = pd.DataFrame({column: {"Capital Expenditure": -20.0, "Operating Cash Flow": 120.0}})


def in_twd(_symbol):
    return {"2025-12-31": "TWD"}


def test_yahoo_accounts_are_read_once_a_month(tmp_path):
    asked = []
    adapter = YahooAnnualAccountsAdapter(tmp_path / "y.json", lambda s: asked.append(s) or FakeTicker(), in_twd)
    row = adapter.fetch_histories(["TSM"], TODAY)["TSM"].rows[0]
    assert (row.revenue, row.capex, row.equity) == (Decimal("500.0"), Decimal("20.0"), None)
    adapter.fetch_histories(["TSM"], date(2027, 1, 20))
    assert asked == ["TSM"]
    adapter.fetch_histories(["TSM"], date(2027, 1, 21))
    assert asked == ["TSM", "TSM"]


def test_old_accounts_are_renewed_a_part_at_a_time_and_used_meanwhile(tmp_path):
    """All were first read on one day, so all grow old on one day, more than Yahoo answers in a row."""
    asked = []
    adapter = YahooAnnualAccountsAdapter(tmp_path / "y.json", lambda s: asked.append(s) or FakeTicker(), in_twd)
    adapter.MAX_RENEWED = 2
    adapter.fetch_histories(["A", "B", "C"], TODAY)
    asked.clear()
    later = TODAY + timedelta(days=40)
    assert set(adapter.fetch_histories(["A", "B", "C", "NEW"], later)) == {"A", "B", "C", "NEW"}
    assert sorted(asked) == ["A", "B", "NEW"]
    asked.clear()
    adapter.fetch_histories(["A", "B", "C", "NEW"], later)
    assert asked == ["C"]


def test_an_empty_answer_does_not_replace_saved_accounts(tmp_path):
    path, empty = tmp_path / "y.json", FakeTicker()
    empty.income_stmt = pd.DataFrame()
    YahooAnnualAccountsAdapter(path, lambda _: FakeTicker(), in_twd).fetch_histories(["UMC"], TODAY)
    later = YahooAnnualAccountsAdapter(path, lambda _: empty, in_twd).fetch_histories(["UMC", "NEW"], TODAY + timedelta(days=40))
    assert set(later) == {"UMC"}


def test_yahoo_accounts_failure_is_asked_again(tmp_path):
    def fail(_):
        raise RuntimeError("down")

    path = tmp_path / "y.json"
    assert YahooAnnualAccountsAdapter(path, fail, in_twd).fetch_histories(["TSM"], TODAY) == {}
    assert "TSM" in YahooAnnualAccountsAdapter(path, lambda _: FakeTicker(), in_twd).fetch_histories(["TSM"], TODAY)


def test_years_in_an_earlier_currency_are_left_out(tmp_path):
    class Switched(FakeTicker):
        def __init__(self):
            super().__init__()
            for name in ("income_stmt", "balance_sheet", "cashflow"):
                frame = getattr(self, name)
                frame[pd.Timestamp("2024-12-31")] = frame.iloc[:, 0]

    currencies = {"2025-12-31": "USD", "2024-12-31": "RUB"}
    history = YahooAnnualAccountsAdapter(tmp_path / "y.json", lambda _: Switched(), lambda _: currencies).fetch_histories(["NBIS"], TODAY)["NBIS"]
    assert history.currency == "USD"
    assert [r.fiscal_end for r in history.rows] == [date(2025, 12, 31)]


def test_accounts_saved_without_a_currency_are_read_again(tmp_path):
    path = tmp_path / "y.json"
    path.write_text(json.dumps({"TSM": {"fetched_on": "2026-12-22", "rows": [{"fiscal_end": "2025-12-31"}]}}), encoding="utf-8")
    history = YahooAnnualAccountsAdapter(path, lambda _: FakeTicker(), in_twd).fetch_histories(["TSM"], TODAY)["TSM"]
    assert history.currency == "TWD"


def test_accounts_saved_with_another_kind_of_revenue_are_read_again(tmp_path):
    path, asked = tmp_path / "y.json", []
    adapter = YahooAnnualAccountsAdapter(path, lambda s: asked.append(s) or FakeTicker(), in_twd)
    adapter.fetch_histories(["TSM"], TODAY)
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["TSM"]["total_revenue"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    adapter.fetch_histories(["TSM"], TODAY)
    adapter.fetch_histories(["TSM"], TODAY)
    assert asked == ["TSM", "TSM"]


def yearly_income(*years):
    """One income statement column a year, newest first; every year has Yahoo's own adjusted profit of 900."""
    ends = [f"{2025 - i}-12-31" for i in range(len(years))]
    ticker = FakeTicker()
    ticker.income_stmt = pd.DataFrame({pd.Timestamp(e): {"Net Income": 80.0, "Operating Income": 900.0, **y} for e, y in zip(ends, years)})
    for name in ("balance_sheet", "cashflow"):
        column = getattr(ticker, name).iloc[:, 0]
        setattr(ticker, name, pd.DataFrame({pd.Timestamp(e): column for e in ends}))
    return ticker, dict.fromkeys(ends, "USD")


@pytest.mark.parametrize(("years", "profit", "adjusted"), [
    (({"Total Operating Income As Reported": 100.0, "Pretax Income": 1.0, "Interest Expense": 1.0},) * 2, [100, 100], False),
    (({"Total Operating Income As Reported": 100.0, "Pretax Income": 60.0, "Interest Expense": 5.0},
      {"Pretax Income": 50.0, "Interest Expense": 5.0}), [65, 55], False),  # never one measure for one year, another for the next
    (({"Pretax Income": 60.0}, {"Pretax Income": 50.0, "Interest Expense": 5.0}), [900, 900], True),
])
def test_yahoo_operating_profit_is_the_reported_one_when_possible(tmp_path, years, profit, adjusted):
    """Illumina's impairments and Take-Two's write-downs are left out of the line Yahoo calls operating income."""
    ticker, currencies = yearly_income(*years)
    history = YahooAnnualAccountsAdapter(tmp_path / "y.json", lambda _: ticker, lambda _: currencies).fetch_histories(["ILMN"], TODAY)["ILMN"]
    assert [r.operating_income for r in history.rows] == profit
    assert history.operating_is_adjusted is adjusted


def test_exchange_rates_are_dollars_per_unit_and_gaps_stay_gaps():
    def quote(source, target):
        assert source == "USD"
        return FxQuote("USD", "IDR", Decimal(16000), "2026-12-22", "USDIDR=X") if target == "IDR" else None

    assert YahooExchangeRateAdapter(quote).fetch_usd_rates(["IDR", "KZT"]) == {"IDR": Decimal(1) / 16000}


def test_payments_are_read_daily_and_the_last_good_answer_stands_in(tmp_path):
    asked, answers = [], {"KO": [["2026-12-01", "0.53"]], "PEP": [["2026-12-04", "1.4"]]}

    def read(symbol):
        asked.append(symbol)
        if answers[symbol] is None:
            raise RuntimeError("down")
        return answers[symbol]

    adapter = YahooDividendAdapter(tmp_path / "d.json", read)
    first = adapter.fetch_payments(["KO", "PEP"], TODAY)
    assert first["KO"].payments[0].amount == Decimal("0.53") and first["KO"].fetched_on == TODAY
    adapter.fetch_payments(["KO", "PEP"], TODAY)
    assert sorted(asked) == ["KO", "PEP"]
    answers.update(KO=None, PEP=[])  # an error, and an empty answer for a company that pays
    assert adapter.fetch_payments(["KO", "PEP"], TODAY + timedelta(days=90)) == first
    assert adapter.fetch_payments(["KO", "PEP"], TODAY + timedelta(days=91)) == {}


def test_payments_stop_being_asked_when_yahoo_is_down(tmp_path):
    asked = []

    def down(symbol):
        asked.append(symbol)
        raise RuntimeError("down")

    assert YahooDividendAdapter(tmp_path / "d.json", down).fetch_payments([f"S{i}" for i in range(500)], TODAY) == {}
    assert len(asked) < 40


def test_first_trading_day_may_be_before_1970():
    old, new = quote("KO", firstTradeDateMilliseconds=-252322200000), quote("MDA", firstTradeDateMilliseconds=1773322200000)
    adapter = YahooScreenerAdapter(today=lambda: TODAY)
    assert adapter._member(old, "X", False, False).first_trade == date(1962, 1, 2)
    assert adapter._member(new, "X", False, False).first_trade == date(2026, 3, 12)
    assert adapter._member(quote("A"), "X", False, False).first_trade is None


def d(text):
    return date.fromisoformat(text)


def facts(**tags):
    return {tag: {1: {d(end): Decimal(value) for end, value in values.items()}} for tag, values in tags.items()}


def test_sec_history_matches_balances_to_the_fiscal_year_end():
    history = sec.build_history(
        facts(
            NetIncomeLoss={"2025-08-28": 50, "2026-09-03": 80},
            Assets={"2025-08-28": 900, "2025-12-31": 1, "2026-09-03": 1000},
            Revenues={"2026-09-03": 400},
            CostOfRevenue={"2026-09-03": 150},
        ),
        1,
    )
    assert [(r.fiscal_end, r.assets, r.gross_profit) for r in history.rows] == [
        (d("2025-08-28"), 900, None),
        (d("2026-09-03"), 1000, 250),
    ]


def test_sec_history_does_not_mix_two_revenue_tags():
    history = sec.build_history(
        facts(
            NetIncomeLoss={"2024-12-31": 1, "2025-12-31": 1},
            Assets={"2024-12-31": 10, "2025-12-31": 10},
            Revenues={"2025-12-31": 189},
            RevenueFromContractWithCustomerExcludingAssessedTax={"2024-12-31": 180, "2025-12-31": 184},
        ),
        1,
    )
    assert [r.revenue for r in history.rows] == [180, 184]


THREE_YEARS = ("2023-12-31", "2024-12-31", "2025-12-31")


def yearly(*values):
    return {end: v for end, v in zip(THREE_YEARS, values) if v is not None}


PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"


def test_sec_net_income_in_the_wrong_unit_is_replaced_from_the_accounts():
    # Applied Industrial, fiscal 2025: the proxy statement gave 392,988 for 392,988 thousand.
    company = dict(NetIncomeLoss=yearly(346739, 385762, 392988), Assets=yearly(2.7e9, 2.9e9, 3.2e9))
    rebuilt = sec.build_history(
        facts(**company, **{PRETAX: yearly(450e6, 495e6, 501e6)}, IncomeTaxExpenseBenefit=yearly(103e6, 109e6, 108e6)), 1
    )
    assert [r.net_income for r in rebuilt.rows] == [347_000_000, 386_000_000, 393_000_000]
    # Nothing to rebuild it from, and far too small for a company of this size.
    company["NetIncomeLoss"] = yearly(347, 386, 393)
    assert sec.build_history(facts(**company), 1) is None


def test_sec_loss_shown_without_its_minus_sign_is_corrected():
    # Kymera: the proxy statement gave the 2025 loss of 311.4 million as a positive number.
    kymera = facts(
        NetIncomeLoss=yearly(147, 224, 311), Assets=yearly(500, 900, 1000),
        ProfitLoss=yearly(-147, -224, -311),
    )
    assert [r.net_income for r in sec.build_history(kymera, 1).rows] == [-147, -224, -311]


def test_sec_profit_kept_by_a_sold_business_is_not_a_sign_error():
    # Advance Auto Parts 2023: a loss of 30 from what is left, a profit of 30 for the whole company.
    advance = facts(
        NetIncomeLoss=yearly(30, 40, 44), Assets=yearly(1000, 1000, 1000),
        **{PRETAX: yearly(-47, 50, 50)}, IncomeTaxExpenseBenefit=yearly(-17, 10, 6),
    )
    assert [r.net_income for r in sec.build_history(advance, 1).rows] == [30, 40, 44]


def test_sec_revenue_is_not_derived_from_partial_costs():
    # Alaska Air tagged only 90 of its costs in one year.
    alaska = facts(
        NetIncomeLoss=yearly(60, 60, 60), Assets=yearly(1000, 1000, 1000), OperatingIncomeLoss=yearly(685, 70, 394),
        CostsAndExpenses=yearly(90, 9500, 10032), Revenues=yearly(6176, 9646),
    )
    assert [r.revenue for r in sec.build_history(alaska, 1).rows] == [6176, 9646, None]


def test_sec_net_income_leaves_out_minority_shareholders():
    davita = facts(
        NetIncomeLoss=yearly(957, 1251, 1079), ProfitLoss=yearly(957, 1251, 1079), Assets=yearly(16000, 17000, 17000),
        NetIncomeLossAttributableToNoncontrollingInterest=yearly(265, 315, 332),
    )
    assert [r.net_income for r in sec.build_history(davita, 1).rows] == [692, 936, 747]


def test_sec_net_income_near_the_whole_groups_profit_is_reduced_to_the_owners_share():
    # Plains GP: its pay table repeats the profit of the partnership, most of which belongs to others.
    plains = facts(
        NetIncomeLoss=yearly(1500, 1110, 1770), ProfitLoss=yearly(1425, 1070, 1686), Assets=yearly(27000, 27000, 27000),
        NetIncomeLossAttributableToNoncontrollingInterest=yearly(1227, 967, 1426),
    )
    assert [r.net_income for r in sec.build_history(plains, 1).rows] == [198, 103, 260]


def test_sec_reported_total_revenue_wins_over_larger_or_derived_figures():
    base = dict(NetIncomeLoss=yearly(60, 60, 60), Assets=yearly(1000, 1000, 1000), Revenues=yearly(909, 1751, 1475))
    # Howard Hughes: operating income holds gains that are not sales.
    hughes = facts(**base, OperatingIncomeLoss=yearly(216, 560, 332), CostsAndExpenses=yearly(723, 1306, 1157))
    # Vistra: hedges make sales to customers larger than total revenue in some years.
    vistra = facts(**base, RevenueFromContractWithCustomerExcludingAssessedTax=yearly(2000, 1500, 1500))
    for company in (hughes, vistra):
        assert [r.revenue for r in sec.build_history(company, 1).rows] == [909, 1751, 1475]


def test_sec_net_income_is_before_preferred_share_items():
    # General Motors: a preferred share deal moved the common shareholders' figure, not the profit.
    gm = facts(
        ProfitLoss=yearly(980, 990, 1000), NetIncomeLossAttributableToNoncontrollingInterest=yearly(-20, -10, 0),
        NetIncomeLossAvailableToCommonStockholdersBasic=yearly(1200, 1200, 1200), Assets=yearly(9000, 9000, 9000),
    )
    assert [r.net_income for r in sec.build_history(gm, 1).rows] == [1000, 1000, 1000]


def test_sec_figures_that_jump_like_another_company_are_refused():
    good = dict(NetIncomeLoss=yearly(500, 600, 620), Assets=yearly(17000, 18000, 19000))
    assert sec.build_history(facts(**good), 1) is not None
    assert sec.build_history(facts(**{**good, "Assets": yearly(30298, 32830, 19000)}), 1) is None
    assert sec.build_history(facts(**good, PaymentsOfDividends=yearly(4, 5000, 5000)), 1) is None


def test_sec_revenue_is_the_total_not_one_part():
    base = dict(NetIncomeLoss=yearly(60, 60, 60), Assets=yearly(1000, 1000, 1000))
    contract = dict(RevenueFromContractWithCustomerExcludingAssessedTax=yearly(287, 313, 419))
    assert [r.revenue for r in sec.build_history(facts(**base, **contract, Revenues=yearly(430, 438, 482)), 1).rows] == [430, 438, 482]
    assert [r.revenue for r in sec.build_history(facts(**base, **contract, Revenues=yearly(0, 0, 0)), 1).rows] == [287, 313, 419]
    from_costs = facts(**base, **contract, OperatingIncomeLoss=yearly(100, 100, 100), CostsAndExpenses=yearly(400, 420, 440))
    assert [r.revenue for r in sec.build_history(from_costs, 1).rows] == [500, 520, 540]


def test_sec_revenue_lines_that_disagree_are_settled_by_the_costs_or_refused():
    base = dict(NetIncomeLoss=yearly(60, 60, 60), Assets=yearly(9000, 9000, 9000))
    # Hasbro: "Revenues" also counts sales between its own units.
    hasbro = facts(
        **base, Revenues=yearly(6420, 6666, 5711), RevenueFromContractWithCustomerExcludingAssessedTax=yearly(6420, 5857, 5003),
        OperatingIncomeLoss=yearly(763, 408, 690), CostsAndExpenses=yearly(5657, 5449, 4313),
    )
    assert [r.revenue for r in sec.build_history(hasbro, 1).rows] == [6420, 5857, 5003]
    # Arcus: the line known for every year holds only a part of the income.
    arcus = dict(RevenueFromContractWithCustomerExcludingAssessedTax=yearly(38, 37, 51))
    assert sec.build_history(facts(**base, **arcus, Revenues={"2025-12-31": 258}), 1) is None
    # General Mills: here "Revenues" is the smaller part.
    assert sec.build_history(facts(**base, **arcus, Revenues={"2025-12-31": 20}), 1) is not None


def test_sec_operating_income_is_rebuilt_for_all_years_or_none():
    base = dict(
        NetIncomeLoss=yearly(60, 60, 60), Assets=yearly(1000, 1000, 1000), OperatingIncomeLoss=yearly(500),
        **{PRETAX: yearly(80, 90, 100)},
    )
    full = sec.build_history(facts(**base, InterestExpense=yearly(10, 10, 20)), 1)
    assert [r.operating_income for r in full.rows] == [90, 100, 120]
    partial = sec.build_history(facts(**base, InterestExpense=yearly(10)), 1)
    assert [r.operating_income for r in partial.rows] == [500, None, None]


def test_sec_bank_revenue_is_interest_plus_fees():
    bank = facts(
        NetIncomeLoss=yearly(60, 60, 60), Assets=yearly(1000, 1000, 1000),
        InterestIncomeExpenseNet=yearly(30, 30, 30), NoninterestIncome=yearly(10, 11, 12),
    )
    assert [r.revenue for r in sec.build_history(bank, 1).rows] == [40, 41, 42]


FEES = "RevenueFromContractWithCustomerExcludingAssessedTax"


@pytest.mark.parametrize(
    "line, expected",
    [
        ({FEES: yearly(4, 5, 6)}, [40, 41, 42]),  # only the fees are tagged as sales
        ({"Revenues": yearly(4, 5, 6)}, [40, 41, 42]),  # some even call the fees total revenue
        ({"Revenues": yearly(70, 75, 80)}, [70, 75, 80]),  # interest before its cost is counted too
        ({"Revenues": yearly(45, 35, 47)}, [45, 35, 47]),  # above in one year, below in another: its own total
        ({FEES: yearly(40, 41, 42)}, [40, 41, 42]),
    ],
)
def test_sec_bank_revenue_is_not_only_its_fees(line, expected):
    bank = facts(
        NetIncomeLoss=yearly(20, 20, 20), Assets=yearly(1000, 1000, 1000),
        InterestIncomeExpenseNet=yearly(30, 30, 30), NoninterestIncome=yearly(10, 11, 12), **line,
    )
    assert [r.revenue for r in sec.build_history(bank, 1).rows] == expected


def test_sec_fees_are_kept_when_bank_income_is_not_known_for_every_year():
    bank = facts(
        NetIncomeLoss=yearly(20, 20, 20), Assets=yearly(1000, 1000, 1000),
        InterestIncomeExpenseNet=yearly(30, 30, 30), NoninterestIncome=yearly(10, 11), **{FEES: yearly(4, 5, 6)},
    )
    assert [r.revenue for r in sec.build_history(bank, 1).rows] == [4, 5, 6]


def sec_answers(url):
    if url == sec.TICKERS_URL:
        return {"0": {"ticker": "AAA", "cik_str": 1}}
    tag, period = url.removesuffix(".json").split("/")[-3::2]
    if tag == "NetIncomeLoss":
        return {"data": [{"cik": 1, "end": f"{period[2:]}-12-31", "val": 80}]}
    if tag == "Assets" and period.endswith("Q4I"):
        return {"data": [{"cik": 1, "end": f"{period[2:6]}-12-31", "val": 1000}]}
    return None


def test_sec_fetches_finished_years_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sec, "MIN_FILERS", 1)
    asked = []

    def get_json(url):
        asked.append(url)
        return sec_answers(url)

    adapter = sec.SecFramesAdapter(tmp_path, get_json)
    first = adapter.fetch_histories(["AAA", "UNKNOWN"], TODAY)
    assert list(first) == ["AAA"]
    assert [r.fiscal_end.year for r in first["AAA"].rows] == [2021, 2022, 2023, 2024, 2025, 2026]
    asked.clear()
    again = adapter.fetch_histories(["AAA"], date(2026, 12, 23))
    years = {u.split("CY")[1][:4] for u in asked if "CY" in u}
    assert years == {"2025", "2026"}
    assert again == first


def test_sec_year_stored_without_a_tag_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setattr(sec, "MIN_FILERS", 1)
    adapter = sec.SecFramesAdapter(tmp_path, sec_answers)
    first = adapter.fetch_histories(["AAA"], TODAY)
    path = tmp_path / "2022.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    del stored["tags"]["NetIncomeLoss"]
    path.write_text(json.dumps(stored), encoding="utf-8")
    assert adapter.fetch_histories(["AAA"], TODAY) == first


def test_sec_stored_year_that_is_damaged_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setattr(sec, "MIN_FILERS", 1)
    adapter = sec.SecFramesAdapter(tmp_path, sec_answers)
    first = adapter.fetch_histories(["AAA"], TODAY)
    (tmp_path / "2022.json").write_text("b'broken", encoding="utf-8")
    assert adapter.fetch_histories(["AAA"], TODAY) == first


def test_sec_short_list_is_refused_and_not_stored(tmp_path):
    with pytest.raises(ScreenerDataError, match="only 1 companies"):
        sec.SecFramesAdapter(tmp_path, sec_answers).fetch_histories(["AAA"], TODAY)
    assert not list(tmp_path.glob("*.json"))


def sec_with_filers(filers):
    """SEC answers with a number of companies per year; 3,000 for years not named."""

    def get_json(url):
        answer = sec_answers(url)
        if answer and "/NetIncomeLoss/" in url:
            year = int(url.split("CY")[1][:4])
            fact = answer["data"][0]
            answer["data"] = [{**fact, "cik": cik} for cik in range(1, filers.get(year, sec.MIN_FILERS) + 1)]
        return answer

    return get_json


def test_sec_year_that_just_ended_may_still_be_short(tmp_path):
    filers = {2026: 500, 2027: 0}
    adapter = sec.SecFramesAdapter(tmp_path, sec_with_filers(filers))
    for day in (date(2027, 1, 1), date(2027, 4, 30)):
        assert [r.fiscal_end.year for r in adapter.fetch_histories(["AAA"], day)["AAA"].rows] == [2021, 2022, 2023, 2024, 2025, 2026]
    with pytest.raises(ScreenerDataError, match="only 500 companies for 2026"):
        adapter.fetch_histories(["AAA"], date(2027, 5, 1))


def test_sec_earlier_year_must_be_complete_in_january(tmp_path):
    with pytest.raises(ScreenerDataError, match="only 500 companies for 2025"):
        sec.SecFramesAdapter(tmp_path, sec_with_filers({2025: 500})).fetch_histories(["AAA"], date(2027, 1, 1))


def test_sec_year_still_being_filed_never_shrinks(tmp_path):
    filers = {2026: 1000}
    adapter = sec.SecFramesAdapter(tmp_path, sec_with_filers(filers))
    adapter.fetch_histories(["AAA"], date(2027, 2, 1))
    stored = (tmp_path / "2026.json").read_bytes()
    filers[2026] = 899
    with pytest.raises(ScreenerDataError, match="only 899 companies for 2026"):
        adapter.fetch_histories(["AAA"], date(2027, 2, 2))
    assert (tmp_path / "2026.json").read_bytes() == stored
    filers[2026] = 1500
    assert adapter.fetch_histories(["AAA"], date(2027, 2, 3))


def test_sec_needs_an_identity(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(ScreenerDataError, match="SEC_EDGAR_USER_AGENT"):
        sec.SecFramesAdapter(tmp_path).fetch_histories(["AAA"], TODAY)


def test_store_keeps_the_first_result_of_a_month(tmp_path):
    store = FileScreenerSnapshotStore(tmp_path)
    assert store.load_latest() is None
    store.save({"as_of": "2026-12-01", "recipe_version": "v1", "n": 1})
    store.save({"as_of": "2026-12-22", "recipe_version": "v1", "n": 2})
    assert store.load_latest()["n"] == 2
    assert json.loads((tmp_path / "monthly" / "2026-12_v1.json").read_text(encoding="utf-8"))["n"] == 1
    (tmp_path / "latest.json").write_text("{", encoding="utf-8")
    assert store.load_latest() is None


def test_sec_id_without_yearly_accounts_still_gives_its_latest_assets():
    end = d("2026-09-30")
    quarters = {"Assets": {7: {d("2026-06-30"): Decimal(90), end: Decimal(130)}}}
    new = sec.SecFramesAdapter._history(quarters, 7)
    assert (new.rows, new.latest_assets, new.is_new_filer) == ((), Decimal(130), True)
    assert sec.SecFramesAdapter._history({}, 7) is None
    refused = sec.SecFramesAdapter._history({**quarters, "NetIncomeLoss": {7: {d("2025-12-31"): Decimal(1)}}}, 7)
    assert refused.rows == () and refused.is_new_filer is False


def test_sec_operating_profit_is_derived_when_that_covers_more_years():
    base = dict(Assets=yearly(1000, 1000, 1000), NetIncomeLoss=yearly(80, 80, 80), **{PRETAX: yearly(100, 110, 120)})
    interest = facts(**base, OperatingIncomeLoss=yearly(90, None, None), InterestExpense=yearly(None, 5, 5))
    assert [r.operating_income for r in sec.build_history(interest, 1).rows] == [None, 115, 125]
    reported = facts(**base, OperatingIncomeLoss=yearly(None, 95, 105), InterestExpense=yearly(5, 5, None))
    assert [r.operating_income for r in sec.build_history(reported, 1).rows] == [None, 95, 105]
