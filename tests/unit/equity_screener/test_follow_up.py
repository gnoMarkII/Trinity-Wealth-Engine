"""After a stock was found: portfolio fit, filed accounts, and changes since it was picked."""
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from api.auth import require_session
from api.dependencies import get_screener_follow_up_service
from api.routers.screener_router import router
from application.equity.screener_follow_up import ScreenerFollowUpService
from application.portfolio.opportunity_service import PortfolioOpportunityService
from core.equity_screener.tracking import Baseline, change_since, newest_baseline, parse_ref
from core.portfolio.look_through_calculator import LookThroughCalculator
from core.portfolio.sector_taxonomy import GICS_SECTORS_EN, normalize_sector_name
from core.portfolio.security_identity import company_key
from tests.unit.equity_screener.test_ranking import member
from tests.unit.equity_screener.test_service_and_api import World
from tools.portfolio.domain.errors import PortfolioNotFoundError

NAV = 1_000_000


def holding(symbol, value, kind="STOCK", **extra):
    return NS(symbol=symbol, market_value_thb=value, asset_type=kind, market="US", **extra)


def fund(*holdings, sectors=(("Technology", 100),)):
    return NS(
        top_holdings=[NS(ticker=t, name=n, percent=Decimal(p), asset_type="EQUITY") for t, n, p in holdings],
        sector_breakdown=[NS(sector_name_en=s, sector_name_th="", percent=Decimal(p)) for s, p in sectors],
    )


def portfolio_service(holdings=(), funds=None, axis=None, look_through=None):
    state = NS(summary=NS(market_value_thb=NAV, available_cash_thb=50_000), holdings=list(holdings), allocation_targets=[])
    reader = MagicMock()
    reader.get_current_portfolio_state.return_value = state
    policy = MagicMock()
    policy.get_confirmed_investment_axis.return_value = axis
    policy.get_applied_bucket_policy.return_value = []
    if look_through is None:
        look_through = MagicMock()
        look_through.get_portfolio_look_through.return_value = LookThroughCalculator.calculate(
            state.holdings, funds or {}, Decimal(NAV), "default"
        )
    return PortfolioOpportunityService(
        portfolio_reader=reader, fund_port=MagicMock(), equity_reader=MagicMock(), policy_reader=policy,
        macro_reader=MagicMock(), watchlist_reader=MagicMock(), look_through_service=look_through,
    )


class Setup:
    def __init__(self, members=(), **portfolio):
        self.world = World([m.symbol for m in members] or ["A", "B", "C"])
        self.world.members = {m.symbol: m for m in members}
        self.world.service.start_refresh()
        self.world.run()
        self.items = []
        self.accounts = MagicMock()
        self.portfolios = portfolio_service(**portfolio)
        self.service = ScreenerFollowUpService(
            self.world.service, self.portfolios, NS(load_watchlist=lambda portfolio_id: NS(items=self.items)), self.accounts
        )
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[require_session] = lambda: None
        app.dependency_overrides[get_screener_follow_up_service] = lambda: self.service
        self.client = TestClient(app)

    def fit(self, symbols, **params):
        return self.client.get("/api/screener/us/portfolio-fit", params={"symbols": symbols, **params})


# --- portfolio fit -----------------------------------------------------------------------------


def test_every_provider_sector_is_known_to_the_exposure_rules():
    sectors = ["Basic Materials", "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy", "Financial Services",
               "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities"]
    assert {normalize_sector_name(s)[0] for s in sectors} == set(GICS_SECTORS_EN)


def test_company_key_joins_listings_of_one_company_only():
    assert company_key("Alphabet Inc. Class C") == company_key("Alphabet Inc.")
    assert company_key("Taiwan Semiconductor Manufacturing Co Ltd") == company_key("Taiwan Semiconductor Manufacturing Company Limited")
    assert company_key("Liberty Energy Inc.") != company_key("Liberty Global Ltd.")
    assert company_key("") == company_key(None) == ""


def test_all_share_classes_held_directly_and_through_funds_count_together():
    s = Setup(
        [member("BRK-B", name="Berkshire Hathaway Inc."), member("GOOGL", name="Alphabet Inc."), member("Z")],
        holdings=[holding("GOOGL", 100_000, sector="Technology"), holding("FUND1", 200_000, "MUTUAL_FUND")],
        funds={"FUND1": fund(("GOOG", "Alphabet Inc. Class C", 10), ("BRK.B", "Berkshire Hathaway Inc Class B", 5))},
        axis={"exclude_targets": ["หุ้นที่ยังไม่มีกำไร"]},
    )
    body = s.fit("GOOGL,BRK-B,Z,UNKNOWN").json()
    google, berkshire, z = body["stocks"]
    assert (google["direct_value_thb"], google["indirect_value_thb"], google["weight_pct"]) == (100_000, 20_000, 12)
    assert google["issuer_room_thb"] == 30_000 and google["through_funds"] == ["FUND1"]
    assert berkshire["indirect_value_thb"] == 10_000 and z["weight_pct"] == 0
    # Technology already holds 300,000 of 1,000,000.
    assert {x["capacity_status"] for x in body["stocks"]} == {"constrained"} and z["sector_room_thb"] == 0
    assert body["fund_holdings_known_pct"] == 15 and body["written_exclusions"] == ["หุ้นที่ยังไม่มีกำไร"]


def test_excluded_share_class_and_sector_fail():
    axis = {"prohibited_symbols": ["BRK.B"], "prohibited_sectors": ["Energy"]}
    s = Setup([member("BRK-B"), member("XOM", "Energy"), member("OK")], axis=axis)
    assert [x["policy_fit"] for x in s.fit("BRK-B,XOM,OK").json()["stocks"]] == ["fail", "fail", "pass"]


def test_without_confirmed_rules_nothing_is_called_a_pass():
    body = Setup().fit("A").json()
    assert body["stocks"][0]["policy_fit"] == "needs_review" and body["has_confirmed_policy"] is False


def test_room_is_unknown_when_funds_cannot_be_looked_through():
    broken = MagicMock()
    broken.get_portfolio_look_through.side_effect = RuntimeError("down")
    unfetched = Setup(holdings=[holding("FUND1", 500_000, "MUTUAL_FUND")])
    for s in (Setup(look_through=broken), unfetched):
        stock = s.fit("A").json()["stocks"][0]
        assert stock["capacity_status"] == "unknown" and stock["issuer_room_thb"] is None


@pytest.mark.parametrize(
    "rule, cap, own",
    [
        ("ห้ามถือครองสินทรัพย์เดี่ยวตัวใดตัวหนึ่ง (Single Stock) เกิน 10% ของมูลค่าพอร์ตโดยรวม", 10, True),
        ("หุ้นรายตัวไม่เกิน 7.5 % ของพอร์ต", 7.5, True),
        ("หุ้นรายตัวไม่เกิน 40% ของพอร์ต", 15, False),
        ("ควบคุม Drawdown ไม่เกิน 5%", 15, False),
        ("หุ้นเดี่ยวไม่เกิน 5% และ sector ไม่เกิน 20%", 15, False),
    ],
)
def test_the_investors_own_single_stock_limit_wins_when_lower(rule, cap, own):
    body = Setup(axis={"non_actions": [rule]}).fit("A").json()
    assert (body["single_stock_cap_pct"], body["cap_is_investors_own"]) == (cap, own)
    assert body["stocks"][0]["issuer_room_thb"] == NAV * cap / 100


def test_portfolio_fit_refuses_bad_questions():
    s = Setup()
    assert s.fit(",").status_code == 422
    assert s.fit(",".join(f"S{i}" for i in range(51))).status_code == 422
    s.portfolios._portfolio_reader.get_current_portfolio_state.side_effect = PortfolioNotFoundError("no such portfolio")
    assert s.fit("A", portfolio_id="nope").status_code == 404


# --- changes since a stock was picked ------------------------------------------------------------

PICKED = Baseline("quality", "us-1.1", "2026-12-23", 5, True, ("weak_price",))


def now(member_now=True, flags=(), ranked=True, reason=None):
    result = {"rank": 9, "is_member": member_now}
    return {"flags": list(flags), "recipes": {"quality": result} if ranked else {}, "not_ranked": {"quality": reason} if reason else {}}


@pytest.mark.parametrize(
    "stock, version, was_member, status, attention",
    [
        (now(), "us-1.1", True, "on_list", False),
        (now(member_now=False), "us-1.1", True, "left_list", True),
        (now(member_now=False), "us-1.1", False, "off_list", False),
        (now(member_now=False), "us-2.0", True, "recipe_changed", True),
        (now(ranked=False, reason="too_expensive"), "us-1.1", True, "not_ranked", True),
        (None, "us-1.1", True, "not_compared", True),
    ],
)
def test_change_since_the_stock_was_picked(stock, version, was_member, status, attention):
    baseline = Baseline("quality", "us-1.1", "2026-12-23", 5, was_member, ())
    change = change_since(baseline, stock, version)
    assert (change.status, change.needs_attention) == (status, attention)
    assert change.reason == ("too_expensive" if status == "not_ranked" else None)


def test_only_new_warnings_are_reported():
    change = change_since(PICKED, now(flags=["weak_price", "earnings_soon", "losing_money"]), "us-1.1")
    assert change.new_warnings == ["losing_money"] and change.needs_attention


def test_reference_round_trip_and_newest_wins():
    later = Baseline("value", "us-1.1", "2027-01-05", 2, False, ())
    assert parse_ref(PICKED.to_ref()) == PICKED and parse_ref(later.to_ref()) == later
    assert newest_baseline([later.to_ref(), "fund:X", PICKED.to_ref()]) == later
    for bad in ("sidecar:A", "screener:us:quality:us-1.1:2026-12-23:rank-5", PICKED.to_ref().replace("12-23", "13-23")):
        assert parse_ref(bad) is None


def test_watchlist_shows_a_stock_that_left_its_list():
    s = Setup()
    ref = s.world.service.get_ranking("quality")["stocks"][0]["tracking_ref"]
    s.items = [NS(symbol="A", source_refs=[ref]), NS(symbol="B", source_refs=[]), NS(symbol="LH", source_refs=None)]
    ask = lambda: s.client.get("/api/screener/us/watchlist-changes").json()  # noqa: E731
    assert [(x["symbol"], x["status"], x["needs_attention"]) for x in ask()["stocks"]] == [("A", "on_list", False)]
    s.world.symbols = ["B", "C", "D"]
    s.world.clock.now += timedelta(days=21)
    old = ask()
    assert (old["as_of"], old["refreshing"], old["stocks"][0]["status"]) == ("2026-12-22", True, "on_list")
    s.world.run()
    new = ask()
    assert (new["as_of"], new["refreshing"], new["stocks"][0]["status"]) == ("2027-01-12", False, "not_compared")


def test_watchlist_follows_the_company_when_another_share_class_is_ranked():
    s = Setup([member("GOOGL", name="Alphabet Inc."), member("GOOG", name="Alphabet Inc.", avg_daily_volume=Decimal(500_000))])
    assert s.world.service.find(["GOOG"])["GOOG"]["symbol"] == "GOOGL"
    assert s.world.service.find(["NOPE"]) == {}


def test_watchlist_without_ranked_stocks_does_not_start_a_build():
    world = World()
    service = ScreenerFollowUpService(world.service, MagicMock(), NS(load_watchlist=lambda portfolio_id: NS(items=[])), MagicMock())
    assert service.watchlist_changes()["stocks"] == [] and not world.jobs


# --- filed accounts --------------------------------------------------------------------------------


def statements(annual, quarterly=(), **changes):
    points = lambda rows: [NS(date=d, revenue=r, net_income=n) for d, r, n in rows]  # noqa: E731
    values = dict(provider="edgartools", data_status="ok", currency="USD")
    return NS(summary_chart_annual=points(annual), summary_chart_quarterly=points(quarterly), **{**values, **changes})


def verify(s, answer, symbol="A"):
    s.accounts.get_financial_statements.return_value = answer
    return s.client.get(f"/api/screener/us/{symbol}/verify")


def test_accounts_match_within_five_percent():
    # World gives A revenue 580 and net income 160 for the year ending 2025-12-31.
    s = Setup()
    body = verify(s, statements([("2025-12-28", 590, 160)], [("2026-09-30", 150, 30), ("2025-09-30", 120, -5)])).json()
    assert body["status"] == "matches" and body["newer_fiscal_end"] is None
    assert body["latest_quarter"]["revenue_change_pct"] == 25 and body["latest_quarter"]["net_income_change_pct"] is None
    assert s.accounts.get_financial_statements.call_args.kwargs["market"] == "US"
    assert verify(s, statements([("2025-12-31", 580, 100)])).json()["status"] == "differs"


def test_other_years_and_currencies_are_not_compared():
    s = Setup()
    newer = verify(s, statements([("2026-12-31", 580, 160)])).json()
    assert newer["status"] == "not_comparable" and newer["newer_fiscal_end"] == "2026-12-31"


def test_wrong_currency_label_is_overruled_only_by_equal_amounts():
    s = Setup()
    quarter = [("2026-09-30", 150, 30)]
    same = verify(s, statements([("2025-12-31", 580, 160)], quarter, currency="CAD")).json()
    assert same["status"] == "matches" and same["latest_quarter"]["revenue"] == 150
    other = verify(s, statements([("2025-12-31", 420, 116)], quarter, currency="CAD")).json()
    assert other["status"] == "not_comparable" and other["latest_quarter"] is None and other["figures"] == []


def test_yahoo_is_never_used_to_confirm_the_rank():
    s = Setup()
    assert verify(s, statements([("2025-12-31", 580, 160)], provider="yfinance")).json()["status"] == "no_sec_data"
    assert verify(s, statements([], data_status="empty")).status_code == 503
    assert verify(s, statements([]), "NOPE").status_code == 404


def test_bank_revenue_is_not_compared():
    s = Setup([member("JPM", "Financial Services")])
    body = verify(s, statements([("2025-12-31", 27, 160)], [("2026-09-30", 6, 40)]), "JPM").json()
    assert body["status"] == "matches" and body["figures"][0]["matches"] is None
    assert body["latest_quarter"]["revenue"] is None


def test_result_stored_before_these_figures_existed_is_not_compared():
    s = Setup()
    for stock in s.world.service.current()["stocks"]:
        del stock["latest_revenue"], stock["latest_net_income"]
    assert verify(s, statements([("2025-12-31", 580, 160)])).json()["status"] == "not_comparable"


# --- stocks held through funds -----------------------------------------------------------------


def held_setup(**extra):
    members = [
        member("GOOGL", name="Alphabet Inc."),
        member("XOM", "Energy", name="ExxonMobil Holdings Corporation"),
        member("ROG", name="Rogers Corporation"),
        member("Z", name="Zeta Inc."),
    ]
    funds = {
        "FUND1": fund(
            ("GOOG", "Alphabet Inc. Class C", 10), ("GOOGL", "Alphabet Inc. Class A", 5), ("XOM", "Exxon Mobil Corp", 5),
            ("ROG", "Roche Holding AG", 5), ("0700.HK", "Tencent Holdings", 5),
        )
    }
    return Setup(members, holdings=[holding("FUND1", 200_000, "MUTUAL_FUND"), holding("Z", 50_000)], **{"funds": funds, **extra})


def fund_held(s, **params):
    return s.client.get("/api/screener/us/fund-held", params=params)


def test_every_fund_stock_is_ranked_or_listed_with_a_reason():
    s = held_setup()
    everything = {x["symbol"]: x["rank"] for x in s.world.service.get_ranking("quality")["stocks"]}
    body = fund_held(s).json()
    ranked = {x["symbol"]: x["rank"] for x in body["stocks"]}
    left_out = {x["symbol"]: x for x in body["left_out"]}
    # Both Alphabet classes are one row; Z is held directly only.
    assert ranked.keys() | left_out.keys() == {"GOOGL", "XOM", "ROG", "0700.HK"} and not ranked.keys() & left_out.keys()
    assert ranked and all(everything[symbol] == rank for symbol, rank in ranked.items())
    assert left_out["ROG"]["name"] == "Roche Holding AG" and left_out["ROG"]["reason"] == "outside_universe"
    assert left_out["0700.HK"]["through_funds"] == ["FUND1"]
    assert body["funds_read_pct"] == 100 and body["fund_holdings_known_pct"] == 30


def test_a_foreign_stock_with_the_same_ticker_is_not_counted_as_held():
    rogers, exxon = held_setup().fit("ROG,XOM").json()["stocks"]
    assert rogers["indirect_value_thb"] == 0 and exxon["indirect_value_thb"] == 10_000


def test_stock_ranked_in_another_sector_is_not_called_unranked():
    body = fund_held(held_setup(), sector="Energy").json()
    assert "GOOGL" not in {x["symbol"] for x in body["stocks"] + body["left_out"]}


def test_unread_funds_are_an_error_and_no_funds_is_an_answer():
    broken = MagicMock()
    broken.get_portfolio_look_through.side_effect = RuntimeError("down")
    assert fund_held(held_setup(look_through=broken)).status_code == 503
    assert fund_held(held_setup(funds={})).status_code == 503
    body = fund_held(Setup([member("A")], holdings=[holding("A", 1000)])).json()
    assert body["has_funds"] is False and body["stocks"] == body["left_out"] == []


def test_fund_filter_waits_for_the_first_ranking():
    s = held_setup()
    s.world.store.saved.clear()
    s.world.service = s.world.new_service()
    s.service = ScreenerFollowUpService(s.world.service, s.portfolios, MagicMock(), s.accounts)
    assert fund_held(s).status_code == 202
