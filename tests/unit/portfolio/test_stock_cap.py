"""The investor's own single-stock limit must hold wherever the portfolio is judged, and only for single stocks."""
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from application.portfolio.advisory_service import PortfolioAdvisoryService
from application.portfolio.fund_look_through_service import FundLookThroughService
from application.portfolio.opportunity_service import PortfolioOpportunityService
from application.roundtable.context_portfolio import _build_portfolio_overview_lines
from core.market_calendar import BANGKOK_TZ
from core.portfolio.stock_cap import DEFAULT_STOCK_CAP, StockCap, resolve_stock_cap
from core.portfolio_advisory.engine import evaluate_portfolio_advisory
from core.portfolio_advisory.llm_payload_builder import build_advisory_llm_payload

RULE = "ห้ามถือครองสินทรัพย์เดี่ยวตัวใดตัวหนึ่ง (Single Stock) เกิน 10% ของมูลค่าพอร์ตโดยรวม"
OWN = StockCap(Decimal("10"), True)
NAV = 1_000_000


def holding(symbol, value, asset_type="Stock"):
    return NS(
        symbol=symbol, name=symbol, company_name=symbol, asset_type=asset_type, status="active", market="US", units=100,
        market_value_thb=value, current_price_thb=value / 100, current_price_usd=value / 3500, avg_cost_thb=None,
        avg_cost_usd=value / 7000, bucket_id="core", unrealized_pnl_percent=50.0,
        price_as_of=datetime.now(BANGKOK_TZ).date().isoformat(),
    )


def state(*holdings):
    cash = NAV - sum(h.market_value_thb for h in holdings)
    return NS(
        holdings=[*holdings, holding("CASH_THB", cash, "Cash")],
        buckets=[NS(id="core", name="Core", target_percent=100.0)],
        summary=NS(usd_thb_rate=35.0, cash_balance_thb=cash, market_value_thb=NAV, total_value_thb=NAV),
    )


WINNER = {"AAA": {"ticker": "AAA", "market": "US", "quant_signals": {
    "deterministic_scorecard": {"business_conviction_score": 9.0, "action_stance": "HOLD_WAIT"}}}}


class Rules:
    def __init__(self, *rules):
        self.rules = list(rules)

    def get_confirmed_investment_axis(self, portfolio_id="default"):
        return {"non_actions": self.rules}

    def get_applied_bucket_policy(self, portfolio_id="default"):
        return []


class Broken(Rules):
    def get_confirmed_investment_axis(self, portfolio_id="default"):
        raise OSError("database is locked")


def reader(portfolio):
    return NS(get_current_portfolio_state=lambda refresh_prices=False, portfolio_id="default": portfolio)


NO_FUNDS = NS(fetch_constituents=lambda symbol: None)


def look_through(portfolio, rules):
    return FundLookThroughService(reader(portfolio), NO_FUNDS, policy_reader=rules)


def action(report, symbol="AAA"):
    return next(h for h in report.holdings_advisory if h.symbol == symbol).action_code.value


@pytest.mark.parametrize(
    "rules, cap",
    [([RULE], OWN), ([], DEFAULT_STOCK_CAP), (["หุ้นรายตัวไม่เกิน 40% ของพอร์ต"], DEFAULT_STOCK_CAP), (["หุ้นรายตัวไม่เกิน 15%"], StockCap(Decimal("15"), True))],
)
def test_a_written_limit_only_tightens(rules, cap):
    assert resolve_stock_cap({"non_actions": rules}) == cap


def test_own_limit_trims_even_a_winner_and_the_default_does_not():
    portfolio = state(holding("AAA", 180_000))
    assert action(evaluate_portfolio_advisory(portfolio, equity_sidecars=WINNER)) == "LET_WINNER_RUN"
    assert action(evaluate_portfolio_advisory(portfolio, equity_sidecars=WINNER, stock_cap=OWN)) == "TRIM_OVERWEIGHT"
    at_12 = state(holding("AAA", 120_000))
    assert action(evaluate_portfolio_advisory(at_12)) != "TRIM_OVERWEIGHT"
    assert action(evaluate_portfolio_advisory(at_12, stock_cap=OWN)) == "TRIM_OVERWEIGHT"


@pytest.mark.parametrize("rules, breaches, cap", [(Rules(RULE), 1, 10.0), (Rules(), 0, 15.0), (Broken(), 0, 15.0), (None, 0, 15.0)])
def test_look_through_reports_the_cap_it_used(rules, breaches, cap):
    dto = look_through(state(holding("AAA", 120_000)), rules).get_portfolio_look_through_dto()
    assert (dto.cap_breached_count, dto.single_stock_cap_pct, dto.cap_is_investors_own) == (breaches, cap, cap == 10.0)


def test_rules_are_read_again_on_every_request():
    rules = Rules()
    service = look_through(state(holding("AAA", 120_000)), rules)
    assert service.get_portfolio_look_through_dto().cap_breached_count == 0
    rules.rules.append(RULE)
    assert service.get_portfolio_look_through_dto().cap_breached_count == 1


def test_a_fund_over_the_limit_is_not_a_single_stock():
    portfolio = state(holding("SCBWORLD", 120_000, "Mutual_Fund"))
    assert look_through(portfolio, Rules(RULE)).get_portfolio_look_through().cap_breached_count == 0
    assert action(evaluate_portfolio_advisory(portfolio, stock_cap=OWN), "SCBWORLD") != "TRIM_OVERWEIGHT"
    raw = {"total_value_thb": NAV, "single_stock_cap_pct": 10.0, "single_stock_cap_is_investors_own": True}
    rows = [{"symbol": s, "asset_type": t, "market_value_thb": 120_000, "current_weight_pct": 12.0} for s, t in (("SCBWORLD", "Mutual_Fund"), ("AAA", "Stock"))]
    lines = _build_portfolio_overview_lines(portfolio_state={**raw, "holdings": rows}, nav_thb="1,000,000", cash_pct=None)
    text = "\n".join(lines)
    assert "AAA น้ำหนักเดี่ยว 12.00% (>10% ตามหลักลงทุนของผู้ใช้)" in text and "SCBWORLD น้ำหนักเดี่ยว" not in text
    assert "เพดานหุ้นเดี่ยว: ไม่เกิน 10% (หลักลงทุนของผู้ใช้" in text


def test_advice_keeps_the_limit_when_funds_cannot_be_read_and_the_cached_playbook_expires():
    def advice(rules):
        def fail(portfolio_id="default"):
            raise RuntimeError("fund data is down")

        return PortfolioAdvisoryService(
            portfolio_reader=reader(state(holding("AAA", 90_000), holding("BBB", 120_000))),
            macro_reader=NS(get_latest_macro_strategy=lambda: None, get_latest_sector_rotation=lambda: None),
            sidecar_reader=NS(get_all_equity_sidecars=dict),
            vault_port=None,
            synthesizer_port=None,
            look_through_service=NS(get_portfolio_look_through=fail),
            policy_reader=rules,
        ).get_advisory_quant_report()

    own = advice(Rules(RULE))
    assert (action(own, "AAA"), action(own, "BBB")) == ("HOLD_WITHIN_BAND", "TRIM_OVERWEIGHT")
    assert build_advisory_llm_payload(own)["single_stock_cap"] == {"max_pct": 10.0, "is_investors_own_rule": True}
    assert own.synthesis_input_hash != advice(Rules()).synthesis_input_hash
    small = state(holding("AAA", 50_000))
    hashes = {evaluate_portfolio_advisory(small, stock_cap=c).synthesis_input_hash for c in (OWN, DEFAULT_STOCK_CAP)}
    assert len(hashes) == 2


@pytest.mark.parametrize("rules, room", [(Rules(RULE), 60_000), (Rules(), 110_000)])
def test_finder_counts_a_stock_held_only_directly(rules, room):
    portfolio = state(holding("AAA", 40_000))
    service = PortfolioOpportunityService(
        portfolio_reader=reader(portfolio),
        fund_port=NO_FUNDS,
        equity_reader=NS(get_all_equity_sidecars=lambda: {"AAA": {"ticker": "AAA", "market": "US", "company_name": "AAA"}}),
        policy_reader=rules,
        macro_reader=NS(get_latest_sector_rotation=lambda: None),
        watchlist_reader=NS(load_watchlist=lambda portfolio_id="default": None),
        look_through_service=look_through(portfolio, rules),
    )
    found = service.get_opportunities().candidates[0]
    assert found.issuer_room_thb == room
    assert found.candidate.current_direct_value_thb == 40_000 and found.candidate.current_total_weight_pct == 4.0


BUY = {s: {"ticker": s, "market": "US", "quant_signals": {"deterministic_scorecard": {
    "core_conviction_score": 9.0, "business_conviction_score": 9.0, "action_stance": "ACCUMULATE_NOW"}}} for s in ("AAA", "QQQ")}


def buys(*holdings, funds=None, cap=OWN):
    report = evaluate_portfolio_advisory(state(*holdings), equity_sidecars=BUY, look_through_summary=funds, stock_cap=cap)
    return [
        (h.action_code.value, h.is_immediate_execution, float(h.lot_sizing.amount_thb) if h.lot_sizing else 0.0, h.action_rationale)
        for h in report.holdings_advisory if h.symbol in BUY
    ]


@pytest.mark.parametrize("value, most, is_limited", [(50_000, 40_000, False), (90_000, 10_000, True), (99_000, 1_000, True)])
def test_a_buy_fills_a_stock_up_to_the_limit_only(value, most, is_limited):
    [(code, immediate, amount, why)] = buys(holding("AAA", value))
    assert (code, immediate) == ("ACCUMULATE_NOW", True)
    assert 0 < amount <= most and value + amount <= 100_000
    assert ("ไม่ให้เกินเพดานหุ้นรายตัว 10%" in why) is is_limited


def test_no_buy_at_the_limit_or_when_funds_already_hold_the_rest():
    in_funds = {"holdings_exposure": [{"ticker": "AAA", "direct_weight_pct": 4.0, "total_weight_pct": 10.0}]}
    for result in (buys(holding("AAA", 100_000)), buys(holding("AAA", 40_000), funds=in_funds)):
        [(code, immediate, amount, why)] = result
        assert (code, immediate, amount) == ("HOLD_WITHIN_BAND", False, 0.0)
        assert "10.0% เต็มเพดานหุ้นรายตัว 10%" in why
    [(code, _, amount, _)] = buys(holding("AAA", 100_000), cap=DEFAULT_STOCK_CAP)
    assert code == "ACCUMULATE_NOW" and amount > 0


def test_two_lots_of_one_stock_share_the_room_and_an_etf_has_no_stock_limit():
    lots = buys(holding("AAA", 45_000), holding("AAA", 45_000))
    assert sum(amount for _, _, amount, _ in lots) <= 10_000
    [(code, _, amount, why)] = buys(holding("QQQ", 100_000, "ETF"))
    assert code == "ACCUMULATE_NOW" and amount > 0 and "เพดานหุ้นรายตัว" not in why


@pytest.mark.parametrize("value, asset_type, cap, hint", [
    (99_000, "Stock", OWN, "ADD_TO_WINNER"), (100_000, "Stock", OWN, "HOLD_FULL_SIZED"),
    (101_000, "Stock", OWN, "TRIM_OVERWEIGHT"), (120_000, "ETF", OWN, "ADD_TO_WINNER"),
    (120_000, "Stock", DEFAULT_STOCK_CAP, "ADD_TO_WINNER"), (160_000, "Stock", DEFAULT_STOCK_CAP, "HOLD_FULL_SIZED"),
    (200_000, "Stock", DEFAULT_STOCK_CAP, "TRIM_OVERWEIGHT"),
])
def test_the_hint_of_a_stock_analysis_follows_the_limit(monkeypatch, value, asset_type, cap, hint):
    from agents.pipelines.equity_refresh_adapter import build_default_equity_refresh_ports

    monkeypatch.setattr("tools.portfolio.core.get_structured_portfolio_state", lambda **_: state(holding("AAA", value, asset_type)))
    signals = NS(deterministic_scorecard=NS(action_stance="ACCUMULATE_NOW"))
    context = build_default_equity_refresh_ports(cap).vault.load_portfolio_holding_context("AAA", "US", signals)
    assert context.position_action_hint == hint


def test_finder_does_not_claim_to_know_funds_it_could_not_read():
    portfolio = state(holding("AAA", 40_000), holding("FUNDX", 300_000, "Mutual_Fund"))
    broken = NS(calls=0)

    def fail(portfolio_id="default"):
        broken.calls += 1
        raise RuntimeError("fund data is down")

    def finder(look_through_service):
        return PortfolioOpportunityService(
            portfolio_reader=reader(portfolio), fund_port=NO_FUNDS, policy_reader=Rules(RULE),
            equity_reader=NS(get_all_equity_sidecars=lambda: {"AAA": {"ticker": "AAA", "market": "US", "company_name": "AAA"}}),
            macro_reader=NS(get_latest_sector_rotation=lambda: None),
            watchlist_reader=NS(load_watchlist=lambda portfolio_id="default": None),
            look_through_service=look_through_service,
        )

    for service in (NS(get_portfolio_look_through=fail), look_through(portfolio, Rules(RULE)), None):
        report = finder(service).get_opportunities()
        assert report.candidates[0].issuer_room_thb is None
        assert any("coverage is incomplete (0.0%)" in w for w in report.warnings)
    service = finder(NS(get_portfolio_look_through=fail))
    service.get_opportunities()
    before = broken.calls
    service.get_opportunities()
    assert broken.calls > before  # the failure is not kept
