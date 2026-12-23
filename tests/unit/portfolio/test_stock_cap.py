"""The investor's own single-stock limit must hold wherever the portfolio is judged, and only for single stocks."""
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from application.portfolio.advisory_service import PortfolioAdvisoryService
from application.portfolio.fund_look_through_service import FundLookThroughService
from application.portfolio.opportunity_service import PortfolioOpportunityService
from application.roundtable.context_portfolio import _build_portfolio_overview_lines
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
