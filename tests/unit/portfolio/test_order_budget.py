"""One plan's orders fit together: sales stay within a bucket's excess and purchases within the cash."""
from datetime import datetime
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

from core.market_calendar import BANGKOK_TZ
from core.portfolio.look_through_models import LookThroughCoverage
from core.portfolio.stock_cap import StockCap
from core.portfolio_advisory.engine import evaluate_portfolio_advisory
from core.portfolio_advisory.llm_payload_builder import build_advisory_llm_payload
from core.portfolio_advisory.narrative_validator import validate_advisory_narrative_consistency
from core.portfolio_advisory.order_budget import share_bucket_trim
from tests.analyses import views

FX = 34


def _holding(symbol, value, kind="Stock", bucket="growth", usd=False, price=10.0):
    return NS(
        symbol=symbol, company_name=symbol, name=symbol, asset_type=kind, bucket_id=bucket, status="active",
        currency="USD" if usd else "THB", market="US" if usd else "TH", units=value / (price * (FX if usd else 1)),
        market_value_thb=value, market_value_usd=value / FX if usd else None, sector="Technology",
        current_price=price, current_price_usd=price if usd else None, current_price_thb=price * FX if usd else price,
        unrealized_pnl_percent=0, avg_cost_thb=price, avg_cost_usd=price, price_as_of=datetime.now(BANGKOK_TZ).date().isoformat(),
    )


def _signals(stance, conviction=8.0, zone_max=11.0, price=10.0):
    return {"quant_signals": {
        "raw_analysis_price": price,
        "deterministic_scorecard": {"core_conviction_score": conviction, "business_conviction_score": 8.0, "action_stance": stance},
        "tactical_setup": {"price_stage": "STAGE_2_MARKUP", "buy_zone_min": 1.0, "buy_zone_max": zone_max},
    }}


def _portfolio(holdings, targets, thb=0, usd=0):
    cash = [_holding("CASH_THB", thb, "cash_thb", "cash", price=1.0)] if thb else []
    if usd:
        cash.append(NS(symbol="CASH_USD", asset_type="cash_usd", bucket_id="cash", units=usd, market_value_usd=usd,
                       market_value_thb=usd * FX, status="active", currency="USD"))
    return NS(
        holdings=[*holdings, *cash], fx_rates={"USDTHB": FX}, allocation_policy=None,
        allocation_targets=[NS(bucket_id=b, name=b, target_percent=t) for b, t in targets.items()],
        summary=NS(usd_thb_rate=FX, cash_balance_thb=thb),
    )


def _advise(holdings, targets, thb=0, usd=0, signals=None, **kwargs):
    market = {h.symbol: h.market for h in holdings}
    saved = views({symbol: {"market": market.get(symbol, "US"), **figures} for symbol, figures in (signals or {}).items()})
    report = evaluate_portfolio_advisory(_portfolio(holdings, targets, thb, usd), equity_sidecars=saved, **kwargs)
    return report, {h.symbol: h for h in report.holdings_advisory}


@pytest.mark.parametrize(("excess", "sold", "over", "expected"), [
    ("6.5", "0", {1: "8.6", 2: "8.4"}, {1: "3.3", 2: "3.2"}),
    ("6.5", "2.5", {1: "8.6", 2: "8.4"}, {1: "4.0"}),  # 4.0% cannot be two trims of 2% or more
    ("6.5", "5.0", {1: "8.6", 2: "8.4"}, {}),
    ("5.5", "0", {1: "9.0", 2: "4.0"}, {1: "5.5"}),
    ("9.7", "0", {1: "15.0"}, {1: "9.7"}),
    ("0.5", "0", {1: "8.0"}, {}),
])
def test_bucket_excess_is_shared_once(excess, sold, over, expected):
    shares = share_bucket_trim(D(excess), D(sold), {k: D(v) for k, v in over.items()})
    assert shares == {k: D(v) for k, v in expected.items()}


def test_an_oversized_fund_is_trimmed_even_when_a_small_sale_covers_the_bucket():
    assert share_bucket_trim(D("1.0"), D("0.1"), {1: D("8")}, oversized=[1]) == {1: D("2.0")}
    assert share_bucket_trim(D("1.0"), D("0"), {1: D("8")}, oversized=[1]) == {1: D("2.0")}
    assert share_bucket_trim(D("6.5"), D("0"), {1: D("8.6"), 2: D("8.4")}, oversized=[1]) == {1: D("3.3"), 2: D("3.2")}


def _two_heavy_funds(**kwargs):
    small = [_holding(f"S{i}", 10_000) for i in range(6)]
    return _advise(
        [_holding("FUND-A", 140_000, "FUND"), _holding("FUND-B", 130_000, "FUND"), *kwargs.pop("stocks", small),
         _holding("BOND", 1_000_000 - 270_000 - kwargs.pop("stock_total", 60_000), "BOND", "safe")],
        {"growth": 20, "safe": 80}, **kwargs,
    )


def test_two_funds_together_bring_the_bucket_to_its_target():
    _, h = _two_heavy_funds()
    sold = h["FUND-A"].lot_sizing.amount_thb + h["FUND-B"].lot_sizing.amount_thb
    assert sold == D("130000.00")  # 33% -> 20%, not 26% sold
    assert h["FUND-A"].lot_sizing.amount_thb > h["FUND-B"].lot_sizing.amount_thb
    assert "แบ่งส่วนที่เกิน" in h["FUND-A"].action_rationale


def test_a_stock_sale_in_the_bucket_counts_against_the_funds():
    stocks = [_holding("BIG", 160_000), *[_holding(f"S{i}", 1_000) for i in range(8)]]
    report, h = _two_heavy_funds(stocks=stocks, stock_total=168_000, stock_cap=StockCap(D("10"), True))
    assert h["BIG"].action_code.value == "TRIM_OVERWEIGHT"
    sold = sum(h[s].lot_sizing.amount_thb for s in ("BIG", "FUND-A", "FUND-B"))
    excess = report.risk_radar.purpose_bucket_drift["growth"] / 100 * report.total_nav_thb
    assert excess - 1000 <= sold <= excess


def test_waiting_order_is_limited_by_cash_and_tells_the_shortfall():
    report, h = _advise(
        [_holding("CSL", 25_000, usd=True), _holding("FUND", 967_860, "FUND", "safe")], {"growth": 5, "safe": 95}, usd=210,
        signals={"CSL": _signals("ACCUMULATE_ON_DIP", zone_max=9.0)},
    )
    plan = report.cash_plan
    assert D("200") < h["CSL"].lot_sizing.amount_native < 210 and plan.conditional_limit_order_usd == h["CSL"].lot_sizing.amount_native
    assert "ยังขาดอีก" in h["CSL"].action_rationale and 0 <= plan.cash_usd_after_all_orders < 1
    assert build_advisory_llm_payload(report)["cash_ledger"]["cash_usd_after_all_orders"] < 1
    assert any(w.ticker == "CSL" and w.guardrail_code.startswith("CASH_OVERDRAFT") for w in report.anomaly_warnings)


def test_without_cash_buys_wait():
    report, h = _advise(
        [_holding("AAA", 20_000), _holding("FUND", 980_000, "FUND", "safe")], {"growth": 5, "safe": 95},
        signals={"AAA": _signals("ACCUMULATE_NOW")},
    )
    assert (h["AAA"].action_code.value, h["AAA"].lot_sizing, h["AAA"].is_immediate_execution) == ("HOLD_WITHIN_BAND", None, False)
    assert "รอเงินสด" in h["AAA"].action_rationale and report.cash_plan.immediate_deploy_thb == 0


def test_today_and_higher_conviction_are_paid_first_and_never_more_than_the_cash():
    holdings = [
        _holding("WAIT", 20_000), _holding("LOW", 20_000), _holding("USA", 20_000, usd=True),
        _holding("FUND", 890_000, "FUND", "safe"),
    ]
    signals = {
        "WAIT": _signals("ACCUMULATE_ON_DIP", 9.5, zone_max=9.0), "LOW": _signals("ACCUMULATE_NOW", 7.6),
        "USA": _signals("ACCUMULATE_NOW", 9.0),
    }
    report, h = _advise(holdings, {"growth": 15, "safe": 85}, thb=46_600, usd=100, signals=signals)
    plan = report.cash_plan
    assert plan.fx_conversion_needed_thb > 0 and "ยังขาดอีก" not in h["USA"].action_rationale
    assert 0 < h["LOW"].lot_sizing.amount_thb and "ยังขาดอีก" in h["LOW"].action_rationale
    assert h["LOW"].lot_sizing.whole_shares == h["LOW"].lot_sizing.board_lot_shares + h["LOW"].lot_sizing.odd_lot_shares
    assert h["WAIT"].action_code.value == "HOLD_WITHIN_BAND"
    assert plan.immediate_deploy_thb + plan.fx_conversion_needed_thb <= 46_600
    assert plan.thb_surplus_after_immediate >= 0 and plan.cash_thb_after_all_orders >= 0


@pytest.mark.parametrize(("text", "ok"), [
    ("ตั้งรับโดยใช้เงินสดคงเหลือ 415.15 USD", False), ("มีเงินสดพร้อมใช้งาน 210.16 USD", True),
    ("เงินสดที่มีอยู่ 7,155 บาท", True), ("เงินสดที่มีราว 90,000 บาท", False), ("ตั้งคำสั่งซื้อ 415.15 USD รอเงินสดเพิ่ม", True),
    ("โดยใช้เงินสดคงเหลือ $415.15", False), ("เงินสดรวมพร้อมใช้งาน (฿90,000)", False), ("เงินสดคงเหลือ $210.16", True),
    ("ลดยอดซื้อตามเงินสดที่มี ยังขาดอีก 9,205.23 ดอลลาร์ จากยอดที่ต้องการ", True),
])
def test_order_amounts_must_not_be_called_cash(text, ok):
    report, _ = _advise([_holding("FUND", 100_000, "FUND", "safe")], {"safe": 100}, usd=210.16)
    assert validate_advisory_narrative_consistency({"conditional_dip_plan": [text]}, report)[0] is ok


def _heavy_gold():
    return _advise(
        [_holding("GOLD-99.99", 300_000, "GOLD", "safe"), _holding("ON", 100_000), _holding("BOND", 600_000, "BOND", "rest")],
        {"safe": 20, "growth": 20, "rest": 60},
    )[0]


@pytest.mark.parametrize(("text", "ok"), [
    ("URGENT_REDUCE: GOLD-99.99, ขายลด 9.7%", False), ("TRIM_OVERWEIGHT: GOLD-99.99, ขายลด 9.7%", True),
    ("[TRIM_OVERWEIGHT] GOLD-99.99 — ซ้ำซ้อนกับ ON", True), ("HOLD_WITHIN_BAND: ON ถือไว้", True),
    ("ACCUMULATE_ON_DIP รอราคาย่อ", True),
])
def test_action_labels_must_match_the_plan(text, ok):
    report = _heavy_gold()
    valid, errors = validate_advisory_narrative_consistency({"immediate_action_playbook": [text]}, report)
    assert valid is ok, errors


@pytest.mark.parametrize("corrects", [True, False])
def test_a_rejected_plan_is_corrected_once_before_the_fallback(monkeypatch, corrects):
    import validators.structured_output_retry as retry
    from agents.portfolio_synthesizer import invoke_portfolio_synthesizer
    from schemas.portfolio_advisory_schemas import PortfolioAdvisoryNarrativeDTO

    asked = []

    def answer(messages, **kwargs):
        asked.append(messages[1]["content"])
        label = "TRIM_OVERWEIGHT" if corrects and len(asked) == 2 else "URGENT_REDUCE"
        return PortfolioAdvisoryNarrativeDTO(immediate_action_playbook=[f"{label}: GOLD-99.99 ขายลดสัดส่วน"]), None

    monkeypatch.setattr(retry, "invoke_with_retry", answer)
    plan = invoke_portfolio_synthesizer(None, "{}", _heavy_gold())
    assert len(asked) == 2 and "Wrong Action Label on GOLD-99.99" not in asked[0] and "Wrong Action Label on GOLD-99.99" in asked[1]
    assert (plan.generated_by == "deterministic_fallback_engine") is not corrects
    assert plan.immediate_action_playbook[0].lstrip("[").startswith("TRIM_OVERWEIGHT")


def _buy_into_heavy_bucket(fund_value, **kwargs):
    """A stock with a buy signal in a bucket (target 20%) that also holds a fund."""
    return _advise(
        [_holding("AAA", 20_000), _holding("FUND-A", fund_value, "FUND"), _holding("S1", 1_000),
         _holding("BOND", 1_000_000 - 21_000 - fund_value - 100_000, "BOND", "safe")],
        {"growth": 20, "safe": 80}, thb=100_000, signals={"AAA": _signals("ACCUMULATE_NOW")}, **kwargs,
    )


def test_no_purchase_in_a_bucket_that_is_being_trimmed():
    report, h = _buy_into_heavy_bucket(300_000)
    assert h["FUND-A"].action_code.value == "TRIM_OVERWEIGHT"
    assert (h["AAA"].action_code.value, h["AAA"].lot_sizing) == ("HOLD_WITHIN_BAND", None)
    assert "รอลดถัง" in h["AAA"].action_rationale
    assert report.cash_plan.cash_thb_after_all_orders == 100_000


def test_a_purchase_does_not_fill_the_bucket_past_the_trim_level():
    _, free = _buy_into_heavy_bucket(100_000)
    _, tight = _buy_into_heavy_bucket(220_000)  # 24.1% held, sales start above 25%
    assert "ลดยอดซื้อ" not in free["AAA"].action_rationale
    assert 0 < tight["AAA"].lot_sizing.amount_thb <= 9_000 < free["AAA"].lot_sizing.amount_thb
    assert "เกินเป้ามากกว่า 5%" in tight["AAA"].action_rationale
    _, full = _buy_into_heavy_bucket(228_500)
    assert full["AAA"].lot_sizing is None and "ไม่มีที่ให้ซื้อเพิ่ม" in full["AAA"].action_rationale


@pytest.mark.parametrize("look_through", [None, NS(get_portfolio_look_through=lambda portfolio_id: 1 / 0)])
def test_advice_survives_when_fund_data_cannot_be_read(look_through):
    from application.portfolio.advisory_service import PortfolioAdvisoryService

    def down(*args, **kwargs):
        raise OSError("offline")

    portfolio = _portfolio([_holding("OPEN", 600_000, "FUND"), _holding("AAA", 300_000)], {"growth": 100}, thb=100_000)
    report = PortfolioAdvisoryService(
        portfolio_reader=NS(get_current_portfolio_state=lambda *a, **k: portfolio),
        macro_reader=NS(get_latest_macro_strategy=lambda: None, get_latest_sector_rotation=lambda: None),
        sidecar_reader=NS(get_all_equity_sidecars=dict), vault_port=None, synthesizer_port=None,
        look_through_service=look_through,
        fund_performance_service=NS(get_currency_groups=down, evaluate_held_funds_for_advisory=down),
    ).get_advisory_quant_report()
    assert report.risk_radar.fx_exposure_pct == {"THB": 40, "USD": 0, "UNCLEAR": 60}
    # Nobody asked to look inside the funds in the first case, so nothing is missing
    assert any(w.guardrail_code == "FUND_SECTORS_INCOMPLETE" for w in report.anomaly_warnings) is (look_through is not None)


def _sectors(*weights, coverage="100"):
    return NS(
        sector_exposure=[NS(sector_name=name, weight_pct=D(pct)) for name, pct in weights],
        coverage=LookThroughCoverage(sector_coverage=D(coverage)), holdings_exposure=[], top_overlapped_stocks=[], hidden_concentration_warnings=[],
    )


@pytest.mark.parametrize(("look_through", "crowded", "incomplete"), [
    (_sectors(("Information Technology", "23.0"), ("GOLD", "45"), ("Other", "40")), {}, False),
    (_sectors(("Information Technology", "31.2")), {"Information Technology": D("31.2")}, False),
    (_sectors(("Information Technology", "31.2"), coverage="60"), {"Information Technology": D("31.2")}, True),
    (None, {}, True),
])
def test_only_industries_count_as_crowded(look_through, crowded, incomplete):
    report, _ = _advise(
        [_holding("FUND-A", 600_000, "FUND"), _holding("GOLD-99.99", 400_000, "GOLD", "safe")], {"growth": 60, "safe": 40},
        look_through_summary=look_through,
    )
    assert report.risk_radar.sector_crowding == crowded
    assert any(w.guardrail_code == "FUND_SECTORS_INCOMPLETE" for w in report.anomaly_warnings) is incomplete


def test_direct_stocks_alone_can_crowd_an_industry():
    report, _ = _advise([_holding("AAA", 400_000), _holding("BOND", 600_000, "BOND", "safe")], {"growth": 40, "safe": 60})
    assert list(report.risk_radar.sector_crowding.values()) == [D("40.0")]
    assert not any(w.guardrail_code == "FUND_SECTORS_INCOMPLETE" for w in report.anomaly_warnings)


def test_currency_groups_add_up_to_the_whole_portfolio():
    report, _ = _advise(
        [_holding("USA", 200_000, usd=True), _holding("HEDGED", 200_000, "FUND"), _holding("OPEN", 100_000, "FUND"),
         _holding("MIXED", 100_000, "FUND"), _holding("NEW", 100_000, "FUND"), _holding("GOLD-99.99", 100_000, "GOLD", "safe"),
         _holding("THAI", 100_000)],
        {"growth": 80, "safe": 20}, thb=100_000,
        fund_currency_groups={"HEDGED": "THB", "OPEN": "FOREIGN_UNHEDGED", "MIXED": "UNCLEAR"},
    )
    split = report.risk_radar.fx_exposure_pct
    assert split == {"THB": 40, "USD": 20, "FOREIGN_UNHEDGED": 10, "UNCLEAR": 20, "GOLD": 10} and sum(split.values()) == 100


@pytest.mark.parametrize(("hedging", "at_risk", "group"), [
    ("HEDGED", True, "THB"), ("UNHEDGED", True, "FOREIGN_UNHEDGED"), ("VARIABLE", True, "UNCLEAR"),
    ("UNKNOWN", False, "THB"), ("UNKNOWN", None, None), ("UNKNOWN", True, None),
])
def test_currency_group_of_a_fund(hedging, at_risk, group):
    from core.portfolio.currency_exposure import currency_group_of_fund
    from core.portfolio.fund_performance_models import FundFacts

    assert currency_group_of_fund(FundFacts(fx_hedging=hedging, has_currency_risk=at_risk)) == group


def test_unreadable_funds_are_left_out_of_the_currency_groups():
    from application.portfolio.fund_performance_service import FundPerformanceService
    from core.portfolio.fund_performance_models import FundFacts

    def facts(fund_id):
        if fund_id == "DOWN":
            raise OSError("offline")
        return FundFacts(fx_hedging="UNHEDGED", has_currency_risk=True)

    port = NS(fetch_nav_history=lambda s: NS(fund_id=None if s == "NONE" else s), fetch_fund_facts=facts)
    service = FundPerformanceService(portfolio_reader=NS(get_current_portfolio_state=lambda **k: NS(holdings=[])), fund_port=port)
    assert service.get_currency_groups(["open", "DOWN", "NONE"]) == {"OPEN": "FOREIGN_UNHEDGED"}
    assert service.get_currency_groups([]) == {}


def test_only_waiting_purchases_are_offered_to_the_ai_as_such():
    def payload(fund_value):
        report, _ = _advise(
            [_holding("AAA", 20_000), _holding("FUND-A", fund_value, "FUND"), _holding("BOND", 880_000 - fund_value, "BOND", "safe")],
            {"growth": 20, "safe": 80}, thb=100_000, signals={"AAA": _signals("ACCUMULATE_ON_DIP", zone_max=9.0)},
        )
        built = build_advisory_llm_payload(report)
        return built["conditional_dip_symbols"], "buy_zone" in built["holdings_advisory"][0]

    assert payload(100_000) == (["AAA"], True)
    assert payload(300_000) == ([], False)  # the bucket is being trimmed, so nothing waits to be bought


def test_fallback_plan_tells_how_much_follows_foreign_money():
    from agents.portfolio_synthesizer import build_deterministic_fallback_narrative

    def risks(usd_value):
        report, _ = _advise(
            [_holding("USA", usd_value, usd=True), _holding("OPEN", 200_000, "FUND"), _holding("BOND", 800_000 - usd_value, "BOND", "safe")],
            {"growth": 40, "safe": 60}, fund_currency_groups={"OPEN": "FOREIGN_UNHEDGED"},
        )
        return " ".join(build_deterministic_fallback_narrative(report).risk_mitigation_and_hedging)

    assert "45.0% ขึ้นลงตามค่าเงินต่างประเทศ (ดอลลาร์ 25.0%, กองทุนที่ไม่ป้องกันค่าเงิน 20.0%)" in risks(250_000)
    assert "ขึ้นลงตามค่าเงิน" not in risks(150_000)


@pytest.mark.parametrize("stance", ["ACCUMULATE_NOW", "BREAKOUT_BUY"])
def test_a_buy_signal_above_its_zone_becomes_a_plan_to_buy_lower(stance):
    def advice(price_zone_max, stage="STAGE_2_MARKUP"):
        signals = {"AAA": _signals(stance, zone_max=price_zone_max)}
        signals["AAA"]["quant_signals"]["tactical_setup"]["price_stage"] = stage
        return _advise([_holding("AAA", 50_000)], {"growth": 50, "cash": 50}, thb=950_000, signals=signals)[1]["AAA"]

    inside, above = advice(10.0), advice(9.0)
    assert (inside.action_code.value, inside.is_immediate_execution) == (stance, True)
    assert (above.action_code.value, above.is_immediate_execution) == ("ACCUMULATE_ON_DIP", False)
    assert above.lot_sizing.estimated_execution_price_native == 9  # sized at the zone, not today's price
    assert advice(9.0, stage="STAGE_4_MARKDOWN").action_code.value == "HOLD_WITHIN_BAND"


@pytest.mark.parametrize("stance", ["ACCUMULATE_NOW", "BREAKOUT_BUY", "ACCUMULATE_ON_DIP"])
@pytest.mark.parametrize("zone_max", [9.0, 11.0])
def test_no_buy_of_any_kind_while_much_money_is_outside_every_bucket(stance, zone_max):
    def advice(unassigned):
        holdings = [_holding("AAA", 50_000), _holding("LOOSE", unassigned, bucket=None)]
        signals = {"AAA": _signals(stance, zone_max=zone_max)}
        return _advise(holdings, {"growth": 50, "cash": 50}, thb=950_000 - unassigned, signals=signals)[1]["AAA"]

    held = advice(200_000)
    assert (held.action_code.value, held.lot_sizing) == ("HOLD_WITHIN_BAND", None)
    assert "ยังไม่จัดเข้าถังมีอยู่ 20.0%" in held.action_rationale
    assert advice(40_000).action_code.value != "HOLD_WITHIN_BAND"  # 4% is small enough to ignore
