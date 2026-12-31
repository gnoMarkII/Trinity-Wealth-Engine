"""Made-up portfolios that together reach every rule of the portfolio advice.

What each of them is told is kept in ``tests/fixtures/portfolio_advice.json``. After a rule was changed on purpose, write
it again with ``python -m tests.unit.portfolio.advice_cases`` and read the difference before keeping it.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime
from decimal import Decimal
from enum import Enum
import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Callable, Iterator
from unittest.mock import patch

from core.equity_analytics.analysis_view import AnalysisView, OwnValuation, WarningSign
from core.portfolio.stock_cap import StockCap
from core.portfolio_advisory import guardrails
from core.portfolio_advisory.engine import evaluate_portfolio_advisory

KEPT = Path(__file__).resolve().parents[2] / "fixtures" / "portfolio_advice.json"
TODAY = "2026-12-16"  # a Wednesday
FX = 35.0
CORE_AND_CASH = {"core": 80, "cash": 20}


class _Today(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 16, 12, tzinfo=tz)


def held(symbol: str, value: float, kind: str = "Stock", bucket: str | None = "core", usd: bool = False, price: float = 10.0, **more: Any) -> NS:
    worth = FX if usd else 1
    return NS(**{
        "symbol": symbol, "company_name": f"{symbol} Co", "asset_type": kind, "bucket_id": bucket, "status": "active",
        "market": "US" if usd else "TH", "units": value / (price * worth), "market_value_thb": value,
        "current_price_usd": price if usd else None, "current_price_thb": price * worth, "unrealized_pnl_percent": 5.0,
        "price_as_of": TODAY, **more,
    })


def baht(value: float, bucket: str | None = "cash") -> NS:
    return NS(symbol="CASH_THB", asset_type="cash_thb", bucket_id=bucket, units=value, market_value_thb=value)


def dollars(value: float, bucket: str | None = "cash") -> NS:
    return NS(symbol="CASH_USD", asset_type="cash_usd", bucket_id=bucket, units=value, market_value_usd=value)


def portfolio(*holdings: NS, targets: dict[str, float] | None = None, rate: float | None = FX, **more: Any) -> NS:
    return NS(
        holdings=list(holdings), summary=NS(usd_thb_rate=rate, **more),
        allocation_targets=[NS(bucket_id=b, name=b.title(), target_percent=t) for b, t in (targets or CORE_AND_CASH).items()],
    )


def study(stance: str | None = "HOLD_WAIT", core: str | None = "7.0", business: str | None = "7.0", *, market: str = "TH", ticker: str = "", **more: Any) -> AnalysisView:
    numbers = {"price", "stop_loss", "buy_zone_min", "buy_zone_max", "beta", "volatility_pct", "daily_traded_value"}
    values = {name: Decimal(value) if name in numbers else value for name, value in more.items()}
    decimal = lambda value: None if value is None else Decimal(value)  # noqa: E731
    return AnalysisView(ticker=ticker, market=market, action_stance=stance, core_conviction=decimal(core), business_conviction=decimal(business), **values)


def studies(**by_symbol: AnalysisView) -> dict[str, AnalysisView]:
    return {symbol: dataclasses.replace(view, ticker=view.ticker or symbol) for symbol, view in by_symbol.items()}


def worth(target: str) -> OwnValuation:
    return OwnValuation(Decimal("20"), Decimal(target), "dcf", True)


BUY = {"price_stage": "STAGE_2_MARKUP", "buy_zone_min": "8", "buy_zone_max": "11"}
HIGH = {"price_stage": "STAGE_2_MARKUP", "buy_zone_min": "7", "buy_zone_max": "9"}
SAVINGS = held("RMFA", 830_000, "RMF", "savings")
FALLING = {"price_stage": "STAGE_4_MARKDOWN"}
OWN_CAP = StockCap(Decimal("10"), True)
THREE_BUCKETS = {"core": 50, "growth": 30, "cash": 20}


def _buyers(**by_symbol: str) -> dict[str, AnalysisView]:
    return studies(**{symbol: study("ACCUMULATE_NOW", core, "8.0", **BUY) for symbol, core in by_symbol.items()})


def _quadrant_rows() -> list[Any]:
    return [
        {"ticker": "XLK", "quadrant": "Leading"},
        {"ticker": "XLE", "current": {"quadrant": "Lagging"}},
        {"ticker": "XLF", "history": {"weekly": [{"quadrant": "Leading"}, {"quadrant": "Improving"}]}},
        {"ticker": "XLV", "history": [{"quadrant": "Weakening"}]},
        {"ticker": "XLK", "quadrant": "Leading"},
        {"ticker": "XLU"},
    ]


def _macro(day: str = "2026-12-10", **more: Any) -> dict[str, Any]:
    return {"evaluated_at": day, "overall_regime": "Slow growth", "sector_analysis": {
        "leading_sectors": ["Industrials"], "lagging_sectors": ["Real Estate"]}, **more}


def _in_drawdown(current: float, **more: Any) -> dict[str, Any]:
    """Four signals to buy: in and outside the core, with a high and a low conviction."""
    return {
        "portfolio_state": portfolio(
            held("AAA", 60_000), held("BBB", 60_000), held("CCC", 60_000, bucket="growth"), held("DDD", 60_000), baht(760_000),
            targets=THREE_BUCKETS),
        "equity_sidecars": studies(
            AAA=study("ACCUMULATE_NOW", "9.0", **BUY), BBB=study("ACCUMULATE_NOW", "7.6", **BUY),
            CCC=study("BREAKOUT_BUY", "9.0", **BUY), DDD=study("ACCUMULATE_ON_DIP", None, **HIGH)),
        "peak_nav_thb": Decimal("1000000"), "flow_adjusted_current_nav_thb": Decimal(current), **more,
    }


def _cases() -> Iterator[tuple[str, dict[str, Any]]]:
    yield "nothing at all", {"portfolio_state": portfolio()}
    yield "a rate that cannot be right, and no dollars", {"portfolio_state": portfolio(held("AAA", 100_000), rate=3.5)}
    yield "dollars without a rate", {"portfolio_state": portfolio(
        held("OLD", 1_000, usd=True, status="inactive"), held("SOLD", 0, usd=True), baht(1_000), dollars(10), held("AAA", 1_000), held("USA", 1_000, usd=True),
        NS(symbol="BROKER", asset_type="Cash", currency="USD", units=200), NS(symbol="DEPOSIT", asset_type="Cash", currency="THB", units=9_000), rate=None)}
    yield "only cash, of every kind", {"portfolio_state": portfolio(
        baht(100_000), dollars(1_000), baht(50_000, None), dollars(500, None),
        NS(symbol="BROKER", asset_type="Cash", currency="USD", bucket_id="core", units=200, market_value_usd=200),
        NS(symbol="DEPOSIT", asset_type="Cash", currency="THB", bucket_id="core", units=9_000, market_value_thb=9_000))}
    yield "cash known only as a sum, the rate from another place, and holdings that are gone", {"portfolio_state": NS(
        holdings=[held("AAA", 300_000, usd=True), held("OLD", 1, status="archived"), held("SOLD", 0)],
        summary=NS(cash_balance_thb=200_000), fx_rates={"USD_THB": 34.5},
        buckets=[{"id": "core", "name": "Core", "target_percent": 60}, {"id": "", "target_percent": 10}])}
    yield "no targets", {"portfolio_state": NS(holdings=[held("AAA", 90_000), baht(10_000)], summary=None, fx_rates=None)}

    yield "stocks nobody studied", {"portfolio_state": portfolio(
        held("LOSS", 100_000, unrealized_pnl_percent=-22.0), held("SMALL", 20_000), held("PLAIN", 130_000),
        held("NEW", 140_000, unrealized_pnl_percent=None), held("OTHER", 120_000), baht(490_000))}
    yield "signals to buy today", {"portfolio_state": portfolio(
        held("AAA", 50_000), held("BBB", 140_000), held("USA", 60_000, usd=True), baht(400_000), dollars(10_000)),
        "equity_sidecars": studies(
            AAA=study("ACCUMULATE_NOW", "8.5", "8.0", valuation=worth("13"), beta="1.10", volatility_pct="31.5", daily_traded_value="50000000", **BUY),
            BBB=study("BREAKOUT_BUY", "7.5", "8.0", beta="0.80", daily_traded_value="20000", **BUY),
            USA=study("ACCUMULATE_NOW", "7.0", market="US", volatility_pct="45", **BUY))}
    yield "signals to buy when the price is above the zone", {"portfolio_state": portfolio(
        held("AAA", 50_000), held("BBB", 140_000), held("CCC", 90_000), held("ETF", 40_000, "ETF", usd=True), baht(680_000)),
        "equity_sidecars": studies(
            AAA=study("ACCUMULATE_NOW", **HIGH), BBB=study("BREAKOUT_BUY", **HIGH), CCC=study("ACCUMULATE_ON_DIP"),
            ETF=study("ACCUMULATE_ON_DIP", market="US", **BUY))}
    yield "stocks that fall", {"portfolio_state": portfolio(
        held("SIGN", 100_000), held("STOP", 100_000), held("SELL", 100_000), held("WEAK", 100_000), held("POOR", 100_000),
        held("ABOVE", 100_000), held("NOSTOP", 100_000), held("FUND", 60_000, "Mutual_Fund"), baht(240_000)),
        "equity_sidecars": studies(
            SIGN=study(warning_signs=(
                WarningSign("STOP_LOSS_1", "Price", Decimal("11")), WarningSign("X", "Support 2", Decimal("12")),
                WarningSign("STOP_LOSS_3", "Price", Decimal("9")), WarningSign("GROWTH", "Revenue", Decimal("20")), WarningSign("STOP_LOSS", "Price", None))),
            STOP=study(stop_loss="10.5"), SELL=study("REDUCE"), WEAK=study(core="4.0", **FALLING), POOR=study(core=None, business="3.0", **FALLING),
            ABOVE=study("ACCUMULATE_NOW", stop_loss="9.5", **FALLING), NOSTOP=study(**FALLING), FUND=study(core="6.0", **FALLING))}

    over_cap = portfolio(
        held("WINNER", 180_000), held("GIANT", 260_000), held("PLAIN", 170_000), held("LOSER", 160_000, unrealized_pnl_percent=-4.0),
        held("REIT", 60_000, "REIT"), baht(170_000))
    champions = studies(WINNER=study(business="8.5"), GIANT=study(business="9.0"), PLAIN=study(business="7.9"), LOSER=study(business="9.0"))
    yield "stocks above the cap", {"portfolio_state": over_cap, "equity_sidecars": champions}
    yield "stocks above the investor's own cap", {"portfolio_state": over_cap, "equity_sidecars": champions, "stock_cap": OWN_CAP}

    yield "money that may not be sold", {"portfolio_state": portfolio(
        held("RMFA", 200_000, "RMF"), held("SSFA", 100_000, "SSF", price_as_of=None), held("PVD_X", 300_000, "PVD", price_as_of="2026-09-30"),
        held("COOP", 200_000, "Coop", price_as_of=None), held("ESG", 100_000, "ThaiESG"), baht(100_000))}
    yield "prices that are too old", {"portfolio_state": portfolio(
        held("NODAY", 100_000, price_as_of=None), held("OLD", 100_000, price_as_of="2026-11-30"), held("BROKEN", 100_000, price_as_of="2026-12-01"),
        held("SIGN", 100_000, price_as_of="2026-12-01"), held("ODD", 100_000, price_as_of="yesterday"), held("BEHIND", 100_000, price_as_of="2026-12-11"),
        held("USA", 100_000, usd=True, price_as_of="2026-12-12"), baht(300_000)),
        "equity_sidecars": studies(
            BROKEN=study(stop_loss="11"), SIGN=study(warning_signs=(WarningSign("STOP_LOSS", "Price", Decimal("11")),)),
            BEHIND=study(analysis_date="2026-12-16"), OLD=study("ACCUMULATE_NOW", **BUY))}
    yield "prices that cannot be used", {"portfolio_state": portfolio(
        held("NOPRICE", 0, units=100, current_price_thb=None), held("SPLIT", 200_000), held("GOOD", 100_000), baht(100_000)),
        "equity_sidecars": studies(SPLIT=study(price="100", volatility_pct="40"), GOOD=study(price="11"))}

    yield "two funds above the target of their bucket", {"portfolio_state": portfolio(
        held("FUNDA", 250_000, "Mutual_Fund", "growth"), held("FUNDB", 220_000, "Mutual_Fund", "growth"), held("FUNDC", 20_000, "Mutual_Fund", "growth"),
        held("AAA", 60_000, bucket="growth"), baht(450_000), targets=THREE_BUCKETS), "equity_sidecars": _buyers(AAA="8.0"),
        "fund_currency_groups": {"FUNDA": "FOREIGN_UNHEDGED", "FUNDB": "THB"}}
    yield "two funds above the target, one far too large", {"portfolio_state": portfolio(
        held("FUNDA", 420_000, "Mutual_Fund", "growth"), held("FUNDB", 180_000, "Mutual_Fund", "growth"), held("AAA", 150_000), baht(250_000),
        targets=THREE_BUCKETS)}
    yield "a fund above the target next to a stock that is sold", {"portfolio_state": portfolio(
        held("FUNDA", 190_000, "Mutual_Fund", "growth"), held("AAA", 180_000, bucket="growth"), held("BBB", 100_000), baht(530_000), targets=THREE_BUCKETS),
        "equity_sidecars": studies(AAA=study("REDUCE"))}
    yield "a fund and gold above 30% in a bucket that has room", {"portfolio_state": portfolio(
        held("FUNDA", 330_000, "Mutual_Fund"), held("GOLD-99.99", 310_000, "Gold", price=70_000.0), baht(360_000))}
    yield "funds in buckets below and near their target", {"portfolio_state": portfolio(
        held("FUNDA", 200_000, "Mutual_Fund"), held("BONDS", 280_000, "Bond", "growth"), held("USAETF", 50_000, "ETF", "growth", usd=True), baht(470_000),
        targets=THREE_BUCKETS)}

    yield "too much outside the buckets", {"portfolio_state": portfolio(
        held("AAA", 40_000), held("LOST", 200_000, bucket=None), held("BLANK", 10_000, bucket="  "), held("ELSE", 50_000, bucket="nowhere"), baht(700_000)),
        "equity_sidecars": _buyers(AAA="9.0", LOST="8.0")}
    yield "a bucket with little room left for buys", {"portfolio_state": portfolio(
        held("AAA", 140_000, bucket="growth"), held("BBB", 140_000, bucket="growth"), held("CCC", 35_000, bucket="growth"), baht(685_000), targets=THREE_BUCKETS),
        "equity_sidecars": _buyers(AAA="7.0", BBB="8.0", CCC="9.0")}
    yield "not enough baht", {"portfolio_state": portfolio(
        held("AAA", 40_000), held("BBB", 40_000), held("CCC", 40_000), SAVINGS, baht(31_000)), "equity_sidecars": _buyers(AAA="9.0", BBB="8.0", CCC="7.0")}
    yield "not enough dollars", {"portfolio_state": portfolio(
        held("USA", 60_000, usd=True), held("USB", 60_000, usd=True), held("USC", 50_000, usd=True), SAVINGS, baht(40_000), dollars(100)),
        "equity_sidecars": studies(
            USA=study("ACCUMULATE_NOW", "9.0", market="US", **BUY), USB=study("ACCUMULATE_ON_DIP", "8.0", market="US", **HIGH),
            USC=study("ACCUMULATE_ON_DIP", "7.0", market="US", **HIGH))}
    yield "no money to buy", {"portfolio_state": portfolio(held("AAA", 40_000), held("USA", 40_000, usd=True), SAVINGS), "equity_sidecars": studies(
        AAA=study("ACCUMULATE_NOW", "9.0", **BUY), USA=study("ACCUMULATE_NOW", "9.0", market="US", **BUY))}

    funds = NS(
        top_overlapped_stocks=[
            NS(ticker="AAA", total_weight_pct=Decimal("9"), direct_weight_pct=Decimal("8"), source_funds=[("FUNDA", 1)], is_cap_breached=False),
            NS(ticker="BBB", total_weight_pct=Decimal("16"), direct_weight_pct=Decimal("5"), source_funds=[("FUNDA", 11)], is_cap_breached=True)],
        sector_exposure=[NS(sector_name="Technology", weight_pct=41), NS(sector_name="Cash", weight_pct=50)],
        coverage=NS(sector_coverage=60), hidden_concentration_warnings=["BBB"])
    near_cap = portfolio(held("AAA", 80_000), held("BBB", 50_000), held("DDD", 99_900), held("FUNDA", 300_000, "Mutual_Fund"), baht(470_100))
    signals = _buyers(AAA="9.0", BBB="8.0", DDD="7.0")
    yield "buys up to the cap, with what the funds hold", {
        "portfolio_state": near_cap, "equity_sidecars": signals, "look_through_summary": funds, "stock_cap": OWN_CAP}
    yield "the same without a look into the funds", {
        "portfolio_state": near_cap, "equity_sidecars": signals, "looks_through_funds": False, "stock_cap": OWN_CAP}
    yield "funds that show everything", {
        "portfolio_state": near_cap, "look_through_summary": {
            "holdings_exposure": [{"ticker": "AAA", "total_weight_pct": 31, "direct_weight_pct": 31}, {"ticker": "GLD", "total_weight_pct": 12, "asset_type": "GOLD"}],
            "sector_exposure": [{"sector_name": "Energy", "weight_pct": 12}], "coverage": {"sector_coverage": 99.5}}, "stock_cap": OWN_CAP}

    for tier, nav in (("a little", 910_000), ("much", 870_000), ("very much", 800_000)):
        yield f"a portfolio that lost {tier}", _in_drawdown(nav)
    yield "a loss that is known from the summary", {"portfolio_state": portfolio(
        held("AAA", 60_000), baht(40_000), flow_adjusted_peak_nav_thb=Decimal("110000"), flow_adjusted_nav_thb="100000")}
    yield "a highest value that cannot be right", {"portfolio_state": portfolio(baht(1_000)), "peak_nav_thb": Decimal("-1")}
    yield "a large loss with the defence switched off", _in_drawdown(800_000, enable_drawdown_defense=False)

    sectors = portfolio(
        held("TECH", 100_000, sector="Technology"), held("OIL", 330_000, sector="Energy"), held("BANK", 90_000), held("DRUG", 90_000, sector="Healthcare"),
        held("RAIL", 90_000, sector="Industrials"), held("MALL", 90_000, sector="Real Estate"), held("SOAP", 90_000, sector="Consumer Defensive"), baht(120_000))
    known = studies(BANK=study(sector="Financial Services"), OIL=study())
    yield "the economy and every sector", {"portfolio_state": sectors, "equity_sidecars": known, "macro_direction": _macro(
        focus_themes=["AI"], conviction_level="HIGH"), "sector_rotation_snapshot": {"as_of_date": "2026-12-15", "rows": _quadrant_rows()},
        "cached_narrative": {"text": "from before"}}
    yield "an old view of the economy, and no studies", {"portfolio_state": sectors, "macro_direction": _macro("2026-11-01"),
        "sector_rotation_snapshot": NS(as_of_date="2026-12-15", snapshot_id="s1", rows=[NS(ticker="XLK", history={"daily": [{"quadrant": "Lagging"}]})])}
    yield "a view of the economy from the future", {"portfolio_state": sectors, "macro_direction": _macro("2027-03-01"), "equity_sidecars": known}
    yield "a view of the economy without a day or sectors", {"portfolio_state": sectors, "macro_direction": {"evaluated_at": "soon"}, "equity_sidecars": known}

    yield "ten equal stocks", {"portfolio_state": portfolio(*(held(f"S{i}", 80_000) for i in range(10)), baht(200_000))}
    yield "six stocks", {"portfolio_state": portfolio(*(held(f"S{i}", 100_000) for i in range(6)), baht(400_000))}
    yield "one name in two markets, and one stock twice", {"portfolio_state": portfolio(
        held("ABC", 100_000), held("ABC", 100_000, usd=True), held("DEF.BK", 60_000), held("DEF", 50_000), held("XYZ", 50_000), baht(640_000)),
        "equity_sidecars": {
            "def.bk": study("ACCUMULATE_NOW", ticker="DEF", price="50", market="US"), "ABC": study("ACCUMULATE_NOW", market="US", ticker="ABC", **BUY), "DEF.BK": study("ACCUMULATE_NOW", ticker="DEF.BK", **BUY),
            "OTHER": study("REDUCE", ticker="XYZ", market="US"), "XYZ": study("REDUCE", ticker="QQQ")}}


CASES = dict(_cases())


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): plain for key, item in value.items() if (plain := _plain(item)) not in (None, [], {}, False)}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value) if isinstance(value, Decimal) else value


def advice(name: str, evaluate: Callable[..., Any] = evaluate_portfolio_advisory) -> dict[str, Any]:
    """What the portfolio is told, on a fixed day; what is empty and what only repeats the question is left out."""
    with patch.object(guardrails, "datetime", _Today):
        try:
            told = _plain(evaluate(**CASES[name]))
        except ValueError as refusal:
            return {"refused": str(refusal)}
    for item in told["holdings_advisory"] if "holdings_advisory" in told else ():
        for name_of_input in ("asset_name", "asset_type", "bucket_id"):
            item.pop(name_of_input, None)
    return {key: value for key, value in told.items() if key not in ("evaluated_at", "look_through_summary", "macro_regime_summary")}


if __name__ == "__main__":
    text = json.dumps({name: advice(name) for name in CASES}, ensure_ascii=False, indent=1)
    KEPT.write_text(text + "\n", encoding="utf-8", newline="\n")
