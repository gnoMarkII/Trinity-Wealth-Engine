"""Made-up companies and price charts that reach every rule of the forward DCF, the sector figures and the price levels.

Write the kept answers again (only when a figure is meant to change):
    .venv\\Scripts\\python -m tests.unit.market.stock_figure_cases
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Tuple

import pandas as pd

from schemas.macro_schemas import MarketObservable
from scripts.equity_replay import outside_swapped
from tools.market import dcf_valuation, sector_kpi_engine, technical
from tools.market.financial_autopsy import FinancialAutopsyPeriod

KEPT = Path(__file__).resolve().parents[2] / "fixtures/stock_figures.json"
NOW = datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc)  # a Wednesday, New York is open and Bangkok is closed
Case = Tuple[str, Dict[str, Any]]


def seen(key: str, value: Any, day: str = "2026-12-15", *, valid: bool = True, indicator: str = "", **more: Any) -> MarketObservable:
    return MarketObservable(
        observable_id=key, asset_bucket="fixed_income", region="US", indicator=indicator or key, value=str(value), unit="%",
        observed_at=day, source_file="made_up.md", is_valid=valid, **more,
    )


def registry(*things: MarketObservable) -> Dict[str, MarketObservable]:
    return {thing.observable_id: thing for thing in things}


US = registry(seen("obs_us_dgs10", "4.2", indicator="DGS10"), seen("obs_us_damodaran_erp", "4.4"), seen("obs_erp_gspc", "0.6"))
TH = registry(seen("obs_th_gov_yield_10y", "2.4"), seen("obs_th_crp", "2.1"), seen("obs_us_damodaran_erp", "4.4"))


def company(**changes: Any) -> Dict[str, Any]:
    ordinary = dict(
        ticker="MADEUP", market="US", current_price=100.0, beta=1.1, fcf_per_share=5.0, market_cap=50e9, total_debt=8e9,
        interest_expense=4e8, tax_rate=0.21, fcf_cagr_3y=9.0, macro_registry=US, cash_and_equivalents=3e9, ebit=4e9,
        depreciation=9e8, consensus_revenue_growth_pct=8.0,
    )
    return {**ordinary, **changes}


def _companies() -> Iterator[Case]:
    yield "ordinary", company()
    yield "bank", company(sector="Financial Services")
    yield "burns cash", company(fcf_per_share=-1.0)
    yield "no beta", company(beta=None)
    yield "beta given from outside", company(beta=None, cost_of_equity_beta_override=0.93)
    yield "no price", company(current_price=0)
    yield "nothing known about the economy", company(macro_registry={})
    yield "old interest rate", company(macro_registry={**US, **registry(seen("obs_us_dgs10", "4.2", "2026-11-20", indicator="DGS10"))})
    yield "interest rate of tomorrow", company(macro_registry={**US, **registry(seen("obs_us_dgs10", "4.2", "2026-12-20", indicator="DGS10"))})
    yield "old risk premium", company(macro_registry={**US, **registry(seen("obs_us_damodaran_erp", "4.4", "2026-10-01"))})
    yield "expensive market", company(macro_registry={**US, **registry(seen("obs_erp_gspc", "-1.4"))})
    yield "market gap is no number", company(macro_registry={**US, **registry(seen("obs_erp_gspc", "n/a"))})
    yield "market gap is not valid", company(macro_registry={**US, **registry(seen("obs_erp_gspc", "-1", valid=False))})
    yield "negative risk premium", company(macro_registry={**US, **registry(seen("obs_us_damodaran_erp", "-0.5"))})
    yield "tiny risk premium", company(beta=0.1, macro_registry={**US, **registry(seen("obs_us_damodaran_erp", "0.1"), seen("obs_us_dgs10", "1.0", indicator="DGS10"))})
    low = registry(seen("obs_us_damodaran_erp", "0.1"), seen("obs_us_dgs10", "1.0", indicator="DGS10"))
    yield "capital costs less than the far growth", company(total_debt=200e9, interest_expense=1e9, ebit=20e9, tax_rate=0.6, macro_registry=low)
    yield "capital costs little more than the far growth", company(total_debt=0, macro_registry=registry(seen("obs_us_damodaran_erp", "0.1"), seen("obs_us_dgs10", "3.0", indicator="DGS10")))
    yield "negative interest", company(macro_registry={**US, **registry(seen("obs_us_dgs10", "-0.5", indicator="DGS10"))})
    yield "all rates impossible", company(tax_rate=85, macro_registry=registry(seen("obs_us_dgs10", "42", indicator="DGS10"), seen("obs_us_damodaran_erp", "44")))
    yield "thai", company(ticker="MADEUP.BK", market="TH", tax_rate=20, macro_registry=TH)
    yield "thai without local figures", company(market="TH", tax_rate=0, macro_registry={})
    yield "thai figures are no numbers", company(market="TH", macro_registry=registry(seen("obs_th_gov_yield_10y", "n/a"), seen("obs_th_crp", "?")))
    yield "no tax, american", company(tax_rate=0)
    yield "no tax, foreign", company(tax_rate=0, is_us_domestic=False)
    yield "no debt", company(total_debt=0, interest_expense=None)
    yield "neither debt nor cash", company(total_debt=0, cash_and_equivalents=0)
    yield "interest not told", company(interest_expense=None)
    yield "interest far too high for the debt", company(interest_expense=2e9)
    yield "old cheap debt", company(interest_expense=2e8, ebit=5e8)
    yield "coverage from the year of the interest", company(interest_period_ebit=9e8)
    yield "no operating profit told", company(ebit=None)
    yield "no write-downs told", company(depreciation=None)
    yield "loss before write-downs", company(ebit=-2e9)
    yield "partners own a part", company(minority_interest=2e9)
    yield "growth from profit per share", company(consensus_revenue_growth_pct=None, forward_eps=6.0, trailing_eps=5.2)
    yield "profit per share near zero", company(consensus_revenue_growth_pct=None, forward_eps=6.0, trailing_eps=0.005)
    yield "growth unknown", company(consensus_revenue_growth_pct=None, fcf_cagr_3y=None)
    yield "shrinks", company(consensus_revenue_growth_pct=-6.0, fcf_cagr_3y=-12.0)
    yield "shrinks fast", company(consensus_revenue_growth_pct=-60.0, fcf_cagr_3y=40.0)
    yield "grows very fast", company(consensus_revenue_growth_pct=90.0, fcf_cagr_3y=80.0)
    yield "worth nothing after its debt", company(total_debt=300e9, interest_expense=1e9, fcf_per_share=0.2)
    yield "cheap", company(current_price=20.0, market_cap=10e9)
    yield "fair", company(current_price=112.0, market_cap=56e9)


def year(end: str = "2025-12-31", **figures: Any) -> FinancialAutopsyPeriod:
    ordinary = dict(
        total_revenue=1000.0, net_income=180.0, stockholders_equity=900.0, total_assets=6000.0, gross_profit=560.0, inventory=70.0,
        operating_cash_flow=300.0, capital_expenditure=-90.0, free_cash_flow=210.0, dividends_paid=-120.0, operating_income=230.0,
        ebit=236.0, period_type="annual",
    )
    return FinancialAutopsyPeriod(fiscal_period_end=end, **{**ordinary, **figures})


NOTHING = dict.fromkeys(
    ("total_revenue", "net_income", "stockholders_equity", "total_assets", "gross_profit", "inventory", "operating_cash_flow",
     "capital_expenditure", "free_cash_flow", "dividends_paid", "operating_income", "ebit"))
WEAK = dict(
    net_income=20.0, stockholders_equity=300.0, total_assets=9000.0, gross_profit=200.0, inventory=700.0, operating_cash_flow=150.0,
    capital_expenditure=-600.0, free_cash_flow=20.0, dividends_paid=-400.0, operating_income=30.0, ebit=30.0,
)
MIDDLE = dict(
    net_income=230.0, stockholders_equity=2000.0, total_assets=25000.0, gross_profit=450.0, inventory=130.0, operating_cash_flow=270.0,
    capital_expenditure=-280.0, free_cash_flow=130.0, dividends_paid=-255.0, operating_income=120.0, ebit=130.0,
)
SECTORS = ("Banks", "Semiconductors", "Real Estate", "Software", "Consumer Goods", "Energy", "Healthcare")


def _reports() -> Iterator[Case]:
    before = year("2024-12-31", total_revenue=800.0)
    last_months = dict(end="2026-09-30", period_type="ttm", total_revenue=1300.0, gross_profit=800.0, free_cash_flow=390.0)
    for sector in SECTORS:
        yield f"{sector}: strong", dict(sector=sector, periods=[year(), before])
        yield f"{sector}: middle", dict(sector=sector, periods=[before, year(**MIDDLE)])
        yield f"{sector}: weak", dict(sector=sector, periods=[year(**WEAK)])
        yield f"{sector}: nothing told", dict(sector=sector, periods=[year(**NOTHING)])
        yield f"{sector}: no sales", dict(sector=sector, periods=[year(total_revenue=0.0, stockholders_equity=-5.0, total_assets=0.0, operating_cash_flow=-1.0)])
        yield f"{sector}: last twelve months", dict(sector=sector, periods=[year(), before], ttm_period=year(**last_months))
        yield f"{sector}: last twelve months without details", dict(sector=sector, periods=[year(), before], ttm_period=year("2026-09-30", **{**NOTHING, "period_type": "ttm"}))
        yield f"{sector}: only the last twelve months", dict(sector=sector, periods=[], ttm_period=year(**last_months))
    yield "no report", dict(sector="Software", periods=[])
    yield "no report, no sector", dict(sector="", periods=[], industry="Boats")
    yield "nothing but the industry", dict(sector="", periods=[year(period_type=None)], industry="Boats")
    yield "neither sector nor industry", dict(sector="", periods=[year(operating_income=None)])
    yield "gross profit not filed", dict(sector="Software", periods=[year(), before], ttm_period=year(**{**last_months, "gross_profit": None, "source": "sec"}))
    yield "gross profit not told by Yahoo", dict(sector="Software", periods=[year(), before], ttm_period=year(**{**last_months, "gross_profit": None}))
    yield "gross profit is not finite", dict(sector="Semiconductors", periods=[year(gross_profit=float("inf"))])
    yield "quarters between the years", dict(sector="Software", periods=[year("2026-03-31", period_type="quarterly", total_revenue=300.0), year(), before])


def chart(*closes: float, last_day: str = "2026-12-15", spread: float = 1.0, volume: Any = 1_000_000) -> pd.DataFrame:
    days = pd.bdate_range(end=last_day, periods=len(closes))
    volumes = volume if isinstance(volume, list) else [volume] * len(closes)
    return pd.DataFrame(
        {"Open": closes, "High": [c + spread for c in closes], "Low": [c - spread for c in closes], "Close": closes, "Volume": volumes},
        index=days,
    )


def line(start: float, end: float, days: int) -> list[float]:
    return [round(start + (end - start) * i / (days - 1), 4) for i in range(days)]


def _charts() -> Iterator[Case]:
    flat = [100 + (i % 7) for i in range(250)]
    busy = [1_000_000] * 249 + [2_400_000]
    yield "too few days", dict(price_history_df=chart(*line(90, 100, 12)))
    yield "price moves between two levels", dict(price_history_df=chart(*flat))
    yield "rises all year", dict(price_history_df=chart(*line(60, 140, 250)))
    yield "falls all year", dict(price_history_df=chart(*line(140, 60, 250)))
    yield "falls after a rise", dict(price_history_df=chart(*line(60, 140, 225), *line(139, 112, 25)))
    yield "rises after a fall", dict(price_history_df=chart(*line(140, 60, 225), *line(61, 88, 25)))
    yield "listed this spring, rises", dict(price_history_df=chart(*line(60, 90, 120)))
    yield "listed this spring, falls", dict(price_history_df=chart(*line(90, 60, 120)))
    yield "listed last month", dict(price_history_df=chart(*line(60, 66, 30)))
    yield "never moves", dict(price_history_df=chart(*[50.0] * 250, spread=0.0))
    yield "costs almost nothing", dict(price_history_df=chart(*[0.05, 0.06] * 125, spread=0.01))
    for price in (70, 98, 99.5, 101.5, 104, 106.2, 106.5, 106.8, 107, 107.6, 108.5, 109, 110.5, 111, 130):
        yield f"between two levels, price {price}", dict(price_history_df=chart(*flat, volume=busy), current_price=float(price))
    yield "breaks out on a quiet day", dict(price_history_df=chart(*flat), current_price=107.6)
    yield "breaks out, volume not told", dict(price_history_df=chart(*flat).drop(columns="Volume"), current_price=107.6)
    yield "nothing was traded", dict(price_history_df=chart(*flat, volume=0), current_price=107.6)
    yield "one day of volume", dict(price_history_df=chart(*flat, volume=[None] * 249 + [5]), current_price=107.6)
    yield "a week of volume", dict(price_history_df=chart(*flat, volume=[None] * 243 + [5, 6, 7, 5, 6, 7, 20]), current_price=107.6)
    yield "today is not over", dict(price_history_df=chart(*flat, volume=busy, last_day="2026-12-16"), current_price=107.6)
    yield "today is over in Bangkok", dict(price_history_df=chart(*flat, volume=busy, last_day="2026-12-16"), current_price=107.6, market="TH")
    yield "all lows near the price", dict(price_history_df=chart(*[100.0] * 250, spread=0.5))
    yield "average a little above the price", dict(price_history_df=chart(*[100.5] * 240, *[100.0] * 10, spread=0.1))
    yield "far above every price", dict(price_history_df=chart(*flat), current_price=900.0)
    yield "far below every price", dict(price_history_df=chart(*flat), current_price=2.0)
    jumped = [*line(80, 100, 190), *[100.0] * 60]
    yield "quiet after a rise", dict(price_history_df=chart(*jumped, spread=0.5))
    yield "quiet after a fall", dict(price_history_df=chart(*[200 - p for p in jumped], spread=0.5))
    yield "highs and lows not told", dict(price_history_df=chart(*flat).assign(High=float("nan"), Low=float("nan")))
    yield "highs and lows not told, listed last month", dict(price_history_df=chart(*line(60, 66, 30)).assign(High=float("nan"), Low=float("nan")))


CASES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "forward_dcf": dict(_companies()), "sector_kpis": dict(_reports()), "tactical_setup": dict(_charts()),
}
ASKED: Dict[str, Callable[..., Any]] = {
    "forward_dcf": dcf_valuation.compute_dcf_valuation,
    "sector_kpis": sector_kpi_engine.compute_sector_kpis,
    "tactical_setup": lambda **given: technical.compute_tactical_setup("MADEUP", **given),
}
NAMES = [(kind, name) for kind, cases in CASES.items() for name in cases]


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_unset=True)
    return [_plain(item) for item in value] if isinstance(value, tuple) else value


def figures(kind: str, name: str) -> Any:
    """What the code of today works out, on a day that never changes."""
    with outside_swapped(NOW):
        return json.loads(json.dumps(_plain(ASKED[kind](**CASES[kind][name]))))


if __name__ == "__main__":
    kept = {kind: {name: figures(kind, name) for name in cases} for kind, cases in CASES.items()}
    lines = [
        f' "{kind}": {{\n' + ",\n".join(f"  {json.dumps(name)}: {json.dumps(answer, ensure_ascii=False, separators=(',', ':'))}" for name, answer in answers.items()) + "\n }"
        for kind, answers in kept.items()
    ]
    KEPT.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
