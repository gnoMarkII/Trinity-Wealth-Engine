"""The stock screener as the league's list of stocks."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from statistics import median
import time
from typing import Any, Callable, Dict, List, Optional, Protocol

from application.arena.ports import StockList, StockListUnavailableError
from application.equity.screener_service import ScreenerUnavailableError
from core.arena.models import Stock
from core.arena.our_formula import ODD_PROFIT, Facts
from core.arena.stock_card import tidy

WAIT_SECONDS = 15 * 60
SECTOR_AT_LEAST = 5  # stocks, for a middle that means something
# Values for the AI contestants: ours, the screener's, and whether the screener keeps it as a fraction.
METRICS = (
    ("earnings_yield_5y_pct", "earnings_yield_5y", True),
    ("operating_profitability_5y_pct", "operating_profitability_5y", True),
    ("roe_5y_pct", "roe_5y", True),
    ("revenue_growth_5y_pct", "revenue_cagr_5y", True),
    ("momentum_12_1_pct", "momentum_12_1", True),
    ("profit_stability", "profit_stability", False),
    ("low_liabilities", "low_liabilities", False),
    ("cash_backed_profit", "cash_backed_profit", False),
)
# Left out of a recipe by its own rules, unlike a stock whose data is missing
RULED_OUT = {"too_expensive", "low_quality"}
FLAGS = {
    "losing_money": "ขาดทุน",
    "peak_earnings": "กำไรล่าสุดสูงกว่าปกติของบริษัท",
    "falling_earnings": "กำไรลดลง",
    "pe_differs_from_accounts": "P/E ไม่ตรงกับงบ",
    "non_operating_gain": "กำไรพิเศษนอกธุรกิจหลัก",
    "size_changed": "ขนาดบริษัทเปลี่ยนมาก เช่น ควบรวม",
    "weak_price": "ราคาอ่อนแอ",
    "earnings_soon": "ใกล้ประกาศงบ",
}


class ScreenerPort(Protocol):
    @property
    def refreshing(self) -> bool: ...

    def current(self) -> Optional[Dict[str, Any]]: ...

    def start_refresh(self) -> bool: ...


class ScreenerStockList:
    def __init__(self, screener: ScreenerPort, sleep: Callable[[float], None] = time.sleep) -> None:
        self._screener = screener
        self._sleep = sleep

    def latest(self) -> Optional[StockList]:
        try:
            snapshot = self._screener.current()
        except ScreenerUnavailableError:
            return None
        return None if snapshot is None else _to_list(snapshot)

    def refresh(self) -> StockList:
        before = self.latest()
        self._screener.start_refresh()
        for _ in range(WAIT_SECONDS):
            if not self._screener.refreshing:
                break
            self._sleep(1)
        # A failed build keeps the old result and raises nothing, so only a newer one counts.
        after = self.latest()
        if after is None or (before is not None and after.built_at <= before.built_at):
            raise StockListUnavailableError("อัปเดตรายชื่อหุ้นจาก Screener ไม่สำเร็จ")
        return after


def _compared(rows: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Adds how far the five-year profitability is above the middle of the sector, over every stock of the list."""
    name = "operating_profitability_5y_pct"
    sectors: Dict[str, List[Decimal]] = {}
    for row in rows.values():
        if row["values"][name] is not None:
            sectors.setdefault(row["sector"], []).append(row["values"][name])
    middle = {sector: median(found) for sector, found in sectors.items() if len(found) >= SECTOR_AT_LEAST}
    return {
        symbol: {**row, "values": {**row["values"], **tidy({
            "profitability_5y_vs_sector_pts": row["values"][name] - middle[row["sector"]]
            if row["values"][name] is not None and row["sector"] in middle else None
        })}}
        for symbol, row in rows.items()
    }


def _to_list(snapshot: Dict[str, Any]) -> StockList:
    return StockList(
        as_of=date.fromisoformat(snapshot["as_of"]),
        built_at=datetime.fromisoformat(snapshot["built_at"]),
        recipe_version=snapshot["recipe_version"],
        stocks=[
            Stock(
                symbol=s["symbol"],
                name=s["name"],
                sector=s["sector"],
                ranks={name: r["rank"] for name, r in s["recipes"].items() if r.get("rank") is not None},
                member_of=tuple(sorted(name for name, r in s["recipes"].items() if r.get("is_member"))),
            )
            for s in snapshot["stocks"]
        ],
        rows=_compared({s["symbol"]: _row(s) for s in snapshot["stocks"]}),
        facts={s["symbol"]: _facts(s) for s in snapshot["stocks"]},
    )


def _number(value: Any) -> Optional[Decimal]:
    return None if value is None else Decimal(str(value))


def _facts(stock: Dict[str, Any]) -> Facts:
    def percentile(recipe: str) -> Optional[Decimal]:
        if stock.get("not_ranked", {}).get(recipe) in RULED_OUT:
            return Decimal(0)
        return _number(stock["recipes"].get(recipe, {}).get("sector_percentile"))

    return Facts(
        quality=percentile("quality"),
        value=percentile("value"),
        dividend_yield=_number(stock.get("dividend_yield_pct")),
        dividend_years=_number(stock.get("metrics", {}).get("dividend_growth_years")),
        net_income=_number(stock.get("latest_net_income")),
        odd_profit=tuple(FLAGS[flag] for flag in stock.get("flags", []) if flag in ODD_PROFIT),
    )


def _row(stock: Dict[str, Any]) -> Dict[str, Any]:
    def number(value: Any, scale: int = 1) -> Optional[Decimal]:
        return None if value is None else Decimal(str(value)) * scale

    metrics = stock.get("metrics", {})
    values = {
        "price_usd": number(stock.get("price")),
        "pe": number(stock.get("trailing_pe")),
        "dividend_yield_pct": number(stock.get("dividend_yield_pct")),
        **{ours: number(metrics.get(theirs), 100 if fraction else 1) for ours, theirs, fraction in METRICS},
        **{f"{name}_rank_score": number(r.get("score")) for name, r in sorted(stock["recipes"].items())},
    }
    return {
        "name": stock["name"],
        "sector": stock["sector"],
        "values": tidy(values),
        "flags": [FLAGS[flag] for flag in stock.get("flags", []) if flag in FLAGS],
        "next_earnings": stock.get("next_earnings"),
    }
