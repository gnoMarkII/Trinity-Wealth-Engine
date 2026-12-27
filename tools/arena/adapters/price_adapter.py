"""Daily US prices for the league, as they were traded."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Collection, Dict, List

import yfinance as yf

from application.arena.ports import PricesUnavailableError
from core.arena.models import Bar
from core.data_health import check

PRICE_STEP = Decimal("0.0001")
DIVIDEND_STEP = Decimal("0.000001")


class YahooArenaPrices:
    def fetch(self, symbols: Collection[str], since: date) -> Dict[str, Dict[date, Bar]]:
        try:
            with check("arena.prices") as answer:
                found = self._download(sorted(symbols), since)
                # Yahoo now and then leaves out a few of a large batch; they are asked for once more.
                if missing := sorted(set(symbols) - found.keys()):
                    found.update(self._download(missing, since))
                # yfinance mostly answers a failure with an empty table, not with an error.
                answer.got(found)
        except Exception as exc:
            raise PricesUnavailableError("ดึงราคาหุ้นจาก Yahoo Finance ไม่สำเร็จ จะลองใหม่") from exc
        if not found:
            raise PricesUnavailableError("Yahoo Finance ไม่ส่งราคาหุ้นมา จะลองใหม่")
        return found

    @staticmethod
    def _download(symbols: List[str], since: date) -> Dict[str, Dict[date, Bar]]:
        names = {symbol: symbol.replace(".", "-") for symbol in symbols}
        # Always up to today: Yahoo restates older prices for later splits, and
        # as_traded needs to see those splits to undo it.
        table = yf.download(
            list(names.values()), start=since.isoformat(), auto_adjust=False, actions=True,
            progress=False, threads=8, timeout=20, group_by="ticker",
        )
        if table is None or table.empty:
            return {}
        listed = set(table.columns.get_level_values(0))
        bars = {symbol: as_traded(table[name]) for symbol, name in names.items() if name in listed}
        return {symbol: days for symbol, days in bars.items() if days}


def _number(value: Any) -> Decimal | None:
    """A price or amount above zero, else nothing."""
    return Decimal(str(float(value))) if value == value and value is not None and value > 0 else None


def as_traded(table: Any) -> Dict[date, Bar]:
    """Undo Yahoo's restatement for splits, from the newest day back."""
    factor = Decimal(1)
    bars: Dict[date, Bar] = {}
    for stamp, row in table[::-1].iterrows():
        split = _number(row.get("Stock Splits")) or Decimal(1)
        close, opened, dividend = (_number(row.get(name)) for name in ("Close", "Open", "Dividends"))
        if close is not None:
            bars[stamp.date()] = Bar(
                open=None if opened is None else (opened * factor).quantize(PRICE_STEP),
                close=(close * factor).quantize(PRICE_STEP),
                dividend=Decimal(0) if dividend is None else (dividend * factor).quantize(DIVIDEND_STEP),
                split=split,
            )
        factor *= split
    return bars
