"""What each period earned, from the trade ledger and closing prices: every calendar year, the last
30 days and everything since the first trade.

Days are closing days: 31 December counts the closes of 31 December. Cash and dividends are left
out of every return and profit, and so are the dividends of the index. Pure calculation: no files,
no network.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence

from tools.portfolio.domain.calculations import active_trade_rows
from tools.portfolio.domain.errors import LedgerNotPricedError
from tools.portfolio.domain.history_rebuild import DailySeries, LedgerBook, PriceHistory, rebuild_history, symbol_of
from tools.portfolio.domain.trading_summary import Trade, TradeBook, TradingSummary

RECENT_DAYS = 30
_ZERO, _ONE = Decimal("0"), Decimal("1")
_CENT = Decimal("0.01")
_EMPTY = Decimal("1")  # a portfolio worth less than 1 THB holds nothing to measure
_ALLOWED_GAP = Decimal("1")  # THB between the profit of all assets and the profit of the portfolio
_ESTIMATED_NOTE = "ค่าประมาณ"  # how the ledger marks a trade whose date or price is a best guess


@dataclass(frozen=True)
class PeriodPoint:
    """Returns in percent and profit in THB since the start of the period, and the value of the day."""

    day: str
    portfolio_pct: Decimal
    index_pct: Decimal
    held_pct: Optional[Decimal]
    profit: Decimal
    value: Decimal  # with the cash known that day


@dataclass(frozen=True)
class MonthReturn:
    month: str  # YYYY-MM
    portfolio_pct: Decimal
    index_pct: Decimal


@dataclass(frozen=True)
class AssetProfit:
    symbol: str
    profit: Decimal


@dataclass(frozen=True)
class PeriodResult:
    """One period in THB: ``start_value + net_bought + profit`` make ``end_value``."""

    measured_from: str  # closing day the returns start from
    last_day: str  # closing day of the figures
    start_value: Decimal
    net_bought: Decimal  # purchases less sales; not the same as money paid in
    profit: Decimal
    end_value: Decimal
    realized: Decimal
    unrealized_change: Decimal
    portfolio_pct: Decimal
    index_pct: Decimal  # in THB: the two below together
    index_usd_pct: Decimal
    usd_thb_pct: Decimal
    held_pct: Optional[Decimal]  # the assets of the start left alone; None when there were none
    index_profit: Optional[Decimal]  # the same money put into the index on the same days
    assets: tuple[AssetProfit, ...]  # best first
    estimated_trades: tuple[str, ...]  # assets with a trade in the period that is a best guess
    points: tuple[PeriodPoint, ...]
    months: tuple[MonthReturn, ...]
    trading: TradingSummary


@dataclass(frozen=True)
class YearResult(PeriodResult):
    year: int


@dataclass(frozen=True)
class LateNav:
    """A fund that counts at the NAV of an earlier day, because there is none for the last day."""

    symbol: str
    day: str


@dataclass(frozen=True)
class YearlyReport:
    years: tuple[YearResult, ...] = ()  # latest first
    recent: Optional[PeriodResult] = None  # the last 30 days; None for a younger portfolio
    since_start: Optional[PeriodResult] = None  # None while one year holds everything
    late_navs: tuple[LateNav, ...] = ()  # of the funds still held
    cash_from: Optional[str] = None  # first day with cash on record; the values before it are without


def _trade(row: Mapping[str, Any]) -> Trade:
    """Amounts as the ledger replay counts them, so profits add up."""
    net = row.get("Net_Amount")
    amount = Decimal(str(row["Units"])) * Decimal(str(row["Price"])) if net in (None, "") else Decimal(str(net))
    if str(row["Currency"]).strip().upper() == "USD":
        amount *= Decimal(str(row["FX_Rate"]))
    sold = str(row["Action"]).strip().upper() == "SELL"
    return Trade(
        day=str(row["Timestamp"])[:10],
        symbol=symbol_of(row),
        units=Decimal(str(row["Units"])),
        paid=-amount if sold else amount,
        realized=Decimal(str(row.get("Realized_PnL_THB") or 0)) if sold else _ZERO,
        estimated=_ESTIMATED_NOTE in str(row.get("Notes") or ""),
    )


def _by_day(trades: Sequence[Trade]) -> dict[str, Decimal]:
    paid: dict[str, Decimal] = {}
    for trade in trades:
        paid[trade.day] = paid.get(trade.day, _ZERO) + trade.paid
    return paid


def _pct(growth: Decimal) -> Decimal:
    return ((growth - _ONE) * 100).quantize(_CENT)


def _money(value: Decimal) -> Decimal:
    return value.quantize(_CENT)


class _Ledger:
    """Everything a period is measured with, by closing day."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        trades: Sequence[Trade],
        book: LedgerBook,
        index: Sequence[tuple[str, Decimal]],
        cash: Mapping[str, Decimal],
        last_day: str,
    ) -> None:
        # A snapshot at 06:00 holds the closes of the day before
        self._rows = {(date.fromisoformat(r["Date"]) - timedelta(days=1)).isoformat(): r for r in rows}
        self._book = book
        self._index = DailySeries(index)
        self._cash = DailySeries(sorted(cash.items()))
        self._trades = trades
        self.trade_book = TradeBook(trades, lambda symbol: book.price_thb(symbol, last_day)[0])

    def trades(self, before: str, end: str) -> list[Trade]:
        """The trades after the close of ``before`` up to ``end``, oldest first."""
        return [t for t in self._trades if before < t.day <= end]

    def value(self, day: str) -> Decimal:
        """Of the holdings, without cash."""
        row = self._rows.get(day)
        return row["Total_NAV_THB"] if row else _ZERO

    def cash(self, day: str) -> Decimal:
        known = self._cash.on_or_before(day)
        return known[1] if known else _ZERO

    def realized(self, day: str) -> Decimal:
        row = self._rows.get(day)
        return row["Realized_PnL_Total"] if row else _ZERO

    def profit(self, day: str) -> Decimal:
        """Profit since the first trade, sold and unsold together."""
        row = self._rows.get(day)
        return row["Unrealized_PnL"] + row["Realized_PnL_Total"] if row else _ZERO

    def usd_thb(self, day: str) -> Decimal:
        return self._book.usd_thb(day)

    def index(self, day: str) -> Decimal:
        """THB price of one unit of the index."""
        close = self._index.on_or_before(day)
        if close is None:
            raise ValueError(f"no index price on or before {day}")
        return close[1] * self._book.usd_thb(day)

    def units(self, day: str) -> dict[str, Decimal]:
        held = {symbol: self._book.position(symbol, day) for symbol in self._book.symbols}
        return {symbol: position.units for symbol, position in held.items() if position}

    def worth(self, units: Mapping[str, Decimal], day: str) -> Decimal:
        return sum((n * self._book.price_thb(symbol, day)[0] for symbol, n in units.items()), _ZERO)

    def priced_on(self, symbol: str, day: str) -> Optional[str]:
        """Day of the close an asset counts at on ``day``; None before its first one."""
        return self._book.price_thb(symbol, day)[1]

    def holding(self, symbol: str, day: str) -> tuple[Decimal, Decimal]:
        """Value and cost of one asset; zero when it was not held."""
        held = self._book.position(symbol, day)
        return (held.units * self._book.price_thb(symbol, day)[0], held.cost_thb) if held else (_ZERO, _ZERO)


def _index_profit(ledger: _Ledger, trades: Sequence[Trade], start: str, start_value: Decimal, end: str) -> Optional[Decimal]:
    """What the opening value and every purchase and sale would have earned in the index.

    None once the sales take out more than the index would have been worth: nothing is left to compare.
    """
    units = start_value / ledger.index(start)
    paid = _by_day(trades)
    for day in sorted(paid):
        units += paid[day] / ledger.index(day)
        if units < 0:
            return None
    return units * ledger.index(end) - start_value - sum(paid.values(), _ZERO)


def _asset_profits(ledger: _Ledger, trades: Sequence[Trade], start: str, end: str) -> list[AssetProfit]:
    """Profit of each asset held or traded in the period, best first."""
    result = []
    for symbol in {*ledger.units(start), *ledger.units(end), *(t.symbol for t in trades)}:
        paid = sum((t.paid for t in trades if t.symbol == symbol), _ZERO)
        result.append(AssetProfit(symbol, _money(ledger.holding(symbol, end)[0] - ledger.holding(symbol, start)[0] - paid)))
    return sorted(result, key=lambda a: (-a.profit, a.symbol))


def _require_explained(ledger: _Ledger, before: str, result: PeriodResult) -> None:
    """Raises when the profits by asset do not make up the profit of the period, naming the assets at fault."""
    if abs(sum((a.profit for a in result.assets), _ZERO) - result.profit) <= _ALLOWED_GAP:
        return
    trades, unexplained = ledger.trades(before, result.last_day), []
    for asset in result.assets:
        (value_before, cost_before), (value, cost) = (ledger.holding(asset.symbol, day) for day in (before, result.last_day))
        realized = sum((t.realized for t in trades if t.symbol == asset.symbol), _ZERO)
        if abs(asset.profit - realized - (value - cost) + (value_before - cost_before)) > _ALLOWED_GAP / 10:
            unexplained.append(asset.symbol)
    unexplained.sort()
    raise LedgerNotPricedError(
        "totals", unexplained,
        f"the trades of {', '.join(unexplained) or 'the ledger'} do not explain the profit recorded for them",
    )


def _period(ledger: _Ledger, opening: date, closing: date) -> Optional[PeriodResult]:
    """The result of the days after ``opening`` up to ``closing``; None when nothing was held or traded."""
    before, end = opening.isoformat(), closing.isoformat()
    trades = ledger.trades(before, end)
    start_value, profit_before = ledger.value(before), ledger.profit(before)
    starts_empty = start_value <= _EMPTY
    if starts_empty and not trades:
        return None

    # A period that starts empty is measured from its first purchase, the others from the closes before it
    first = date.fromisoformat(trades[0].day) if starts_empty else opening + timedelta(days=1)
    start = trades[0].day if starts_empty else before
    held = {} if starts_empty else ledger.units(start)
    held_from, index_from = ledger.worth(held, start), ledger.index(start)
    bought = _by_day([t for t in trades if t.paid > 0])

    growth = _ONE
    month_growth: dict[str, Decimal] = {}
    month_index: dict[str, Decimal] = {}
    points = []
    for n in range((closing - first).days + 1):
        today = first + timedelta(days=n)
        day, day_before = today.isoformat(), (today - timedelta(days=1)).isoformat()
        # Money bought today is at work from today; money sold today was at work until today
        at_work = ledger.value(day_before) + bought.get(day, _ZERO)
        step = _ONE + (ledger.profit(day) - ledger.profit(day_before)) / at_work if at_work > _EMPTY else _ONE
        growth *= step
        month = day[:7]
        month_growth[month] = month_growth.get(month, _ONE) * step
        month_index[month] = ledger.index(day)
        if today.weekday() < 5 or today == closing:
            points.append(PeriodPoint(
                day, _pct(growth), _pct(ledger.index(day) / index_from),
                _pct(ledger.worth(held, day) / held_from) if held else None,
                ledger.profit(day) - profit_before, ledger.value(day) + _money(ledger.cash(day)),
            ))

    months, index_before = [], index_from
    for month, month_step in month_growth.items():
        months.append(MonthReturn(month, _pct(month_step), _pct(month_index[month] / index_before)))
        index_before = month_index[month]

    profit = ledger.profit(end) - profit_before
    realized = ledger.realized(end) - ledger.realized(before)
    index_profit = _index_profit(ledger, trades, start, start_value, end)
    assets = _asset_profits(ledger, trades, before, end)
    index_growth, usd_growth = ledger.index(end) / index_from, ledger.usd_thb(end) / ledger.usd_thb(start)
    return PeriodResult(
        measured_from=start,
        last_day=end,
        start_value=start_value,
        net_bought=_money(sum((t.paid for t in trades), _ZERO)),
        profit=profit,
        end_value=ledger.value(end),
        realized=realized,
        unrealized_change=profit - realized,
        portfolio_pct=points[-1].portfolio_pct,
        index_pct=points[-1].index_pct,
        index_usd_pct=_pct(index_growth / usd_growth),
        usd_thb_pct=_pct(usd_growth),
        held_pct=points[-1].held_pct,
        index_profit=None if index_profit is None else _money(index_profit),
        assets=tuple(assets),
        estimated_trades=tuple(sorted({t.symbol for t in trades if t.estimated})),
        points=tuple(points),
        months=tuple(months),
        trading=ledger.trade_book.summary(before, end, [a.symbol for a in assets]),
    )


def _year(ledger: _Ledger, year: int, last_day: date) -> Optional[YearResult]:
    opening = date(year - 1, 12, 31)
    result = _period(ledger, opening, min(date(year, 12, 31), last_day))
    if result is None:
        return None
    # Years only: what rounding every sale adds up to over a longer time may exceed the gap allowed
    _require_explained(ledger, opening.isoformat(), result)
    return YearResult(**vars(result), year=year)


def closes_needed_until(last_sale: date) -> date:
    """Last day an asset that was sold is still priced for: as part of the holdings of a start left
    alone it counts to the end of its year, and for the whole of the last 30 days."""
    return max(date(last_sale.year, 12, 31), last_sale + timedelta(days=RECENT_DAYS))


def _late_navs(ledger: _Ledger, prices: Mapping[str, PriceHistory], last_day: str) -> tuple[LateNav, ...]:
    """Funds only: other markets close on their own holidays, and no later close is on its way."""
    funds = [symbol for symbol in sorted(ledger.units(last_day)) if prices[symbol].asset_class == "Fund"]
    priced = [(symbol, ledger.priced_on(symbol, last_day)) for symbol in funds]
    return tuple(LateNav(symbol, day) for symbol, day in priced if day and day < last_day)


def build_yearly_report(
    trade_rows: Sequence[dict],
    prices: Mapping[str, PriceHistory],
    usd_thb: Sequence[tuple[str, Decimal]],
    index: Sequence[tuple[str, Decimal]],
    valued_on: date,
    cash_by_date: Optional[Mapping[str, Decimal]] = None,
) -> YearlyReport:
    """Results of every year with holdings or trades, of the last 30 days and of the whole time.

    Args:
        trade_rows: The whole ledger; reversed trades are ignored.
        prices: Closing prices of every asset traded.
        usd_thb: Daily USD/THB closes, oldest first.
        index: Daily USD closes of the index to compare with, restated for its splits, oldest first.
        valued_on: Day of the 06:00 snapshot to value for; only closes of the days before are used.
        cash_by_date: Known cash in THB by date, carried forward. It only adds to the value of a day.
    """
    rows = rebuild_history(trade_rows, prices, usd_thb, valued_on).rows
    if not rows:
        return YearlyReport()
    active = active_trade_rows(list(trade_rows))
    trades = sorted((_trade(row) for row in active), key=lambda t: t.day)
    cash = cash_by_date or {}
    # Exchange rates also move on days without a single close, such as 1 January, so they do not count
    closes = (index, *(history.closes for history in prices.values()))
    last_day = date.fromisoformat(max(day for series in closes for day, _ in series if day < valued_on.isoformat()))
    ledger = _Ledger(rows, trades, LedgerBook(active, prices, usd_thb), index, cash, last_day.isoformat())
    first_day, recent_from = date.fromisoformat(trades[0].day), last_day - timedelta(days=RECENT_DAYS)
    results = (_year(ledger, year, last_day) for year in range(last_day.year, first_day.year - 1, -1))
    years = tuple(result for result in results if result)
    return YearlyReport(
        years=years,
        recent=_period(ledger, recent_from, last_day) if first_day <= recent_from else None,
        since_start=_period(ledger, first_day - timedelta(days=1), last_day) if len(years) > 1 else None,
        late_navs=_late_navs(ledger, prices, last_day.isoformat()),
        cash_from=min((day for day, amount in cash.items() if amount > 0), default=None),
    )
