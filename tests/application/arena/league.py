"""The league over a real (temporary) database, with made-up stocks and prices and a clock the test turns."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
import sqlite3

from api.db.adapters import SqliteArenaStoreAdapter
from application.arena.ai_round import AiRound
from application.arena.ports import (
    PricesUnavailableError,
    StockList,
    StockListUnavailableError,
)
from application.arena.service import ArenaService
from core.arena.models import Bar, Rules, Stock
from core.arena.our_formula import Facts
from core.market_calendar import BANGKOK_TZ, is_us_trading_day
from tests.application.arena.fake_ai import FakeAi, FakeResearch

# Made-up prices grow by the calendar day, so a Monday is a jump of 3%
RULES = Rules(random_books=20, pool_per_recipe=20, market_move=D("0.05"))
STOCKS = [
    Stock(f"T{i:02}", f"Test {i}", f"Sector {i % 8}", {"quality": i + 1, "value": 60 - i},
          ("quality",) if i < 30 else ("value",))
    for i in range(60)
]
# The first thirty qualify for the house formula, the lowest number best.
FACTS = {
    s.symbol: Facts(D(99 - i), D(80), D(2), D(10), D(1), ()) if i < 30 else Facts(D(40), D(90), D(0), None, D(1), ())
    for i, s in enumerate(STOCKS)
}
START = date(2027, 1, 4)  # the first session of January 2027


def thai(day, hour=12, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=BANGKOK_TZ)


class Prices:
    """Every stock opens at 100 and gains one a day, unless the test says otherwise."""

    def __init__(self, clock):
        self.clock = clock
        self.changes = {}  # (symbol, day) -> Bar, or None for no price
        self.asked = []
        self.down = False

    def fetch(self, symbols, since):
        if self.down:
            raise PricesUnavailableError("down")
        self.asked.append((tuple(symbols), since))
        today = self.clock().astimezone(timezone.utc).date()
        found = {}
        for symbol in symbols:
            day = since
            while day <= today:
                if is_us_trading_day(day):
                    n = max((day - START).days, -60)  # flat before that, a price is never below zero
                    usual = Bar(D(17), D(17)) if symbol == "^VIX" else Bar(D(100 + n), D(101 + n))
                    if (bar := self.changes.get((symbol, day), usual)) is not None:
                        found.setdefault(symbol, {})[day] = bar
                day += timedelta(days=1)
        return found


class Stocks:
    def __init__(self, clock):
        self.clock = clock
        self.built = thai(date(2027, 1, 2))
        self.fails = False
        self.refreshes = 0
        self.without = set()
        self.facts = dict(FACTS)
        self.earnings = {}  # by stock
        self.flags = {}  # by stock

    def latest(self):
        listed = [s for s in STOCKS if s.symbol not in self.without]
        facts = {s.symbol: self.facts[s.symbol] for s in listed}
        return StockList(self.built.date(), self.built, "us-test", listed, facts=facts, rows={
            s.symbol: {"name": s.name, "sector": s.sector, "values": {}, "flags": list(self.flags.get(s.symbol, ())), "next_earnings": self.earnings.get(s.symbol)}
            for s in listed
        })

    def refresh(self):
        self.refreshes += 1
        if self.fails:
            raise StockListUnavailableError("no list")
        self.built = self.clock()
        return self.latest()


class League:
    def __init__(self, path):
        self.now = thai(date(2027, 1, 3))
        self.path = path
        self.store = SqliteArenaStoreAdapter(path)
        self.prices = Prices(lambda: self.now)
        self.stocks = Stocks(lambda: self.now)
        self.ai, self.research = FakeAi(), FakeResearch()
        self.research.clock = lambda: self.now
        self.seeds = iter(range(1, 1000))
        self.runs = iter(range(1000))
        self.notices = []
        self.service = self.make()

    def make(self, **more):
        settings = {"enabled": True, "rules": RULES, "clock": lambda: self.now, "new_seed": lambda: next(self.seeds),
                    "notify": lambda title, text: self.notices.append((title, text)), **more}
        ai = AiRound(self.store, self.research, self.ai, settings["clock"], lambda: f"run-{next(self.runs)}")
        return ArenaService(self.store, self.prices, self.stocks, self.research, ai, **settings)

    def at(self, day, hour=12, minute=0):
        self.now = thai(day, hour, minute)
        return self.service.run()

    def dump(self):
        with sqlite3.connect(self.path) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'arena_%'")]
            return {t: conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables if t != "arena_seasons"}
