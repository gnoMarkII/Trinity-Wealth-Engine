"""Runs the league: opens rounds, books finished sessions and reads the standings.

The scheduled job calls `run`; it may be called any number of times. The web only reads, starts and stops.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import logging
import secrets
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from application.arena.ports import (
    ArenaError,
    ArenaPricesPort,
    ArenaStorePort,
    Booking,
    Decision,
    PricesUnavailableError,
    Round,
    RoundPacket,
    Season,
    SeasonConflictError,
    StockList,
    StockListPort,
    StockListUnavailableError,
)
from core.arena import scoring
from core.arena.ledger import halted, replay
from core.arena.models import (
    BENCHMARK,
    CONTESTANTS,
    Bar,
    BookResult,
    Contestant,
    Correction,
    Rebalance,
    Rules,
    Session,
    Settlement,
    Stock,
)
from core.arena.pickers import book_picks, build_pool, choose, random_books
from core.arena.rules import (
    USE_OLD_LIST_FROM,
    entry_day,
    fill_day,
    first_month,
    month_of,
    next_entry_day,
    next_session,
    previous_session,
    sessions_between,
    violations,
)
from core.market_calendar import BANGKOK_TZ, NY_TZ, get_last_completed_regular_session, get_nyse_close_time

log = logging.getLogger(__name__)

SETTLE_TIME = timedelta(hours=1)  # closing prices are final by then
WAIT_FOR_PRICES = timedelta(hours=12)  # after the close, before a missing price counts as missing
MOST_MISSING = Decimal("0.10")  # more than this is the source failing, not the stocks
LOOK_BACK = timedelta(days=21)  # for dividends and splits published late
NO_ACTION = Bar(open=None, close=Decimal(0))
BANDS = {"low": Decimal("0.1"), "middle": Decimal("0.5"), "high": Decimal("0.9")}


@dataclass(frozen=True)
class _Books:
    """All orders of a season, ready to be worked out."""

    contestants: Mapping[str, Tuple[Rebalance, ...]]
    random: Sequence[Tuple[Rebalance, ...]]


class ArenaService:
    def __init__(
        self,
        store: ArenaStorePort,
        prices: ArenaPricesPort,
        stock_list: StockListPort,
        *,
        enabled: bool,
        rules: Rules = Rules(),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        new_seed: Callable[[], int] = lambda: secrets.randbelow(2**31),
    ) -> None:
        self._store = store
        self._prices = prices
        self._stock_list = stock_list
        self._enabled = enabled
        self._rules = rules
        self._clock = clock
        self._new_seed = new_seed

    # --- what the user does ----------------------------------------------------------------------

    def start_season(self, practice: bool) -> Season:
        if not self._enabled:
            raise SeasonConflictError("สนามยังปิดอยู่ ตั้ง ARENA_ENABLED=true ในไฟล์ .env ก่อน")
        now = self._clock()
        month = month_of(next_entry_day(now)) if practice else first_month(now)
        return self._store.create_season(practice, month, self._rules, CONTESTANTS, now)

    def stop_season(self) -> None:
        season = self._store.latest_season()
        if season is None or not self._store.end_season(season.id, "stopped", self._clock()):
            raise SeasonConflictError("ไม่มีฤดูกาลที่กำลังแข่ง")

    def settle(self, symbol: str, price: Decimal, source: str) -> Settlement:
        """Turn a stock that no longer trades into cash at a price the user confirms."""
        season = self._store.latest_season()
        if season is None or season.status != "active":
            raise SeasonConflictError("ไม่มีฤดูกาลที่กำลังแข่ง")
        if symbol not in self._halted(season):
            raise SeasonConflictError(f"{symbol} ไม่ได้อยู่ในรายชื่อที่รอยืนยันราคา")
        now = self._clock()
        settlement = Settlement(symbol, price, source, now, fill_day(now))
        if not self._store.add_settlement(season.id, settlement):
            raise SeasonConflictError(f"ยืนยันราคาของ {symbol} ไปแล้ว")
        return settlement

    # --- the scheduled job -----------------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Do whatever is due. A problem in one part does not keep the other from being done."""
        if not self._enabled:
            return {"status": "disabled"}
        season = self._store.latest_season()
        if season is None or season.status != "active":
            return {"status": "no_season"}
        done: Dict[str, Any] = {"status": "ok", "booked": [], "opened_round": None}
        problems = []
        try:
            done["booked"] = [day.isoformat() for day in self._book_sessions(season)]
        except ArenaError as exc:
            problems.append(str(exc))
        except Exception:
            log.exception("[ARENA] | booking failed | season %d", season.id)
            problems.append("ปิดบัญชีไม่สำเร็จ ดูรายละเอียดใน log")
        try:
            done["opened_round"] = self._open_round(season)
        except ArenaError as exc:
            problems.append(str(exc))
        except Exception:
            log.exception("[ARENA] | opening a round failed | season %d", season.id)
            problems.append("เปิดรอบไม่สำเร็จ ดูรายละเอียดใน log")
        error = " / ".join(problems) or None
        self._store.note_run(season.id, self._clock(), error)
        if error:
            done.update(status="problem", error=error)
        return done

    # Opening a round ------------------------------------------------------------------------------

    def _open_round(self, season: Season) -> Optional[int]:
        day = entry_day(self._clock())
        rounds = self._store.rounds(season.id)
        if day is None or month_of(day) < season.first_month or len(rounds) >= season.rules.rounds:
            return None
        if any(r.month == month_of(day) for r in rounds):
            return None
        stock_list = self._list_for(day, season.rules)
        now = self._clock()
        if entry_day(now) != day:
            raise StockListUnavailableError("รายชื่อหุ้นเสร็จหลัง 20:00 น. เลื่อนรอบไปวันทำการถัดไป")

        rules = season.rules
        pool = build_pool(stock_list.stocks, rules)
        if len(pool) < rules.picks:
            raise StockListUnavailableError("รายชื่อหุ้นจาก Screener มีไม่พอเปิดรอบ")
        number = len(rounds) + 1
        decisions = []
        for contestant in self._store.contestants(season.id):
            seed = self._new_seed()
            picks = choose(contestant, stock_list.stocks, pool, seed, rules)
            decisions.append(Decision(number, contestant.id, picks, seed if contestant.kind == "monkey" else None))
            if not contestant.is_benchmark:
                self._check_rules(contestant, decisions[-1], stock_list.stocks, rules)
        in_pool = {s.symbol for s in pool}
        chosen = {p.symbol for d in decisions for p in d.picks}
        random_seed = self._new_seed()
        packet = RoundPacket(
            pool=pool,
            outside_pool=[s for s in stock_list.stocks if s.symbol in chosen - in_pool],
            random_books=random_books(pool, random_seed, rules),
            random_seed=random_seed,
        )
        opened = Round(number, month_of(day), now, fill_day(now), stock_list.as_of, stock_list.recipe_version)
        if not self._store.open_round(season.id, opened, packet, decisions):
            return None
        log.info("[ARENA ROUND %d] | %d stocks on the list | fills on %s", number, len(pool), opened.fill_on)
        return number

    def _list_for(self, day: date, rules: Rules) -> StockList:
        latest = self._stock_list.latest()
        if latest is not None and latest.built_at.astimezone(BANGKOK_TZ).date() == day:
            return latest
        try:
            return self._stock_list.refresh()
        except StockListUnavailableError:
            if self._clock().astimezone(BANGKOK_TZ).time() < USE_OLD_LIST_FROM:
                raise StockListUnavailableError("อัปเดตรายชื่อหุ้นไม่สำเร็จ จะลองใหม่รอบถัดไป") from None
            if latest is None or sessions_between(latest.as_of, day) > rules.max_list_age:
                raise StockListUnavailableError("รายชื่อหุ้นเก่าเกินไป เลื่อนรอบไปวันทำการถัดไป") from None
            return latest

    @staticmethod
    def _check_rules(contestant: Contestant, decision: Decision, stocks: Sequence[Stock], rules: Rules) -> None:
        sectors = {s.symbol: s.sector for s in stocks}
        if broken := violations(decision.picks, sectors, sectors, rules):
            raise ValueError(f"{contestant.id}: {'; '.join(broken)}")

    # Booking --------------------------------------------------------------------------------------

    def _book_sessions(self, season: Season) -> List[date]:
        now = self._clock()
        rounds = self._store.rounds(season.id)
        if not rounds:
            return []
        old = self._store.sessions(season.id)
        last = old[-1].day if old else None
        end = _last_day(rounds, season.rules)
        due = _due_days(next_session(last) if last else rounds[0].fill_on, end, now)
        if not due:
            self._end_if_over(season, last, end, now)
            return []

        books = self._books(season, rounds)
        corrections = self._store.corrections(season.id)
        settlements = self._store.settlements(season.id)
        # Random books draw from the pool, which the equal-weight book holds whole, so it speaks for them.
        before = self._work_out(replace(books, random=()), old, season.rules, corrections, settlements)
        stuck = halted(before.values(), season.rules)
        wanted = {BENCHMARK}
        for book in before.values():
            wanted.update(h.symbol for h in book.holdings)
            wanted.update(book.waiting)
        for orders in (*books.contestants.values(), *books.random):
            wanted.update(p.symbol for order in orders if last is None or order.fill_on > last for p in order.picks)

        # Nothing is locked while the prices are being fetched.
        fetched = self._prices.fetch(sorted(wanted), min(due) - LOOK_BACK)
        new, settled_to = _finished_sessions(due, wanted, set(stuck), fetched, now)
        if not new:
            self._end_if_over(season, settled_to, end, now)
            return []
        corrections = [*corrections, *_late_actions(old, fetched, new[0].day, corrections)]
        after = self._work_out(books, [*old, *new], season.rules, corrections, settlements)
        self._check_booked_days(season, after)

        fresh = {session.day for session in new}
        first_random = len(books.contestants)
        results = list(after.values())
        booking = Booking(
            sessions=new,
            corrections=[c for c in corrections if c.booked_on in fresh],
            values={name: [d for d in after[name].days if d.day in fresh] for name in books.contestants},
            trades={name: [t for t in after[name].trades if t.day in fresh] for name in books.contestants},
            random_values={
                session.day: sorted(book.days[len(old) + i].value for book in results[first_random:])
                for i, session in enumerate(new)
            },
        )
        if not self._store.book(season.id, last, booking):
            return []
        log.info("[ARENA BOOKED] | %d sessions | up to %s", len(new), new[-1].day)
        self._end_if_over(season, settled_to, end, now)
        return [session.day for session in new]

    def _end_if_over(self, season: Season, settled_to: Optional[date], end: Optional[date], now: datetime) -> None:
        if end is not None and settled_to is not None and settled_to >= end:
            self._store.end_season(season.id, "finished", now)

    def _books(self, season: Season, rounds: Sequence[Round]) -> _Books:
        fills = {r.number: r.fill_on for r in rounds}
        contestants: Dict[str, List[Rebalance]] = {c.id: [] for c in self._store.contestants(season.id)}
        for d in self._store.decisions(season.id):
            contestants[d.contestant_id].append(Rebalance(fills[d.round_number], d.picks))
        drawn = [
            [Rebalance(fills[number], book_picks(symbols, season.rules)) for symbols in packet.random_books]
            for number, packet in sorted(self._store.packets(season.id).items())
        ]
        return _Books({name: tuple(orders) for name, orders in contestants.items()}, list(zip(*drawn)))

    def _work_out(
        self,
        books: _Books,
        sessions: Sequence[Session],
        rules: Rules,
        corrections: Sequence[Correction],
        settlements: Sequence[Settlement],
    ) -> Dict[str, BookResult]:
        """Contestants first, in their order, then the random books."""
        benchmarks = {c.id for c in CONTESTANTS if c.is_benchmark}
        everyone = {**books.contestants, **{f"random-{i}": orders for i, orders in enumerate(books.random)}}
        return {
            name: replay(
                orders, sessions, rules,
                drawdown_rule=name not in benchmarks, corrections=corrections, settlements=settlements,
            )
            for name, orders in everyone.items()
        }

    def _check_booked_days(self, season: Season, results: Mapping[str, BookResult]) -> None:
        """What was booked before must come out the same, or the books can no longer be trusted."""
        trades = self._store.trades(season.id)
        for name, booked in self._store.values(season.id).items():
            result = results[name]
            last = booked[-1].day
            if list(result.days[: len(booked)]) != booked or [t for t in result.trades if t.day <= last] != trades.get(name, []):
                raise ArenaError(f"บัญชีของ {name} ที่คำนวณใหม่ไม่ตรงกับที่บันทึกไว้ หยุดปิดบัญชีไว้ก่อน")

    # --- reading ---------------------------------------------------------------------------------

    def overview(self) -> Dict[str, Any]:
        now = self._clock()
        season = self._store.latest_season()
        shown: Dict[str, Any] = {
            "enabled": self._enabled,
            "season": None,
            "next_start": {"practice": next_entry_day(now), "season": _first_day(first_month(now))},
            "rounds": [],
            "standings": [],
            "chart": None,
            "halted": [],
        }
        if season is None:
            return shown
        rounds = self._store.rounds(season.id)
        values = self._store.values(season.id)
        random_values = self._store.random_values(season.id)
        contestants = self._store.contestants(season.id)
        days = sorted(random_values)
        finished = _finished_rounds(rounds, days, season)
        shown.update(
            season={
                "id": season.id,
                "status": season.status,
                "practice": season.practice,
                "start_cash": season.rules.start_cash,
                "round_count": season.rules.rounds,
                "rounds_finished": finished,
                "too_early": finished < season.rules.rounds_to_rank,
                "rounds_to_rank": season.rules.rounds_to_rank,
                "random_books": season.rules.random_books,
                "picks": season.rules.picks,
                "per_sector": season.rules.per_sector,
                "cost_pct": season.rules.cost_rate * 100,
                "half_at_pct": season.rules.half_at * 100,
                "cash_at_pct": season.rules.cash_at * 100,
                "created_at": season.created_at,
                "last_run_at": season.last_run_at,
                "last_error": season.last_error,
                "booked_to": days[-1] if days else None,
                "next_round_on": _next_round_day(season, rounds, now),
            },
            rounds=[{"number": r.number, "month": r.month, "fill_on": r.fill_on, "list_as_of": r.list_as_of} for r in rounds],
        )
        if not days:
            return shown
        gains = {
            c.id: scoring.round_gains(
                [(d.day, d.value) for d in values[c.id]], [r.fill_on for r in rounds], season.rules.start_cash
            )
            for c in contestants
        }
        champions = {
            r.number: scoring.champion({c.id: gains[c.id][i] for c in contestants if not c.is_benchmark})
            for i, r in enumerate(rounds[:finished])
        }
        for r in shown["rounds"]:
            r["champion"] = champions.get(r["number"])
        halted_now = self._halted(season)
        names = self._stocks(season)
        shown.update(
            standings=self._standings(season, contestants, values, random_values[days[-1]], gains, champions),
            chart=_chart(days, contestants, values, random_values, season.rules.start_cash),
            halted=[
                {
                    "symbol": symbol,
                    "name": names[symbol].name if symbol in names else symbol,
                    "last_price": holding.price,
                    "missing_sessions": holding.missing,
                    "settling": any(s.symbol == symbol for s in self._store.settlements(season.id)),
                }
                for symbol, holding in sorted(halted_now.items())
            ],
        )
        return shown

    def _standings(
        self,
        season: Season,
        contestants: Sequence[Contestant],
        values: Mapping[str, Sequence[Any]],
        random_now: Sequence[Decimal],
        gains: Mapping[str, Sequence[Decimal]],
        champions: Mapping[int, Optional[str]],
    ) -> List[Dict[str, Any]]:
        start = season.rules.start_cash
        trades = self._store.trades(season.id)
        total = {c.id: scoring.gain(values[c.id][-1].value, start) for c in contestants}
        players = [c for c in contestants if not c.is_benchmark]
        places = scoring.places({c.id: total[c.id] for c in players})
        rows = [
            {
                "id": c.id,
                "name": c.name,
                "kind": c.kind,
                "place": places.get(c.id),
                "value": values[c.id][-1].value,
                "gain_pct": total[c.id],
                "excess_pct": None if c.id == "spy" else total[c.id] - total["spy"],
                "round_gain_pct": gains[c.id][-1] if gains[c.id] else None,
                "worst_fall_pct": scoring.worst_fall([d.value for d in values[c.id]], start),
                "beats_random_pct": scoring.percentile(values[c.id][-1].value, random_now),
                "costs": sum((t.cost for t in trades.get(c.id, [])), Decimal(0)),
                "cash_pct": values[c.id][-1].cash / values[c.id][-1].value * 100,
                "rounds_won": sum(winner == c.id for winner in champions.values()),
                "behind_monkey": c.id != "monkey" and total[c.id] < total["monkey"],
            }
            for c in contestants
        ]
        return sorted(rows, key=lambda r: (r["place"] is None, r["place"] or 0, -r["gain_pct"]))

    def contestant(self, contestant_id: str) -> Dict[str, Any]:
        """What one contestant holds, why, and every trade so far."""
        season = self._store.latest_season()
        found = next((c for c in self._store.contestants(season.id) if c.id == contestant_id), None) if season else None
        if season is None or found is None:
            raise LookupError(f"ไม่พบผู้แข่ง {contestant_id}")
        rounds = self._store.rounds(season.id)
        result = self._result_of(season, rounds, contestant_id)
        stocks = self._stocks(season)
        decisions = [d for d in self._store.decisions(season.id) if d.contestant_id == contestant_id]
        reasons = {p.symbol: p.reason for d in decisions for p in d.picks}
        value = result.days[-1].value if result.days else season.rules.start_cash

        def about(symbol: str) -> Dict[str, Any]:
            stock = stocks.get(symbol)
            return {"symbol": symbol, "name": stock.name if stock else symbol, "sector": stock.sector if stock else None}

        # Before the first fill there is nothing to hold yet, only the order.
        filled = bool(result.days)
        return {
            "id": found.id,
            "name": found.name,
            "kind": found.kind,
            "value": value,
            "cash": result.cash,
            "dividends": result.dividends,
            "costs": result.costs,
            "stop_level_pct": None if result.stop_level is None else result.stop_level * 100,
            "stop_sold_all": result.stop_level == season.rules.cash_at,
            "holdings": sorted(
                (
                    {
                        **about(h.symbol),
                        "shares": h.shares,
                        "price": h.price,
                        "value": h.shares * h.price,
                        "weight_pct": h.shares * h.price / value * 100,
                        "missing_sessions": h.missing,
                        "reason": reasons.get(h.symbol, ""),
                    }
                    for h in result.holdings
                ),
                key=lambda h: (-h["value"], h["symbol"]),
            ),
            "ordered": [
                {**about(p.symbol), "weight_pct": p.weight * 100, "reason": p.reason}
                for p in (decisions[-1].picks if decisions else ())
                if not filled or rounds[-1].fill_on > result.days[-1].day or p.symbol in result.waiting
            ],
            "trades": [
                {**about(t.symbol), "day": t.day, "side": t.side, "why": t.reason, "shares": t.shares, "price": t.price, "cost": t.cost}
                for t in reversed(result.trades)
            ],
        }

    def _result_of(self, season: Season, rounds: Sequence[Round], contestant_id: str) -> BookResult:
        books = self._books(season, rounds)
        one = replace(books, contestants={contestant_id: books.contestants[contestant_id]}, random=())
        return self._replay_stored(season, one)[contestant_id]

    def _replay_stored(self, season: Season, books: _Books) -> Dict[str, BookResult]:
        return self._work_out(
            books,
            self._store.sessions(season.id),
            season.rules,
            self._store.corrections(season.id),
            self._store.settlements(season.id),
        )

    def _halted(self, season: Season) -> Dict[str, Any]:
        books = replace(self._books(season, self._store.rounds(season.id)), random=())
        return halted(self._replay_stored(season, books).values(), season.rules)

    def _stocks(self, season: Season) -> Dict[str, Stock]:
        return {
            s.symbol: s
            for _, packet in sorted(self._store.packets(season.id).items())
            for s in (*packet.pool, *packet.outside_pool)
        }


# --- days ----------------------------------------------------------------------------------------


def _first_day(month: str) -> date:
    return next_session(date.fromisoformat(f"{month}-01") - timedelta(days=1))


def _next_month(month: str) -> str:
    return month_of(date.fromisoformat(f"{month}-01") + timedelta(days=31))


def _last_day(rounds: Sequence[Round], rules: Rules) -> Optional[date]:
    """The season's last session, known once its last round has begun."""
    if len(rounds) < rules.rounds:
        return None
    return previous_session(_first_day(_next_month(rounds[-1].month)))


def _next_round_day(season: Season, rounds: Sequence[Round], now: datetime) -> Optional[date]:
    if season.status != "active" or len(rounds) >= season.rules.rounds:
        return None
    month = _next_month(rounds[-1].month) if rounds else season.first_month
    return max(_first_day(month), next_entry_day(now))


def _finished_rounds(rounds: Sequence[Round], days: Sequence[date], season: Season) -> int:
    if not days:
        return 0
    return sum(r.fill_on <= days[-1] for r in rounds[1:]) + (season.status == "finished")


def _due_days(first: date, end: Optional[date], now: datetime) -> List[date]:
    last = get_last_completed_regular_session(now - SETTLE_TIME)
    if end is not None:
        last = min(last, end)
    days = []
    while first <= last:
        days.append(first)
        first = next_session(first)
    return days


def _finished_sessions(
    due: Sequence[date],
    wanted: "set[str]",
    stuck: "set[str]",
    fetched: Mapping[str, Mapping[date, Bar]],
    now: datetime,
) -> Tuple[List[Session], Optional[date]]:
    """The days that can be closed for good, oldest first, and the last day that is dealt with.

    It stops at the first day that cannot be closed yet.
    """
    ready: List[Session] = []
    settled_to: Optional[date] = None
    traded_later = max((day for days in fetched.values() for day in days), default=date.min)
    for day in due:
        bars = {symbol: fetched[symbol][day] for symbol in wanted if day in fetched.get(symbol, {})}
        if not bars and traded_later > day:
            settled_to = day  # the exchange was closed on a day the calendar does not know about
            continue
        missing = wanted - bars.keys() - stuck
        # Without the index there is nothing to compare with, whatever else has arrived.
        if BENCHMARK in missing or len(missing) > max(1, len(wanted) * MOST_MISSING):
            if ready:
                break
            raise PricesUnavailableError(f"ราคาวันที่ {day.isoformat()} ขาด {len(missing)} จาก {len(wanted)} ตัว จะลองใหม่")
        closed = datetime.combine(day, get_nyse_close_time(day), NY_TZ)
        if missing and now < closed + WAIT_FOR_PRICES:
            break
        ready.append(Session(day, bars))
        settled_to = day
    return ready, settled_to


def _late_actions(
    booked: Sequence[Session],
    fetched: Mapping[str, Mapping[date, Bar]],
    book_on: date,
    known: Sequence[Correction],
) -> List[Correction]:
    """Dividends and splits that were not there yet when their day was booked."""
    seen = {(c.symbol, c.ex_day, c.kind) for c in known}
    found = []
    traded: "set[str]" = set()
    for session in booked:
        traded |= session.bars.keys()
        for symbol in sorted(traded):  # also those whose price was missing on the day
            now = fetched.get(symbol, {}).get(session.day)
            if now is None:
                continue
            then = session.bars.get(symbol, NO_ACTION)
            if now.dividend and not then.dividend and (symbol, session.day, "dividend") not in seen:
                found.append(Correction(symbol, session.day, "dividend", now.dividend, book_on))
            if now.split != 1 and then.split == 1 and (symbol, session.day, "split") not in seen:
                found.append(Correction(symbol, session.day, "split", now.split, book_on))
    return found


def _chart(
    days: Sequence[date],
    contestants: Sequence[Contestant],
    values: Mapping[str, Sequence[Any]],
    random_values: Mapping[date, Sequence[Decimal]],
    start: Decimal,
) -> Dict[str, Any]:
    """Gains in percent, from zero on the session before the first."""
    zero = Decimal(0)
    return {
        "days": [previous_session(days[0]), *days],
        "lines": {c.id: [zero, *(scoring.gain(d.value, start) for d in values[c.id])] for c in contestants},
        "random": {
            name: [zero, *(scoring.gain(scoring.at_share(random_values[day], share), start) for day in days)]
            for name, share in BANDS.items()
        },
    }
