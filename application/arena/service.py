"""Runs the league: opens rounds, books finished sessions and reads the standings.

The background job calls `run`; it may be called any number of times. The web only reads, starts and stops.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal
import logging
import secrets
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from application.arena.ai_round import NO_ANSWER, AiRound, Portfolio, Preparing, RoundStart
from application.arena.ai_talk import cited_values, round_talk
from application.arena.books import SeasonBooks, held_symbols, momentum, order_symbols
from application.arena.calendar_view import calendar_view
from application.arena.event_desk import EventDesk
from application.arena.event_view import events_view, headline, last_week, weather
from application.arena.history_view import History, season_list, why_sold
from application.arena.notices import TITLE, opened_in_words, tell_troubles
from application.arena.ports import (
    AiNotReadyError,
    Announcement,
    EventBatch,
    ArenaError,
    ArenaPricesPort,
    ArenaStorePort,
    Booking,
    Decision,
    Prediction,
    PricesUnavailableError,
    ResearchPort,
    Round,
    RoundPacket,
    Season,
    SeasonConflictError,
    StockList,
    StockListPort,
    StockListUnavailableError,
)
from application.arena.readiness import (
    AGAIN,
    GO_ON,
    SEE_TO_IT_BEFORE,
    START as BEFORE_START,
    DataNotReadyError,
    in_words,
    item,
    readiness_view,
    stamp,
)
from application.arena.season_view import season_review
from core.arena import scoring
from core.arena.debate import borrowed_stocks
from core.arena.ledger import halted
from core.arena.models import (
    BENCHMARK,
    CONTESTANTS,
    OURS,
    RIVALS,
    Bar,
    BookResult,
    Contestant,
    Correction,
    Pick,
    Rebalance,
    Rules,
    Session,
    Settlement,
    Stock,
    Trade,
)
from core.arena.our_formula import Facts, our_picks
from core.arena.pickers import book_picks, build_pool, choose, monkey_guess, random_books
from core.arena.rules import (
    TIME_TO_PREPARE,
    WEIGHT_STEP,
    closing_time,
    entry_day,
    fill_day,
    first_month,
    first_session,
    last_session,
    month_after,
    month_of,
    next_session,
    previous_session,
    round_day,
    sessions_between,
    violations,
)
from core.equity_analytics.canary_guard import scan_untrusted_text
from core.market_calendar import BANGKOK_TZ, NY_TZ, get_last_completed_regular_session, get_nyse_close_time

log = logging.getLogger(__name__)

SETTLE_TIME = timedelta(hours=1)  # closing prices are final by then
WAIT_FOR_PRICES = timedelta(hours=12)  # after the close, before a missing price counts as missing
MOST_MISSING = Decimal("0.10")  # more than this is the source failing, not the stocks
MOMENTUM_PRICES = timedelta(days=385)  # a year before the last session, and a little more
LOOK_BACK = timedelta(days=21)  # for dividends and splits published late
NO_ACTION = Bar(open=None, close=Decimal(0))
BANDS = {"low": Decimal("0.1"), "middle": Decimal("0.5"), "high": Decimal("0.9")}


class ArenaService:
    def __init__(
        self,
        store: ArenaStorePort,
        prices: ArenaPricesPort,
        stock_list: StockListPort,
        research: ResearchPort,
        ai: AiRound,
        *,
        enabled: bool,
        rules: Rules = Rules(),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        new_seed: Callable[[], int] = lambda: secrets.randbelow(2**31),
        notify: Callable[[str, str], None] = lambda title, text: None,
    ) -> None:
        self._store = store
        self._prices = prices
        self._stock_list = stock_list
        self._ai = ai
        self._enabled = enabled
        self._rules = rules
        self._clock = clock
        self._new_seed = new_seed
        self._notify = notify
        self._events = EventDesk(store, prices, research, ai, clock, new_seed, self._tell_events, self._tell_lacking)

    # --- what the user does ----------------------------------------------------------------------

    def start_season(self, practice: bool) -> Season:
        if not self._enabled:
            raise SeasonConflictError("สนามถูกปิดไว้ด้วย ARENA_ENABLED=false ในไฟล์ .env")
        now = self._clock()
        return self._store.create_season(practice, first_month(now, practice, self._rules), self._rules, CONTESTANTS, now, self._ai.setup())

    def stop_season(self) -> None:
        season = self._store.latest_season()
        if season is None or not self._store.end_season(season.id, "stopped", self._clock()):
            raise SeasonConflictError("ไม่มีฤดูกาลที่กำลังแข่ง")

    def settle(self, symbol: str, price: Decimal, source: str) -> Settlement:
        """Turn a stock that no longer trades into cash at a price the user confirms."""
        season = self._store.latest_season()
        if season is None or season.status != "active":
            raise SeasonConflictError("ไม่มีฤดูกาลที่กำลังแข่ง")
        if symbol not in self._halted(SeasonBooks(self._store, season)):
            raise SeasonConflictError(f"{symbol} ไม่ได้อยู่ในรายชื่อที่รอยืนยันราคา")
        now = self._clock()
        settlement = Settlement(symbol, price, source, now, fill_day(now))
        if not self._store.add_settlement(season.id, settlement):
            raise SeasonConflictError(f"ยืนยันราคาของ {symbol} ไปแล้ว")
        return settlement

    def announce(self, title: str, detail: str, link: str) -> Announcement:
        """News for all contestants. The background job lets them answer it."""
        season = self._store.latest_season()
        if season is None or season.status != "active" or not self._store.rounds(season.id):
            raise SeasonConflictError("ประกาศได้เมื่อผู้แข่งเลือกหุ้นแล้วเท่านั้น")
        if not scan_untrusted_text(f"{title}\n{detail}").is_safe:
            raise ValueError("ข้อความนี้มีส่วนที่คล้ายคำสั่งถึง AI ลองเขียนใหม่เป็นข่าวล้วน ๆ")
        if any(a.title.casefold() == title.casefold() for a in self._store.announcements(season.id)):
            raise SeasonConflictError("ประกาศเรื่องนี้ไปแล้ว")
        made = self._store.add_announcement(season.id, title, detail, link, self._clock())
        if made is None:
            raise SeasonConflictError("ไม่มีฤดูกาลที่กำลังแข่ง")
        return made

    def predict(self, number: int, champion: str, below_monkey: Optional[str]) -> Prediction:
        """The user's guess about the coming round, or about today's until orders close. It cannot be changed."""
        season = self._store.latest_season()
        now = self._clock()
        coming = None if season is None else _round_to_guess(season, self._store.rounds(season.id), now)
        if season is None or coming is None or coming[0] != number:
            raise SeasonConflictError("รอบนี้ปิดรับคำทายแล้ว")
        players = {c.id for c in self._store.contestants(season.id) if not c.is_benchmark}
        if champion not in players or below_monkey not in {None, *players} - {"monkey"}:
            raise ValueError("ไม่มีผู้แข่งรายนี้")
        prediction = Prediction(number, "you", champion, below_monkey, now)
        if not self._store.add_prediction(season.id, prediction):
            raise SeasonConflictError("ทายรอบนี้ไปแล้ว แก้คำทายไม่ได้")
        return prediction

    def see_to_data(self, step: str, what: Optional[str]) -> None:
        """What the user wants of a round that waits: to have `what` fetched again, or with None to go on as it is."""
        season = self._store.latest_season()
        now = self._clock()
        day = None if season is None else self._day_to_open(season, self._store.rounds(season.id), now)
        if season is None or day is None:
            raise SeasonConflictError("ไม่มีรอบที่กำลังเตรียม")
        kept = self._store.parts_named(season.id, day, "ready-")
        state = readiness_view(kept, closing_time(day), now)
        if state is None or not state["waiting"] or state["step"] != step:
            raise SeasonConflictError("รอบนี้ไม่ได้รอแล้ว กดโหลดใหม่เพื่อดูสถานะล่าสุด")
        if what is None and not state["can_go_on"]:
            raise SeasonConflictError("ยังไม่มีรายชื่อหุ้นให้เลือก จึงไปต่อไม่ได้")
        part = GO_ON + step if what is None else f"{AGAIN}{1 + sum(name.startswith(AGAIN) for name in kept)}"
        if not self._store.add_request(season.id, day, part, {"at": stamp(now), "what": what}):
            raise SeasonConflictError("สั่งไปแล้ว")

    # --- the background job ----------------------------------------------------------------------

    def is_playing(self) -> bool:
        season = self._store.latest_season() if self._enabled else None
        return season is not None and season.status == "active"

    def run(self) -> Dict[str, Any]:
        """Do whatever is due. A problem in one part does not keep the other from being done."""
        if not self._enabled:
            return {"status": "disabled"}
        season = self._store.latest_season()
        if season is None or season.status != "active":
            return {"status": "no_season"}
        done: Dict[str, Any] = {"status": "ok", "booked": [], "opened_round": None, "events": []}
        problems = []
        books_in_order = False
        waiting: List[str] = []
        troubles: Dict[str, str] = {}
        held = ""  # the page tells more about it than a line could, so it is not noted
        started = self._clock()
        finished = self._rounds_finished(season)
        try:
            done["booked"] = [day.isoformat() for day in self._book_sessions(season)]
            books_in_order = True
        except ArenaError as exc:
            problems.append(str(exc))
        except Exception:
            log.exception("[ARENA] | booking failed | season %d", season.id)
            problems.append("ปิดบัญชีไม่สำเร็จ ดูรายละเอียดใน log")
        try:
            done["opened_round"] = self._open_round(season, started, books_in_order)
            if done["opened_round"] is not None:
                self._tell_opened(season, done["opened_round"])
        except DataNotReadyError as exc:
            held = str(exc)
            if exc.is_new:
                self._tell("สนามแข่งพอร์ต: ข้อมูลยังไม่ครบ", "เปิดหน้าสนามเพื่อดึงใหม่หรือให้ไปต่อ")
        except AiNotReadyError as exc:
            waiting.append(str(exc))
            troubles.update({exc.trouble: str(exc)} if exc.trouble else {})
        except ArenaError as exc:
            problems.append(str(exc))
        except Exception:
            log.exception("[ARENA] | opening a round failed | season %d", season.id)
            problems.append("เปิดรอบไม่สำเร็จ ดูรายละเอียดใน log")
        if books_in_order:  # answers are limited by what is held
            silent: List[str] = []
            try:
                found = self._events.run(season, started, silent)
                done["events"] = [headline(h) for batch in found for h in batch.happenings]
            except AiNotReadyError as exc:
                waiting.append(str(exc))
                troubles.update({exc.trouble: str(exc)} if exc.trouble else {})
            except ArenaError as exc:
                problems.append(str(exc))
            except Exception:
                log.exception("[ARENA] | events failed | season %d", season.id)
                problems.append("ตรวจเหตุการณ์ไม่สำเร็จ ดูรายละเอียดใน log")
            waiting += silent
            troubles.update({NO_ANSWER: said for said in silent})
            self._tell_results(season, finished, started)
        self._tell_troubles(season, {**troubles, **{p: p for p in problems}})
        error = " / ".join(problems) or None
        self._store.note_run(season.id, self._clock(), " / ".join(filter(None, [error, *waiting])) or None)
        if error:
            done.update(status="problem", error=error)
        elif held or waiting:
            done.update(status="preparing", waiting_for=" / ".join(filter(None, [held, *waiting])))
        return done

    def _rounds_finished(self, season: Season) -> int:
        return self._finished_of(self._store.latest_season() or season)  # which may just have ended

    def _tell_events(self, found: Sequence[EventBatch]) -> None:
        """Called once, when they are stored: answering them may fail and be tried again."""
        if news := [headline(h) for batch in found if not batch.missed for h in batch.happenings]:
            self._tell("สนามแข่งพอร์ต: มีเหตุการณ์", " · ".join(news[:4]))

    def _tell_lacking(self, batch: EventBatch, items: Sequence[Mapping[str, Any]], is_trying: bool) -> None:
        about = " · ".join(headline(h) for h in batch.happenings[:2])
        then = "กำลังลองดึงใหม่ ไม่เกิน 2 ชั่วโมง" if is_trying else "AI ตอบด้วยข้อมูลเท่าที่มี"
        self._tell("สนามแข่งพอร์ต: ข้อมูลของเหตุการณ์ไม่ครบ", f"{about} | ขาด {in_words(items)} | {then}")

    def _tell_opened(self, season: Season, number: int) -> None:
        try:
            opened = next(r for r in self._store.rounds(season.id) if r.number == number)
            decisions = [d for d in self._store.decisions(season.id) if d.round_number == number]
            text = opened_in_words(opened.fill_on, self._store.contestants(season.id), decisions)
            self._notify(f"{TITLE}เปิดรอบที่ {number} แล้ว", text)
        except Exception:
            log.exception("[ARENA] | the notice was not sent | round %d", number)

    def _tell_troubles(self, season: Season, troubles: Mapping[str, str]) -> None:
        try:
            tell_troubles(self._store, season, self._clock(), troubles, self._notify)
        except Exception:
            log.exception("[ARENA] | the notice was not sent | season %d", season.id)

    def _tell(self, title: str, text: str) -> None:
        try:
            self._notify(title, text)
        except Exception:
            log.exception("[ARENA] | the notice was not sent | %s", title)

    def _tell_results(self, season: Season, finished_before: int, started: datetime) -> None:
        """A notice when a round has ended, and once a week."""
        try:
            finished = self._rounds_finished(season)
            if finished > finished_before:
                champion = self.overview()["rounds"][finished - 1]["champion"]
                name = next((c.name for c in self._store.contestants(season.id) if c.id == champion), None)
                self._notify(f"สนามแข่งพอร์ต: จบรอบที่ {finished}", f"แชมป์ประจำรอบคือ {name}" if name else "รอบนี้ไม่มีแชมป์เดี่ยว")
            week = last_week(SeasonBooks(self._store, season))
            if week is None or self._clock().astimezone(BANGKOK_TZ).date() - week["last_day"] > timedelta(days=3):
                return
            if "week" not in self._store.preparation(season.id, week["last_day"], "week"):
                with self._ai.preparing(season, week["last_day"], started, closing_time(entry_day(started))) as work:
                    work.freeze("week", lambda: {"lines": week["lines"]})
                self._notify("สนามแข่งพอร์ต: สรุปสัปดาห์", " · ".join(week["lines"]))
        except Exception:
            log.exception("[ARENA] | the notice was not sent | season %d", season.id)

    # Opening a round ------------------------------------------------------------------------------

    def _open_round(self, season: Season, started: datetime, books_in_order: bool) -> Optional[int]:
        rounds = self._store.rounds(season.id)
        day = self._day_to_open(season, rounds, self._clock())
        if day is None:
            return None
        with self._ai.preparing(season, day, started, closing_time(day)) as work:
            return self._prepare_and_open(season, rounds, day, work, books_in_order)

    def _day_to_open(self, season: Season, rounds: Sequence[Round], now: datetime) -> Optional[date]:
        """The open that the round due now is for. None when none is due."""
        if season.status != "active" or len(rounds) >= season.rules.rounds:
            return None
        day = entry_day(now)
        if not self._store.preparation(season.id, day, "start"):
            day = round_day(now)  # what has begun is finished, but nothing is begun too late to be finished
        if month_of(day) < season.first_month:
            return None
        if rounds:
            if month_of(day) <= rounds[-1].month:
                return None
            before = previous_session(day)
            if month_of(before) <= rounds[-1].month and get_last_completed_regular_session(now - SETTLE_TIME) < before:
                return None  # the last session of the round before is still to come
        return day

    def _prepare_and_open(
        self, season: Season, rounds: Sequence[Round], day: date, work: Preparing, books_in_order: bool
    ) -> Optional[int]:
        rules = season.rules
        players = self._store.contestants(season.id)
        thinkers = [c for c in players if c.kind == "ai"]
        if thinkers and work.part("start") is None:
            work.refresh_economy()
        frozen = work.freeze("start", lambda: self._start_of(season, rounds, day, thinkers, work, books_in_order))
        stocks = [
            Stock(s["symbol"], s["name"], s["sector"], {k: int(v) for k, v in s["ranks"].items()}, tuple(s["member_of"]))
            for s in frozen["stocks"]
        ]
        pool = build_pool(stocks, rules)
        number = len(rounds) + 1
        held = {c: {s: Decimal(w) for s, w in weights.items()} for c, weights in frozen["held"].items()}
        start = RoundStart([s.symbol for s in pool], frozen["rows"], held, frozen["borrowed"], int(frozen["seed"]), frozen["macro"], frozen["bought"])
        portfolios = work.portfolios(thinkers, start, number)
        known = {**self._stocks(season), **{s.symbol: s for s in stocks}}
        ours = self._our_picks(frozen["formula"], pool, known, rules)

        now = self._clock()
        if now >= closing_time(day):
            raise StockListUnavailableError("เลือกหุ้นเสร็จหลัง 20:00 น. เลื่อนไปใช้ราคาเปิดวันทำการถัดไป")
        decisions = [self._decide(c, number, stocks, pool, portfolios, ours, rules) for c in players]
        in_pool = {s.symbol for s in pool}
        chosen = {p.symbol for d in decisions for p in d.picks}
        random_seed = self._new_seed()
        packet = RoundPacket(
            pool=pool,
            outside_pool=[known[symbol] for symbol in sorted(chosen - in_pool - {BENCHMARK})],
            random_books=random_books(pool, random_seed, rules),
            random_seed=random_seed,
        )
        opened = Round(number, month_of(day), now, day, date.fromisoformat(frozen["as_of"]), frozen["recipe_version"])
        guess = monkey_guess([c.id for c in players if not c.is_benchmark], self._new_seed())
        if not self._store.open_round(season.id, opened, packet, decisions, Prediction(number, "monkey", *guess, now)):
            return None
        log.info("[ARENA ROUND %d] | %d stocks on the list | fills on %s", number, len(pool), opened.fill_on)
        return number

    def _decide(
        self,
        contestant: Contestant,
        number: int,
        stocks: Sequence[Stock],
        pool: Sequence[Stock],
        portfolios: Mapping[str, Portfolio],
        ours: Tuple[Pick, ...],
        rules: Rules,
    ) -> Decision:
        if contestant.kind == "ai":  # its rules were checked together with its answers
            found = portfolios[contestant.id]
            return Decision(number, contestant.id, found.picks, None, found.status)
        if contestant.kind == "formula":
            return Decision(number, contestant.id, ours, None)
        seed = self._new_seed()
        picks = choose(contestant, stocks, pool, seed, rules)
        sectors = {s.symbol: s.sector for s in stocks}
        if not contestant.is_benchmark and (broken := violations(picks, sectors, sectors, rules)):
            raise ValueError(f"{contestant.id}: {'; '.join(broken)}")
        return Decision(number, contestant.id, picks, seed if contestant.kind == "monkey" else None)

    @staticmethod
    def _our_picks(
        frozen: Mapping[str, Any], pool: Sequence[Stock], known: Mapping[str, Stock], rules: Rules
    ) -> Tuple[Pick, ...]:
        held = {symbol: Decimal(weight) for symbol, weight in frozen["held"].items()}
        sectors = {symbol: stock.sector for symbol, stock in known.items()}
        facts = {symbol: Facts.from_dict(raw) for symbol, raw in frozen["facts"].items()}
        picks = our_picks(pool, facts, held, sectors, rules, refill=frozen["refill"])
        if broken := violations(picks, sectors, {s.symbol for s in pool}, rules, held):
            raise ValueError(f"house formula: {'; '.join(broken)}")
        return picks

    def _start_of(
        self, season: Season, rounds: Sequence[Round], day: date, thinkers: Sequence[Contestant], work: Preparing, books_in_order: bool
    ) -> Dict[str, Any]:
        """Everything a round is opened from, as it is on this day. Raises AiNotReadyError while something is lacking."""
        stock_list, is_new = self._list_for(day, season.rules, work)
        macro = self._ai.macro(day, season.rules) if thinkers else {}
        checked = [item("list", "ready" if is_new else "old", stock_list.as_of, have=len(stock_list.stocks))]
        if rounds:  # the contestants choose from what they hold
            checked.append(item("books", "ready" if books_in_order else "old"))
        work.check(BEFORE_START, [*checked, *(work.economy_items(macro) if thinkers else [])])
        pool = build_pool(stock_list.stocks, season.rules)
        if len(pool) < season.rules.picks:
            raise StockListUnavailableError("รายชื่อหุ้นจาก Screener มีไม่พอเปิดรอบ")
        held = self._weights_held(season, rounds, [c.id for c in thinkers]) if thinkers else {}
        known = {**self._stocks(season), **{s.symbol: s for s in stock_list.stocks}}
        books = SeasonBooks(self._store, season, rounds)
        our_book = books.now[OURS]
        our_held = self._weights_held(season, rounds, [OURS])[OURS]
        rows: Dict[str, Any] = {}
        for symbol in {s.symbol for s in pool}.union(*(w.keys() for w in held.values())) if thinkers else ():
            rows[symbol] = stock_list.rows.get(symbol) or {
                "name": known[symbol].name, "sector": known[symbol].sector, "values": {}, "flags": [], "next_earnings": None,
            }
        if rows:
            work.extend_lease()
            rows = self._with_momentum(rows, day)
        return {
            "as_of": stock_list.as_of.isoformat(),
            "recipe_version": stock_list.recipe_version,
            "stocks": [
                {"symbol": s.symbol, "name": s.name, "sector": s.sector, "ranks": dict(s.ranks), "member_of": s.member_of}
                for s in stock_list.stocks
            ],
            "rows": rows,
            "held": {c: {s: str(w) for s, w in weights.items()} for c, weights in held.items()},
            "bought": {c: {s: told for s, told in books.bought(c).items() if s in weights} for c, weights in held.items()},
            "borrowed": self._borrowed(season, rounds, [c.id for c in thinkers]),
            "seed": self._new_seed(),
            "macro": macro,
            "formula": {
                "held": {symbol: str(weight) for symbol, weight in our_held.items()},
                "refill": our_book.stop_level is not None,
                "facts": {
                    symbol: stock_list.facts[symbol].to_dict()
                    for symbol in sorted({s.symbol for s in pool} | our_held.keys()) if symbol in stock_list.facts
                },
            },
        }

    def _with_momentum(self, rows: Mapping[str, Mapping[str, Any]], day: date) -> Dict[str, Any]:
        """The stock list only estimates the gain without the last month. That is good enough to rank by, not to quote."""
        try:
            prices = self._prices.fetch(sorted(rows), day - MOMENTUM_PRICES)
        except PricesUnavailableError as exc:
            log.warning("[ARENA ROUND] | momentum stays an estimate | %s", exc)
            return dict(rows)
        exact = {s: found for s in rows if (found := momentum(prices.get(s, {}))) is not None}
        return {
            s: {**row, "values": {**row["values"], "momentum_12_1_pct": exact[s]}} if s in exact else row for s, row in rows.items()
        }

    def _borrowed(self, season: Season, rounds: Sequence[Round], names: Sequence[str]) -> Dict[str, List[str]]:
        """Stocks each took over from others in an earlier debate and has not proposed since."""
        decisions = {(d.round_number, d.contestant_id): d for d in self._store.decisions(season.id)}
        found: Dict[str, FrozenSet[str]] = dict.fromkeys(names, frozenset())
        for opened in rounds:
            saved = self._store.preparation(season.id, opened.fill_on)
            for name in names:
                decision = decisions.get((opened.number, name))
                if decision and decision.status != "kept" and "lists" in saved:
                    found[name] = borrowed_stocks(
                        found[name], [p.symbol for p in decision.picks], saved["lists"][name], saved["start"]["held"].get(name, {})
                    )
        return {name: sorted(symbols) for name, symbols in found.items()}

    def _weights_held(self, season: Season, rounds: Sequence[Round], names: Sequence[str]) -> Dict[str, Dict[str, Decimal]]:
        """Share of each stock at the last booked close, rounded down so that holding on is never buying."""
        books = SeasonBooks(self._store, season, rounds)
        found = {}
        for name in names:
            book = books.now[name]
            value = book.days[-1].value if book.days else season.rules.start_cash
            weights = {h.symbol: (h.shares * h.price / value).quantize(WEIGHT_STEP, ROUND_DOWN) for h in book.holdings}
            found[name] = {symbol: weight for symbol, weight in weights.items() if weight}
        return found

    def _list_for(self, day: date, rules: Rules, work: Preparing) -> Tuple[StockList, bool]:
        """The list, and whether it was made today."""
        latest = self._stock_list.latest()
        if latest is not None and latest.built_at.astimezone(BANGKOK_TZ).date() == self._clock().astimezone(BANGKOK_TZ).date():
            return latest, True
        try:
            return self._stock_list.refresh(), True
        except StockListUnavailableError:
            if latest is not None and sessions_between(latest.as_of, day) <= rules.max_list_age:
                return latest, False
            work.check(BEFORE_START, [item("list", "missing", latest.as_of if latest else None)])
            if closing_time(day) - self._clock() > SEE_TO_IT_BEFORE:
                raise StockListUnavailableError("อัปเดตรายชื่อหุ้นไม่สำเร็จ จะลองใหม่รอบถัดไป") from None
            raise StockListUnavailableError("รายชื่อหุ้นเก่าเกินไป เลื่อนรอบไปวันทำการถัดไป") from None

    # Booking --------------------------------------------------------------------------------------

    def _book_sessions(self, season: Season) -> List[date]:
        now = self._clock()
        rounds = self._store.rounds(season.id)
        if not rounds:
            return []
        books = SeasonBooks(self._store, season, rounds)
        old = books.sessions
        last = old[-1].day if old else None
        end = _last_day(rounds, season.rules)
        due = _due_days(next_session(last) if last else rounds[0].fill_on, end, now)
        if not due:
            self._end_if_over(season, last, end, now)
            return []

        # Random books draw from the pool, which the equal-weight book holds whole, so it speaks for them.
        before = [*books.now.values(), *books.shadows_now()]
        stuck = halted(before, season.rules)
        # A day is priced once and for all, so everything that may ever be asked about it has to be in here.
        wanted = {BENCHMARK, *held_symbols(before), *order_symbols(books.orders, last), *books.shadow_symbols()}
        for book in before:
            wanted.update(book.waiting)
        if last is None or rounds[-1].fill_on > last:
            wanted.update(p.symbol for orders in books.random_orders for p in orders[-1].picks)

        # Nothing is locked while the prices are being fetched.
        fetched = self._prices.fetch(sorted(wanted), min(due) - LOOK_BACK)
        new, settled_to = _finished_sessions(due, wanted, set(stuck), fetched, now)
        if not new:
            self._end_if_over(season, settled_to, end, now)
            return []
        corrections = [*books.corrections, *_late_actions(old, fetched, new[0].day, books.corrections)]
        sessions = [*old, *new]
        after = {name: books.work_out(name, sessions, corrections) for name in books.orders}
        self._check_booked_days(season, after)
        drawn = [books.random_book(orders, sessions, corrections) for orders in books.random_orders]

        fresh = {session.day for session in new}
        booking = Booking(
            sessions=new,
            corrections=[c for c in corrections if c.booked_on in fresh],
            values={name: [d for d in book.days if d.day in fresh] for name, book in after.items()},
            trades={name: [t for t in book.trades if t.day in fresh] for name, book in after.items()},
            random_values={
                session.day: sorted(book.days[len(old) + i].value for book in drawn)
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
            "next_start": {
                "practice": round_day(now),
                "season": self._start_of_a_season(now),
                "press_before": closing_time(round_day(now)) - TIME_TO_PREPARE,
            },
            "rounds": [],
            "players": [],
            "standings": [],
            "chart": None,
            "halted": [],
            "rivals": [],
            "guessing": None,
            "readiness": None,
            "weather": {"storm": False, "headline": None},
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
                "min_picks": season.rules.min_picks,
                "max_picks": season.rules.max_picks,
                "shortlist": season.rules.shortlist,
                "max_borrowed": season.rules.max_borrowed,
                "max_weight_pct": season.rules.max_weight * 100,
                "max_sector_pct": season.rules.max_sector * 100,
                "ai_model": season.ai.model if season.ai else None,
                "per_sector": season.rules.per_sector,
                "buy_quality": season.rules.buy_quality,
                "buy_value": season.rules.buy_value,
                "buy_dividend_years": season.rules.buy_dividend_years,
                "keep_quality": season.rules.keep_quality,
                "keep_value": season.rules.keep_value,
                "cost_pct": season.rules.cost_rate * 100,
                "half_at_pct": season.rules.half_at * 100,
                "cash_at_pct": season.rules.cash_at * 100,
                "unusual_move": season.rules.unusual_move,
                "market_move_pct": season.rules.market_move * 100,
                "vix_level": season.rules.vix_level,
                "stock_answers": season.rules.stock_answers,
                "stock_turnover_pct": season.rules.stock_turnover * 100,
                "wide_answers": season.rules.wide_answers,
                "wide_turnover_pct": season.rules.wide_turnover * 100,
                "reveal_after": season.rules.reveal_after,
                "medal_answer_pts": season.rules.medal_answer,
                "medal_hold_pts": season.rules.medal_hold,
                "medal_month_pts": season.rules.medal_month,
                "created_at": season.created_at,
                "last_run_at": season.last_run_at,
                "last_error": season.last_error,
                "booked_to": days[-1] if days else None,
                "next_round_on": _next_round_day(season, rounds, now),
                "opening_for": self._day_to_open(season, rounds, now),
            },
            rounds=[{"number": r.number, "month": r.month, "fill_on": r.fill_on, "list_as_of": r.list_as_of} for r in rounds],
        )
        shown["players"] = [{"id": c.id, "name": c.name, "kind": c.kind} for c in contestants if not c.is_benchmark]
        shown["guessing"] = self._guessing(season, rounds, {}, now)
        if day := shown["season"]["opening_for"]:
            shown["readiness"] = readiness_view(self._store.parts_named(season.id, day, "ready-"), closing_time(day), now)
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
        done = [{c.id: gains[c.id][i] for c in contestants if not c.is_benchmark} for i in range(finished)]
        shown["guessing"] = self._guessing(season, rounds, dict(zip((r.number for r in rounds), done)), now)
        shown["rivals"] = [
            dict(zip(("ai", "formula", "won", "lost", "drawn"), (ai, formula, *scoring.record(
                [r[ai] for r in done], [r[formula] for r in done]
            ))))
            for ai, formula in RIVALS if ai in gains and formula in gains
        ]
        books = SeasonBooks(self._store, season, rounds)
        halted_now = self._halted(books)
        shown["weather"] = weather(books, self._store.events(season.id))
        names = self._stocks(season)
        shown.update(
            standings=self._standings(season, contestants, books, values, random_values[days[-1]], gains, champions),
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

    def _guessing(
        self, season: Season, rounds: Sequence[Round], results: Mapping[int, Mapping[str, Decimal]], now: datetime
    ) -> Dict[str, Any]:
        """The round that can be guessed now, and how the user and the monkey have done in finished ones."""
        guesses = self._store.predictions(season.id)
        coming = _round_to_guess(season, rounds, now)
        history = []
        for number, gains in results.items():
            champion, worse = scoring.champion(gains), scoring.below(gains, "monkey")
            for g in guesses:
                if g.round_number == number:
                    history.append({
                        "number": number, "who": g.who, "champion": g.champion, "below_monkey": g.below_monkey,
                        "champion_right": g.champion == champion,
                        "below_right": g.below_monkey in worse if g.below_monkey else not worse,
                    })
        mine = next((g for g in guesses if coming and (g.round_number, g.who) == (coming[0], "you")), None)
        return {
            "round": coming and {
                "number": coming[0], "closes_at": closing_time(coming[1]),
                "mine": mine and {"champion": mine.champion, "below_monkey": mine.below_monkey},
            },
            "history": history,
        }

    def _start_of_a_season(self, now: datetime) -> date:
        """The first day of one that counts, if it is started now."""
        return max(round_day(now), first_session(first_month(now, False, self._rules)))

    def calendar(self, month: Optional[str]) -> Dict[str, Any]:
        """The days of a month, this one when none is named."""
        now = self._clock()
        today = now.astimezone(BANGKOK_TZ).date()
        season = self._store.latest_season()
        rounds = self._store.rounds(season.id) if season else []
        champions = {}
        if season and (finished := self._finished_of(season)):
            gains = {
                c.id: scoring.round_gains(
                    [(d.day, d.value) for d in self._store.values(season.id)[c.id]], [r.fill_on for r in rounds], season.rules.start_cash
                )
                for c in self._store.contestants(season.id) if not c.is_benchmark
            }
            champions = {r.number: scoring.champion({c: g[i] for c, g in gains.items()}) for i, r in enumerate(rounds[:finished])}
        if season and season.status == "active":
            coming = self._day_to_open(season, rounds, now) or _next_round_day(season, rounds, now)
        else:
            coming = self._start_of_a_season(now)
        return calendar_view(
            month or month_of(today), today, season, rounds, champions, self._store.events(season.id) if season else [], coming
        )

    def events(self) -> Dict[str, Any]:
        """Every event of the season with what each contestant did, newest first, and the past week."""
        season = self._store.latest_season()
        if season is None:
            return {"can_announce": False, "reveal_after": self._rules.reveal_after, "events": [], "waiting": [], "week": None}
        return events_view(
            SeasonBooks(self._store, season), self._store.events(season.id), self._store.announcements(season.id), self._stocks(season)
        )

    def review(self) -> Dict[str, Any]:
        """Finished rounds, the season so far and the hall of fame."""
        return season_review(self._store, self._finished_of, self._stocks)

    def _finished_of(self, season: Season) -> int:
        return _finished_rounds(self._store.rounds(season.id), sorted(self._store.random_values(season.id)), season)

    def talk(self, number: int) -> Dict[str, Any]:
        """How the AI contestants chose in one round."""
        season = self._store.latest_season()
        opened = next((r for r in self._store.rounds(season.id) if r.number == number), None) if season else None
        if season is None or opened is None:
            raise LookupError(f"ไม่พบรอบที่ {number}")
        return round_talk(
            self._store, season, opened, self._store.contestants(season.id), self._store.decisions(season.id), self._stocks(season)
        )

    def history(self) -> Dict[str, Any]:
        """Seasons, rounds and contestants that can be looked back at."""
        return season_list(self._store, self._store.seasons())

    def decision_trail(self, season_id: int, number: int, contestant_id: str) -> Dict[str, Any]:
        """Why one contestant chose as it did in one round of any season."""
        season = self._season(season_id)
        return History(self._store, season, contestant_id, self._stocks(season)).round(number, self._finished_of(season))

    def stock_trail(self, season_id: int, contestant_id: str, symbol: str) -> Dict[str, Any]:
        """What one contestant thought of one stock and did with it, round by round."""
        season = self._season(season_id)
        return History(self._store, season, contestant_id, self._stocks(season)).stock(symbol)

    def _season(self, season_id: int) -> Season:
        found = next((s for s in self._store.seasons() if s.id == season_id), None)
        if found is None:
            raise LookupError(f"ไม่พบฤดูกาล {season_id}")
        return found

    def _standings(
        self,
        season: Season,
        contestants: Sequence[Contestant],
        books: SeasonBooks,
        values: Mapping[str, Sequence[Any]],
        random_now: Sequence[Decimal],
        gains: Mapping[str, Sequence[Decimal]],
        champions: Mapping[int, Optional[str]],
    ) -> List[Dict[str, Any]]:
        start = season.rules.start_cash
        trades = self._store.trades(season.id)
        total = {c.id: scoring.gain(values[c.id][-1].value, start) for c in contestants}
        players = [c for c in contestants if not c.is_benchmark]
        effects = {c.id: books.effects(c.id) if c.kind in {"ai", "monkey"} else (None, None) for c in contestants}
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
                "events_pts": effects[c.id][0],
                "debate_pts": effects[c.id][1],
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
        books = SeasonBooks(self._store, season, rounds)
        result = books.work_out(contestant_id)
        stocks = self._stocks(season)
        decisions = [d for d in self._store.decisions(season.id) if d.contestant_id == contestant_id]
        reasons = {p.symbol: p.reason for d in decisions for p in d.picks}
        cites = cited_values(self._store, season, rounds, contestant_id) if found.kind == "ai" else {}
        latest = rounds[-1].fill_on if rounds else None
        for answer, _ in books.adjustments(contestant_id):
            if latest is not None and answer.fill_on >= latest:  # else chosen anew since
                reasons.update({c.symbol: c.reason for c in answer.changes})
                cites.update({s: list(values) for s, values in answer.cites.items()})
        value = result.days[-1].value if result.days else season.rules.start_cash

        def about(symbol: str) -> Dict[str, Any]:
            stock = stocks.get(symbol)
            return {"symbol": symbol, "name": stock.name if stock else symbol, "sector": stock.sector if stock else None}

        notes = why_sold(self._store, season, rounds, decisions) if found.kind == "formula" else {}

        def note(trade: Trade) -> str:
            if trade.side != "sell" or trade.reason != "rebalance":
                return ""
            opened = max((r for r in rounds if r.fill_on <= trade.day), key=lambda r: r.number)
            return notes.get((opened.number, trade.symbol), "")

        # Before the first fill there is nothing to hold yet, only the order.
        filled = bool(result.days)
        return {
            "id": found.id,
            "name": found.name,
            "kind": found.kind,
            "ai_status": decisions[-1].status if found.kind == "ai" and decisions else None,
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
                        "cites": cites.get(h.symbol, []),
                    }
                    for h in result.holdings
                ),
                key=lambda h: (-h["value"], h["symbol"]),
            ),
            "ordered": [
                {**about(p.symbol), "weight_pct": p.weight * 100, "reason": p.reason, "cites": cites.get(p.symbol, [])}
                for p in (decisions[-1].picks if decisions else ())
                if not filled or rounds[-1].fill_on > result.days[-1].day or p.symbol in result.waiting
            ],
            "trades": [
                {
                    **about(t.symbol), "day": t.day, "side": t.side, "why": t.reason, "note": note(t),
                    "shares": t.shares, "price": t.price, "cost": t.cost,
                }
                for t in reversed(result.trades)
            ],
        }

    def _halted(self, books: SeasonBooks) -> Dict[str, Any]:
        return halted([*books.now.values(), *books.shadows_now()], books.season.rules)

    def _stocks(self, season: Season) -> Dict[str, Stock]:
        return {
            s.symbol: s
            for _, packet in sorted(self._store.packets(season.id).items())
            for s in (*packet.pool, *packet.outside_pool)
        } | {s.symbol: s for answer in self._store.event_answers(season.id) for s in answer.stocks}


# --- days ----------------------------------------------------------------------------------------


def _last_day(rounds: Sequence[Round], rules: Rules) -> Optional[date]:
    """The season's last session, known once its last round has begun."""
    if len(rounds) < rules.rounds:
        return None
    return last_session(rounds[-1].month)


def _next_round_day(season: Season, rounds: Sequence[Round], now: datetime) -> Optional[date]:
    if season.status != "active" or len(rounds) >= season.rules.rounds:
        return None
    month = month_after(rounds[-1].month) if rounds else season.first_month
    return max(first_session(month), round_day(now))


def _round_to_guess(season: Season, rounds: Sequence[Round], now: datetime) -> Optional[Tuple[int, date]]:
    """Its number and the day on whose evening guessing ends."""
    if rounds and season.status == "active" and now < closing_time(rounds[-1].fill_on):
        return rounds[-1].number, rounds[-1].fill_on
    day = _next_round_day(season, rounds, now)
    return None if day is None else (len(rounds) + 1, day)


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
