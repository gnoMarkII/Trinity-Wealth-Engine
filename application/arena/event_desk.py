"""Finds events between two rounds and lets the contestants answer them.

An answer is traded at the first open after it was given. What was found, what everybody saw and what they said is
kept, so a run that stops halfway is carried on by the next and nothing is ever answered twice.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
import logging
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from application.arena.ai_round import AiRound, Content, Job, Preparing, cards_from, cited, to_keep
from application.arena.books import SeasonBooks, change_since
from application.arena.packet_builder import card_view, short_table, shuffled
from application.arena.ports import (
    ArenaPricesPort,
    ArenaStorePort,
    EventAnswer,
    EventBatch,
    PricesUnavailableError,
    ResearchPort,
    ResearchUnavailableError,
    Round,
    Season,
)
from application.arena.readiness import WITHOUT, Item, only_lacking, stocks_item
from core.arena.events import (
    EARNINGS,
    MARKET,
    MOVE,
    WORLD,
    Happening,
    Standing,
    broken_rules,
    is_known,
    market_event,
    monkey_answer,
    shrunk,
    turnover,
    unusual_move,
)
from core.arena.models import BENCHMARK, Bar, Change, Contestant, Rules, Stock
from core.arena.rules import WEIGHT_STEP, closing_time, entry_day, fill_day, month_of, next_session, previous_session, sessions_between
from core.arena.stock_card import NO_DATA, Card, Research, shown, wrong_citations, wrong_numbers
from core.market_calendar import BANGKOK_TZ, NY_TZ

log = logging.getLogger(__name__)

VIX = "^VIX"
START_FROM = time(6, 0)  # Thai time, when the last session is booked, so that one day makes one event
REPORT_HOURS = (6, 12, 19)  # Thai time: after the close there, once more, and after reports before the open
HISTORY = timedelta(days=100)  # calendar days that hold the usual sessions
NEW_PRICES_FOR = timedelta(days=5)
WAIT_FOR_DATA = timedelta(hours=2)
WAIT_FOR_VIX = timedelta(hours=12)
US_CLOSE = time(16, 0)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

History = Mapping[str, Mapping[date, Bar]]


@dataclass(frozen=True)
class Limits:
    """How much of its turnover and how many answers a contestant has left for this kind of event."""

    turnover: Decimal
    answers: int


class EventDesk:
    def __init__(
        self,
        store: ArenaStorePort,
        prices: ArenaPricesPort,
        research: ResearchPort,
        ai: AiRound,
        clock: Callable[[], datetime],
        new_seed: Callable[[], int],
        on_found: Callable[[Sequence[EventBatch]], None],
        on_lacking: Callable[[EventBatch, Sequence[Item], bool], None],
    ) -> None:
        self._store = store
        self._prices = prices
        self._research = research
        self._ai = ai
        self._clock = clock
        self._new_seed = new_seed
        self._on_found = on_found
        self._on_lacking = on_lacking  # the last says whether it is still being tried for

    def run(self, season: Season, started: datetime, waiting_for: List[str]) -> List[EventBatch]:
        """The events found by this run. Raises ArenaError when something has to be tried again.

        Who has not answered is added to `waiting_for`; it holds up neither the others nor the other events.
        """
        books = SeasonBooks(self._store, season)
        current = books.rounds[-1] if books.rounds else None
        if current is None or not books.sessions or books.sessions[-1].day < current.fill_on:
            return []  # nobody holds anything yet
        now = self._clock()
        here = now.astimezone(BANGKOK_TZ)
        if here.time() < START_FROM or month_of(fill_day(now)) != current.month:
            return []  # the next round chooses everything anew at that open
        with self._ai.preparing(season, here.date(), started, closing_time(entry_day(now))) as work:
            found = self._find(books, current, work, here)
            for batch in self._store.events(season.id):
                if batch.round_number == current.number:
                    self._answer(season, current, batch, work.on(batch.day), waiting_for)
        return found

    # --- finding ---------------------------------------------------------------------------------

    def _find(self, books: SeasonBooks, current: Round, work: Preparing, here: datetime) -> List[EventBatch]:
        rules = books.season.rules
        saved = self._store.events(books.season.id)
        responding = [c.id for c in books.contestants if c.kind in {"ai", "monkey"}]
        held = sorted({h.symbol for name in responding for h in books.now[name].holdings})
        known = [h for batch in saved for h in batch.happenings]
        days = self._days_to_scan(books, current, work)

        fresh: List[Happening] = []
        slot = max(hour for hour in REPORT_HOURS if hour <= here.hour)
        reports_read = work.part(f"reports-{slot}") is not None
        if not reports_read:
            try:
                fresh += self._reports(held, current.fill_on)
                reports_read = True
            except ResearchUnavailableError as exc:
                log.warning("[ARENA EVENTS] | reports | %s", exc)
        fresh = _new_ones(fresh, known)
        checked = []
        if days:
            history = self._prices.fetch([*held, BENCHMARK, VIX], days[0] - HISTORY)
            for day in days:
                fresh = _with_moves(fresh, known, self._moves(held, history, day, [*known, *fresh], rules))
                # Looked at again until it has a VIX; what was found already is known by then
                if day in history.get(VIX, {}) or self._clock() - datetime.combine(day, US_CLOSE, NY_TZ) > WAIT_FOR_VIX:
                    checked.append(day)
        heard = {h.number for h in known if h.kind == WORLD}
        fresh += [
            Happening(WORLD, a.made_at.astimezone(BANGKOK_TZ).date(), title=a.title, detail=a.detail, link=a.link, number=a.number)
            for a in self._store.announcements(books.season.id)
            if a.number not in heard and a.made_at >= current.submitted_at
        ]

        # Sessions whose open has passed
        latest = previous_session(fill_day(self._clock()))
        batches = []
        for missed in (True, False):
            some = [h for h in fresh if (sessions_between(h.day, latest) > rules.event_max_age) == missed]
            if some:
                batch = EventBatch(len(saved) + len(batches) + 1, current.number, here.date(), self._clock(), tuple(some), missed)
                work.extend_lease()
                self._store.add_event(books.season.id, work.holder, batch)
                batches.append(batch)
                log.info("[ARENA EVENT %d] | %s | missed %s", batch.number, ", ".join(h.symbol or h.kind for h in some), missed)
        if batches:
            self._on_found(batches)
        # Noted last: a run that dies before this finds the same again, and what is known is left out.
        for day in checked:
            work.on(day).freeze("scan", lambda: {"at": self._clock().isoformat()})
        if reports_read:
            work.freeze(f"reports-{slot}", lambda: {"at": self._clock().isoformat()})
        return batches

    @staticmethod
    def _days_to_scan(books: SeasonBooks, current: Round, work: Preparing) -> List[date]:
        days: List[date] = []
        for session in reversed(books.sessions):
            if session.day < current.fill_on or work.on(session.day).part("scan") is not None:
                break
            days.insert(0, session.day)
        return days

    def _reports(self, held: Sequence[str], since: date) -> List[Happening]:
        found = []
        for symbol, reports in sorted(self._research.reports(held, since).items()):
            for r in reports:
                facts = {"eps_usd": r.eps}
                if r.expected is not None:
                    facts["eps_expected_usd"] = r.expected
                    if r.expected:
                        facts["eps_surprise_pct"] = (r.eps - r.expected) / abs(r.expected) * 100
                found.append(_rounded(Happening(EARNINGS, r.day, symbol, facts)))
        return found

    def _moves(self, held: Sequence[str], history: History, day: date, known: Sequence[Happening], rules: Rules) -> List[Happening]:
        index, vix = history.get(BENCHMARK, {}), history.get(VIX, {})
        if day not in index:
            raise PricesUnavailableError(f"ยังไม่มีราคา {BENCHMARK} วันที่ {day.isoformat()} สำหรับตรวจเหตุการณ์ จะลองใหม่")
        if day not in vix:
            log.warning("[ARENA EVENTS] | %s | no VIX, only the index is checked", day)
        storms = [h.day for h in known if h.kind == MARKET]
        found = [
            market_event(index, vix, day, max(storms, default=None), rules),
            *(unusual_move(symbol, history[symbol], index, day, rules) for symbol in held if symbol in history),
        ]
        return [_rounded(h) for h in found if h is not None]

    # --- answering -------------------------------------------------------------------------------

    def _answer(self, season: Season, current: Round, batch: EventBatch, work: Preparing, waiting_for: List[str]) -> None:
        books = SeasonBooks(self._store, season)
        done = {a.contestant_id for a in books.answers if a.event_number == batch.number}
        waiting = [c for c in books.contestants if c.kind in {"ai", "monkey"} and c.id not in done]
        if not waiting:
            return
        rules = season.rules
        latest = previous_session(fill_day(self._clock()))
        newest = max(h.day for h in batch.happenings)
        too_late = batch.missed or sessions_between(newest, latest) > rules.event_max_age
        symbols = [h.symbol for h in batch.happenings if h.symbol]
        thinking: List[Tuple[Contestant, Standing, Limits]] = []
        for c in waiting:
            now = standing_of(books, c.id)
            limits = limits_left(self._store.events(season.id), books.answers, c.id, batch, rules)
            status = None
            if not batch.is_wide and not any(s in now.weights for s in symbols):
                status = "unconcerned"
            elif too_late:
                status = "missed"
            elif now.sold_out:
                status = "stopped"
            elif limits.answers <= 0 or limits.turnover <= 0:
                status = "quota"
            if status is not None:
                self._save(season, current, work, EventAnswer(batch.number, c.id, status, self._clock()))
            elif c.kind == "monkey":
                self._monkey(season, current, batch, work, books, now, limits)
            else:
                thinking.append((c, now, limits))
        if thinking:
            silent = self._think(season, current, batch, work, books, thinking)
            if silent and (said := work.no_answer_from(silent)) not in waiting_for:
                waiting_for.append(said)

    def _save(self, season: Season, current: Round, work: Preparing, answer: EventAnswer) -> None:
        now = self._clock()
        if answer.changes:
            answer = replace(answer, fill_on=fill_day(now))
            if month_of(fill_day(now)) != current.month:  # the new round has the next open
                answer = replace(answer, status="missed", changes=(), fill_on=None)
        work.extend_lease()
        self._store.add_event_answer(season.id, work.holder, answer)

    def _monkey(
        self, season: Season, current: Round, batch: EventBatch, work: Preparing, books: SeasonBooks, now: Standing, limits: Limits
    ) -> None:
        start = self._store.preparation(season.id, current.fill_on, "start")["start"]
        listed = {s["symbol"]: s for s in start["stocks"]}
        sectors = {**{s: "" for s in now.weights}, **{symbol: s["sector"] for symbol, s in listed.items()}}
        seed = self._new_seed()
        affected = sorted({h.symbol for h in batch.happenings if h.symbol and h.symbol in now.weights})
        changes, why = monkey_answer(affected, batch.is_wide, now, sectors, limits.turnover, seed, season.rules)
        self._save(season, current, work, EventAnswer(
            batch.number, "monkey", "changed" if changes else "kept", self._clock(), tuple(changes), why, seed=seed,
            stocks=tuple(
                Stock(c.symbol, listed[c.symbol]["name"], listed[c.symbol]["sector"], {}, ())
                for c in changes if c.symbol not in now.weights
            ),
        ))

    # The AI contestants --------------------------------------------------------------------------

    def _think(
        self, season: Season, current: Round, batch: EventBatch, work: Preparing, books: SeasonBooks,
        thinking: Sequence[Tuple[Contestant, Standing, Limits]],
    ) -> List[Contestant]:
        """Those who have not answered yet."""
        def part(name: str) -> Dict[str, Any]:
            return self._store.preparation(season.id, current.fill_on, name).get(name) or {}

        start, lists = part("start"), part("lists")
        in_pool = {s.symbol for s in self._store.packets(season.id)[current.number].pool}
        rows = start["rows"]
        own = {c.id: ({*lists.get(c.id, ()), *now.weights} if batch.is_wide else set(now.weights)) & rows.keys() for c, now, _ in thinking}
        affected = {h.symbol for h in batch.happenings if h.symbol}
        everyones: Set[str] = set().union(*own.values())
        seen = work.freeze(
            f"event-{batch.number}", lambda: self._packet(season, current, batch, work, affected & everyones, everyones)
        )
        self._note_lacking(batch, work, seen.get("lacking", []), is_final=True)
        # Data of the round, replaced by what was fetched for this event
        cards = cards_from(sorted(everyones), rows, {**part("research"), **seen["research"]}, batch.day)
        jobs, checked = [], {}
        for c, now, limits in thinking:
            mine = {s: cards[s] for s in own[c.id]}
            allowed = set(mine) if batch.is_wide else affected & now.weights.keys()
            buyable = allowed & in_pool
            events = _with_own_names([h for h in batch.happenings if h.symbol is None or h.symbol in now.weights])
            known = self._known(batch, events, mine, now, seen, limits)
            sectors = {**{s: "" for s in now.weights}, **{s: card.sector for s, card in mine.items()}}
            bought = books.bought(c.id)
            data = {
                "rules": _rules_view(now, limits, batch.is_wide, season.rules),
                "events": [_event_view(h, seen["background"].get(h.symbol or "", {})) for h in events],
                "economy": seen["macro"],
                "your_portfolio": [
                    {
                        "symbol": s, "sector": sectors[s], "weight_pct": w * 100, "may_change": s in allowed, "may_buy_more": s in buyable,
                        "change_since_round_pct": seen["since"].get(s), "bought_because": bought.get(s, {}).get("bought_because", ""),
                        **(_business_view(mine[s]) if batch.is_wide and s in mine else {}),
                    }
                    for s, w in sorted(now.weights.items())
                ],
                # The headlines stand with the events
                "cards": [{**card_view(mine[s], with_headlines=False), "opened": mine[s].topics} for s in sorted(affected & mine.keys())],
                "your_list": _list_view(mine, seen["since"], int(start["seed"])) if batch.is_wide else None,
            }

            def check(content: Content, now=now, known=known, sectors=sectors, allowed=allowed, buyable=buyable, limits=limits) -> List[str]:
                return [
                    *broken_rules(_changes(content, now), now, sectors, allowed, buyable, limits.turnover, season.rules),
                    *_wrong_reasons(content, known, now),
                ]

            def mend(content: Content, now=now, sectors=sectors, limits=limits) -> Content:
                fit = {x.symbol: x for x in shrunk(_changes(content, now), now, sectors, limits.turnover, season.rules)}
                return {**content, "changes": [
                    {**raw, "to_weight_pct": fit[raw["symbol"]].to_weight * 100} for raw in content["changes"] if raw["symbol"] in fit
                ]}

            wish = (lambda content, now=now: _passed_over(content, now)) if batch.is_wide else None
            jobs.append(Job(c, f"event-{batch.number}", "event", data, check, mend, wish=wish))
            checked[c.id] = now
        answers = work.ask_when_possible(jobs)
        silent = []
        for c, now, _ in thinking:
            answer = answers.get((c.id, f"event-{batch.number}"))
            if answer is None:
                log.warning("[ARENA EVENT %d] | %s | no answer yet", batch.number, c.id)
                silent.append(c)
                continue
            good = answer.status == "ok"
            changes = _changes(answer.content, now) if good else []
            self._save(season, current, work, EventAnswer(
                batch.number, c.id, "changed" if changes else "kept" if good else "failed", self._clock(), tuple(changes),
                answer.content["why"] if good else "", model=answer.model,
                cites={raw["symbol"]: raw["cites"] for raw in answer.content["changes"]} if good else {},
            ))
        return silent

    def _packet(
        self, season: Season, current: Round, batch: EventBatch, work: Preparing, affected: Set[str], shown_stocks: Set[str]
    ) -> Dict[str, Any]:
        """What everybody sees about this event, fetched once. What moves the whole market calls for all of it anew."""
        today = self._clock().astimezone(BANGKOK_TZ).date()
        if batch.is_wide:
            work.on(today).refresh_economy()
        found: Dict[str, Research] = {}
        if wanted := sorted(shown_stocks if batch.is_wide else affected):
            try:
                if batch.is_wide:
                    work.gather(wanted, found)
                else:
                    found.update(self._research.fetch(wanted))
            except ResearchUnavailableError:
                if self._clock() - batch.found_at < WAIT_FOR_DATA:
                    self._note_lacking(batch, work, [stocks_item(wanted, [s for s in wanted if s not in found], [])], is_final=False)
                    raise
                log.warning("[ARENA EVENT %d] | no new data, going on with that of the round", batch.number)
        work.extend_lease()
        reported = {h.symbol for h in batch.happenings if h.kind == EARNINGS}
        since: Dict[str, Any] = {}
        if shown_stocks:
            day = current.fill_on
            table = self._prices.fetch(sorted({*shown_stocks, BENCHMARK}), day - NEW_PRICES_FOR)
            since = {s: change for s, bars in table.items() if (change := change_since(bars, day)) is not None}
        macro = self._ai.macro(today, season.rules) if batch.is_wide else None
        checked = [stocks_item(wanted, [s for s in wanted if s not in found], [])] if wanted else []
        return {
            "lacking": only_lacking([*checked, *(work.economy_items(macro) if macro else [])]),
            "research": to_keep(found),
            "background": {s: self._research.background(s, s in reported) for s in sorted(affected)},
            "since": since,
            "macro": macro,
        }

    def _note_lacking(self, batch: EventBatch, work: Preparing, items: List[Item], is_final: bool) -> None:
        """Kept for the page, and told once for each event."""
        late, final = f"{WITHOUT}{batch.number}-late", f"{WITHOUT}{batch.number}-final"
        name = final if is_final else late
        if work.part(name) is not None:
            return
        was_told = work.part(late) is not None
        work.freeze(name, lambda: {"items": items})
        if items and not was_told:
            self._on_lacking(batch, items, not is_final)

    @staticmethod
    def _known(
        batch: EventBatch, events: Sequence[Happening], cards: Mapping[str, Card], now: Standing, seen: Mapping[str, Any], limits: Limits
    ) -> Dict[str, Dict[str, Decimal]]:
        """Every number that may be quoted, by stock; under "" those about no stock in particular."""
        wide: Dict[str, Decimal] = {"cash_pct": shown(now.cash * 100)}
        announced: List[str] = []
        for h in events:
            if h.symbol is None:
                wide.update(h.facts)
                announced += _NUMBER.findall(f"{h.title} {h.detail}")
        wide.update({f"announced_{i}": Decimal(number.replace(",", "")) for i, number in enumerate(announced, 1)})
        if seen["macro"]:
            wide.update({name: item["value"] for name, item in seen["macro"]["numbers"].items()})
        if BENCHMARK in seen["since"]:
            wide["index_since_round_pct"] = seen["since"][BENCHMARK]
        found = {"": wide}
        for symbol, card in cards.items():
            numbers = {**wide, **card.numbers()}
            for topic, values in card.topics.items():
                numbers.update({f"{topic}.{name}": value for name, value in values.items()})
            if symbol in now.weights:
                numbers["weight_pct"] = shown(now.weights[symbol] * 100)
            if symbol in seen["since"]:
                numbers["change_since_round_pct"] = seen["since"][symbol]
            for h in events:
                if h.symbol == symbol:
                    numbers.update(h.facts)
                    numbers.update(seen["background"].get(symbol, {}).get("after_earlier_reports") or {})
            found[symbol] = numbers
        return found


# --- helpers -------------------------------------------------------------------------------------


def _rounded(h: Happening) -> Happening:
    return replace(h, facts={name: shown(value) for name, value in h.facts.items()})


def _with_own_names(events: Sequence[Happening]) -> List[Happening]:
    """Two events of one stock have values of the same name; from the second on they are told apart."""
    seen: Dict[Optional[str], int] = {}
    named = []
    for h in events:
        seen[h.symbol] = seen.get(h.symbol, 0) + (1 if h.facts else 0)
        n = seen[h.symbol]
        named.append(h if n < 2 else replace(h, facts={f"event{n}_{name}": value for name, value in h.facts.items()}))
    return named


def _new_ones(found: Sequence[Happening], known: Sequence[Happening]) -> List[Happening]:
    new: List[Happening] = []
    for h in found:
        if not is_known(h, [*known, *new]):
            new.append(h)
    return new


def _with_moves(fresh: List[Happening], known: Sequence[Happening], moves: Sequence[Happening]) -> List[Happening]:
    """A jump after results found in the same run is told together with them, not as a second event."""
    result = list(fresh)
    for move in moves:
        if is_known(move, known):
            continue
        same = next((i for i, h in enumerate(result) if h.symbol and is_known(move, [h])), None)
        if same is None:
            if not is_known(move, result):
                result.append(move)
        elif result[same].kind == EARNINGS and "move_pct" not in result[same].facts:
            result[same] = replace(result[same], facts={**result[same].facts, **move.facts})
    return result


def standing_of(books: SeasonBooks, name: str, at: Optional[datetime] = None) -> Standing:
    """Weights at the last close, as they will be once everything already ordered is traded. Rounded down.

    `at` looks back: the same as it was at that time.
    """
    adjustments = [(answer, order) for answer, order in books.adjustments(name) if at is None or answer.answered_at < at]
    if at is None:
        book = books.now[name]
    else:
        last = previous_session(fill_day(at))
        book = books.work_out(name, [s for s in books.sessions if s.day <= last], adjustments=[order for _, order in adjustments])
    value = book.days[-1].value
    weights = {h.symbol: h.shares * h.price / value * (1 - book.selling.get(h.symbol, Decimal(0))) for h in book.holdings}
    for _, order in adjustments:
        if order.fill_on > book.days[-1].day:
            for c in order.changes:
                now = weights.get(c.symbol, Decimal(0))
                weights[c.symbol] = max(now, c.to_weight) if c.to_weight > c.from_weight else min(now, c.to_weight)
    rounded = {s: w.quantize(WEIGHT_STEP, ROUND_DOWN) for s, w in weights.items()}
    return Standing(
        {s: w for s, w in rounded.items() if w}, book.stop_level is not None, book.stop_level == books.season.rules.cash_at
    )


def limits_left(events: Sequence[EventBatch], answers: Sequence[EventAnswer], name: str, batch: EventBatch, rules: Rules) -> Limits:
    alike = {e.number for e in events if e.round_number == batch.round_number and e.is_wide == batch.is_wide}
    mine = [a for a in answers if a.contestant_id == name and a.event_number in alike and a.was_asked]
    if batch.is_wide:
        return Limits(rules.wide_turnover, rules.wide_answers - len(mine))
    used = sum((turnover(a.changes) for a in mine), Decimal(0))
    return Limits(rules.stock_turnover - used, rules.stock_answers - len(mine))


def _changes(content: Content, now: Standing) -> List[Change]:
    return [
        Change(
            raw["symbol"], now.weights.get(raw["symbol"], Decimal(0)),
            (Decimal(raw["to_weight_pct"]) / 100).quantize(WEIGHT_STEP, ROUND_DOWN), raw["why"],
        )
        for raw in content.get("changes", [])
    ]


def _wrong_reasons(content: Content, known: Mapping[str, Mapping[str, Decimal]], now: Standing) -> List[str]:
    problems = []
    everything = {f"{s}.{name}": value for s, numbers in known.items() for name, value in numbers.items()}
    targets = {f"target.{raw['symbol']}": Decimal(raw["to_weight_pct"]) for raw in content["changes"]}
    if not content["why"].strip():
        problems.append("why is empty")
    problems += [f"why: {p}" for p in wrong_numbers(content["why"], {**everything, **targets})]
    for raw in content["changes"]:
        symbol = raw["symbol"]
        if symbol not in known:
            continue  # named by the rules already
        if not raw["why"].strip():
            problems.append(f"{symbol}: no reason")
        numbers = known[symbol]
        problems += [f"{symbol}: {p}" for p in (*wrong_citations(cited(raw), numbers, 2), *wrong_numbers(raw["why"], {**numbers, **targets}))]
    return problems


def _passed_over(content: Content, now: Standing) -> List[str]:
    """Holdings an answer to news about the whole market says nothing about."""
    if (touched := content.get("touched")) is None:
        return []
    told = {t["symbol"] for t in touched if t["effect"] == "none" or t["how"].strip()}
    left_out = sorted(s for s in now.weights if s not in told)
    return [f"touched must say what the news does to each stock you hold, missing: {', '.join(left_out)}"] if left_out else []


def _business_view(card: Card) -> Dict[str, Any]:
    """What news about the world can touch. An event of one stock comes with its whole card instead."""
    return {"industry": card.industry or NO_DATA, "revenue_parts": dict(card.revenue_parts) or NO_DATA}


def _rules_view(now: Standing, limits: Limits, wide: bool, rules: Rules) -> Dict[str, Any]:
    return {
        "may_change": "any stock of your_portfolio, and buy from your_list" if wide else "only the stocks with may_change",
        "most_in_one_stock_pct": rules.max_weight * 100,
        "most_in_one_sector_pct": rules.max_sector * 100,
        "most_stocks": rules.max_picks,
        "most_change_pct": limits.turnover * 100,
        "cash_pct": shown(now.cash * 100),
        "buys_need_equal_sales": now.stopped,
        "cost_of_each_side_pct": rules.cost_rate * 100,
        "answers_left_with_this_one": limits.answers,
    }


def _event_view(h: Happening, background: Mapping[str, Any]) -> Dict[str, Any]:
    view = {"what": h.kind, "stock": h.symbol, "day": h.day.isoformat(), "numbers": dict(h.facts), **background}
    if h.kind == WORLD:
        view.update(announced=h.title, details=h.detail)
    return view


def _list_view(cards: Mapping[str, Card], since: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    table = short_table([cards[s] for s in shuffled(cards, seed)])
    return {
        "columns": [*table["columns"], "change_since_round_pct"],
        "rows": [[*row, since.get(row[0])] for row in table["rows"]],
    }
