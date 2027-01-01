"""How the AI contestants reach their portfolios: shortlist, notes, draft, debate, decision.

Every answer is saved as it comes and never asked for again, so a run that stops halfway is carried on by the next.
What they see is frozen with the day. Money, rankings, guesses and teases are never part of it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal
import json
import logging
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from application.arena.packet_builder import (
    card_groups,
    card_view,
    pool_table,
    rules_view,
    short_table,
    shuffled,
    topic_shares,
)
from application.arena.ports import (
    AiAnswer,
    AiNotReadyError,
    AiSetup,
    AiUnavailableError,
    ArenaStorePort,
    ContestantAiPort,
    LeaseLostError,
    ResearchPort,
    ResearchUnavailableError,
    Season,
)
from application.arena.readiness import (
    AGAIN,
    CHECK,
    ECONOMY,
    GO_ON,
    SEE_TO_IT_BEFORE,
    STOCKS,
    DataNotReadyError,
    Item,
    economy_items,
    is_lacking,
    last_request,
    stamp,
    stocks_item,
)
from application.arena.replies import convinced, objections_to, wrong_replies
from application.arena.stock_list import FLAGS
from core.arena.debate import Draft, draft_lists, stocks_to_debate
from core.arena.models import Contestant, Pick, Rules
from core.arena.rules import WEIGHT_STEP, cut_to_limits, first_session, month_after, month_of, must_not_buy, violations
from core.arena.stock_card import NO_MOAT, Card, Research, filled, make_card, wrong_citations, wrong_moat, wrong_numbers
from core.market_calendar import BANGKOK_TZ

log = logging.getLogger(__name__)

# Before orders close. Until the first, a provider that is down is waited for; after the second nothing new is asked.
NO_ANSWER = "answers"  # the trouble that contestants have not answered
GIVE_UP_BEFORE = timedelta(hours=1)
LAST_CALL_BEFORE = timedelta(minutes=10)
LEASE = timedelta(minutes=15)
# A run is ended after 25 minutes, so what may take long is left to the next one.
START_STEPS_FOR = timedelta(minutes=15)
START_RESEARCH_FOR = timedelta(minutes=10)
STEP_SECONDS = 6 * 60
AT_ONCE = 4
ECONOMY_TRIES = 2  # a day; after that the latest report is used, or the numbers alone when it is too old
GO_ON_AFTER_ECONOMY = timedelta(minutes=5)  # the stock list may need the rest of the run
# An answer and its corrections. The portfolio rests on all but the notes, so those get more.
RESULTS_WORD = "ประกาศงบ"  # stands in the reason for a stock held through its results
WARNING_WORD = "คำเตือน"  # stands in the reason for a stock with warnings on its card
ATTEMPTS = {"shortlist": 4, "notes": 2, "draft": 4, "comment": 4, "final": 4, "event": 3}
FETCH_AT_ONCE = 8  # stocks between two extensions of the lease
MOST_MISSING = Decimal("0.25")  # of the stocks; more is the source failing

Content = Mapping[str, Any]


@dataclass(frozen=True)
class RoundStart:
    """What is frozen first, before anybody is asked."""

    pool: Sequence[str]
    rows: Mapping[str, Mapping[str, Any]]  # of the pool and of everything the AI contestants hold
    held: Mapping[str, Mapping[str, Decimal]]  # by contestant
    borrowed: Mapping[str, Sequence[str]]  # what each still holds that others had proposed
    seed: int
    macro: Mapping[str, Any]
    bought: Mapping[str, Mapping[str, Mapping[str, Any]]] = field(default_factory=dict)  # by contestant and stock: why, when, and what came of it


@dataclass(frozen=True)
class Portfolio:
    picks: Tuple[Pick, ...]
    status: str  # debated, undebated or kept


@dataclass(frozen=True)
class Job:
    contestant: Contestant
    step: str  # name of the answer, once per contestant and day
    task: str  # name of the instructions
    data: Mapping[str, Any]
    check: Callable[[Content], List[str]]
    mend: Optional[Callable[[Content], Content]] = None  # used when the last attempt still breaks a rule
    add_up: Optional[Callable[[Content, Content], Content]] = None  # a correction only adds to the answer before it
    wish: Optional[Callable[[Content], List[str]]] = None  # asked for while tries are left, never a reason to lose the answer


@dataclass(frozen=True)
class _Desk:
    """What one contestant has in front of it when choosing."""

    contestant: Contestant
    cards: Mapping[str, Card]  # everything it has read about
    buyable: Set[str]
    own: Set[str]  # what is on its list or held; anything else has to be borrowed in the debate
    borrowed: Set[str]  # held from an earlier debate and still not on its own list
    held: Mapping[str, Decimal]
    notes: Sequence[Mapping[str, Any]]
    opened: Mapping[str, Mapping[str, Decimal]]  # by stock; names start with the topic
    bought: Mapping[str, Mapping[str, Any]]  # what it holds: why, when, and what came of it

    def known(self, symbol: str, macro: Mapping[str, Any]) -> Dict[str, Decimal]:
        numbers = {name: item["value"] for name, item in macro["numbers"].items()}
        change = self.bought.get(symbol, {}).get("change_since_pct")
        since = {} if change is None else {"change_since_pct": change}
        return {**numbers, **self.cards[symbol].numbers(), **self.opened.get(symbol, {}), **since}

    def only(self, symbols: Set[str]) -> "_Desk":
        """The same desk with nothing on it about other stocks."""
        return replace(
            self,
            cards={s: c for s, c in self.cards.items() if s in symbols},
            buyable=self.buyable & symbols,
            notes=[n for n in self.notes if n["symbol"] in symbols],
            opened={s: v for s, v in self.opened.items() if s in symbols},
        )


class AiRound:
    def __init__(
        self,
        store: ArenaStorePort,
        research: ResearchPort,
        ai: ContestantAiPort,
        clock: Callable[[], datetime],
        new_holder: Callable[[], str],
    ) -> None:
        self._store = store
        self._research = research
        self._ai = ai
        self._clock = clock
        self._new_holder = new_holder

    def setup(self) -> AiSetup:
        return self._ai.setup()

    def macro(self, today: date, rules: Rules) -> Dict[str, Any]:
        return self._research.macro(today, rules.macro_max_age)

    @contextmanager
    def preparing(self, season: Season, day: date, started: datetime, closes: datetime) -> Iterator["Preparing"]:
        """The right to work on what is kept under `day`, for one run at a time. Orders have to be in when it `closes`."""
        work = Preparing(self._store, self._research, self._ai, self._clock, self._new_holder(), season, day, started, closes)
        work.extend_lease()
        try:
            yield work
        finally:
            self._store.end_lease(season.id, work.holder)


class Preparing:
    """One run's work on one round."""

    def __init__(
        self,
        store: ArenaStorePort,
        research: ResearchPort,
        ai: ContestantAiPort,
        clock: Callable[[], datetime],
        holder: str,
        season: Season,
        day: date,
        started: datetime,
        closes: datetime,
    ) -> None:
        self._store = store
        self._research = research
        self._ai = ai
        self._clock = clock
        self.holder = holder
        self._season = season
        self._day = day
        self._started = started
        self._closes = closes
        self._advice: Dict[str, str] = {}  # by contestant without an answer in this run

    # --- frozen parts ----------------------------------------------------------------------------

    def extend_lease(self) -> None:
        now = self._clock()
        if not self._store.take_lease(self._season.id, self.holder, now, now + LEASE):
            raise LeaseLostError("งานอีกชุดกำลังเตรียมรอบนี้อยู่")

    def on(self, day: date) -> "Preparing":
        """The same run, working with what is kept under another day."""
        return Preparing(self._store, self._research, self._ai, self._clock, self.holder, self._season, day, self._started, self._closes)

    def part(self, name: str) -> Optional[Dict[str, Any]]:
        return self._store.preparation(self._season.id, self._day, name).get(name)

    def freeze(self, name: str, make: Callable[[], Mapping[str, Any]]) -> Dict[str, Any]:
        """The saved part, made now if there is none. Always read back, so every run sees the same."""
        found = self.part(name)
        if found is None:
            payload = make()
            self.extend_lease()
            self._store.save_preparation(self._season.id, self.holder, self._day, name, payload)
            found = self.part(name)
            assert found is not None
        return found

    def refresh_economy(self) -> None:
        """See to it that everybody decides on a report of today. Raises AiNotReadyError when another run is needed."""
        today = self._today()
        before = self._store.parts_named(self._season.id, self._day, "economy-")
        requests = self._store.parts_named(self._season.id, self._day, AGAIN).values()
        asked = sum(r["what"] in ECONOMY for r in requests)
        is_asked = asked > max((int(p.get("asked", 0)) for p in before.values()), default=0)
        if self._research.economy_written_on() == today and not is_asked:
            return
        # What was done on a user's request is not one of the usual tries. A round may be held over a weekend.
        attempt = 1 + sum(
            not p.get("on_request") and datetime.fromisoformat(p["started"]).astimezone(BANGKOK_TZ).date() == today for p in before.values()
        )
        if (attempt > ECONOMY_TRIES and not is_asked) or self._left() <= GIVE_UP_BEFORE:
            log.warning("[ARENA ECONOMY] | no report of today | going on with the latest")
            return
        # Written down first, so that a run that is killed halfway counts too.
        self.freeze(
            f"economy-{len(before) + 1}",
            lambda: {"started": self._clock().isoformat(), "asked": asked, "on_request": is_asked},
        )
        try:
            self._research.refresh_economy(self.extend_lease)
        except ResearchUnavailableError as exc:
            if attempt < ECONOMY_TRIES and not is_asked:
                raise AiNotReadyError("อัปเดตรายงานเศรษฐกิจไม่สำเร็จ จะลองใหม่", "economy") from exc
            log.warning("[ARENA ECONOMY] | %s | going on with the latest", exc)
        if self._clock() - self._started > GO_ON_AFTER_ECONOMY:
            raise AiNotReadyError("อัปเดตรายงานเศรษฐกิจแล้ว จะให้ AI ตัดสินใจต่อในการทำงานครั้งถัดไป")

    # --- what is lacking -------------------------------------------------------------------------

    def _today(self) -> date:
        return self._clock().astimezone(BANGKOK_TZ).date()

    def economy_items(self, macro: Mapping[str, Any]) -> List[Item]:
        return economy_items(macro, self._research.economy_written_on(), self._today())

    def check(self, step: str, items: List[Item]) -> None:
        """Keep it for the page. Raises DataNotReadyError while the user may still see to what is lacking."""
        kept = self._store.parts_named(self._season.id, self._day, "ready-")
        before = [payload for name, payload in kept.items() if name.startswith(f"{CHECK}{step}-")]
        holds = is_lacking(items) and self._may_wait(kept, step)
        if not before or (before[-1]["items"], before[-1]["holds"]) != (items, holds) or last_request(kept) >= before[-1]["at"]:
            self.extend_lease()
            self._store.save_preparation(
                self._season.id, self.holder, self._day, f"{CHECK}{step}-{len(before) + 1}",
                {"step": step, "at": stamp(self._clock()), "items": items, "holds": holds},
            )
        if holds:
            until = (self._closes - SEE_TO_IT_BEFORE).astimezone(BANGKOK_TZ)
            raise DataNotReadyError(
                f"ข้อมูลยังไม่ครบ รอคุณตรวจ ถ้าไม่กดอะไรจะไปต่อเองหลัง {until:%H:%M} น.", is_new=not any(b["holds"] for b in before)
            )

    def _may_wait(self, kept: Mapping[str, Any], step: str) -> bool:
        return GO_ON + step not in kept and self._left() > SEE_TO_IT_BEFORE

    # --- the steps -------------------------------------------------------------------------------

    def portfolios(self, contestants: Sequence[Contestant], start: RoundStart, number: int) -> Dict[str, Portfolio]:
        """Raises AiNotReadyError when another run is needed.

        The first round waits for everybody, to the next session if it has to: there is nothing to keep but cash.
        """
        if not contestants:
            return {}
        is_first = number == 1
        listed = self._shortlists(contestants, start, is_first)
        in_pool = set(start.pool)
        wanted = {s for symbols in listed.values() for s in symbols}
        held = {s for weights in start.held.values() for s in weights}
        finalists = shuffled(wanted | (held & in_pool), start.seed)
        cards = self._cards([*finalists, *sorted(held - in_pool)], start)
        desks = self._notes(contestants, start, listed, [cards[s] for s in finalists], cards, number)
        drafts = self._drafts([d for d in desks if d.cards], start, is_first)
        if is_first and (without := [c.name for c in contestants if c.id not in drafts]):
            raise AiNotReadyError(f"{', '.join(without)} ยังเลือกหุ้นไม่ได้ จะเปิดรอบแรกในวันทำการถัดไป", "postponed")
        books = {d.contestant.id: self._to_trade(d, drafts[d.contestant.id].picks) for d in desks if d.contestant.id in drafts}
        # Kept, because what the debate was worth is the difference to these.
        self.freeze("drafts", lambda: {c: [[p.symbol, str(p.weight), p.hold] for p in picks] for c, picks in books.items()})
        debated = self._debate([d for d in desks if d.contestant.id in drafts], drafts, start)
        found = {}
        for desk in desks:
            if desk.contestant.id not in books:
                found[desk.contestant.id] = Portfolio((), "kept")
                continue
            if desk.contestant.id in debated:
                found[desk.contestant.id] = Portfolio(self._to_trade(desk, debated[desk.contestant.id]), "debated")
            else:
                found[desk.contestant.id] = Portfolio(books[desk.contestant.id], "undebated")
        return found

    def _to_trade(self, desk: _Desk, picks: Sequence[Pick]) -> Tuple[Pick, ...]:
        """With a mark on those that may only stay or shrink."""
        stay = must_not_buy(picks, {s: c.sector for s, c in desk.cards.items()}, desk.buyable, self._season.rules)
        return tuple(replace(p, hold=p.symbol in stay) for p in picks)

    def _shortlists(self, contestants: Sequence[Contestant], start: RoundStart, is_needed: bool) -> Dict[str, List[str]]:
        rules = self._season.rules
        table = pool_table(shuffled(start.pool, start.seed), start.rows)
        sectors = {s: start.rows[s]["sector"] for s in start.pool}

        def check(content: Content) -> List[str]:
            symbols = list(content.get("symbols", []))
            problems = []
            if outside := sorted(set(symbols) - sectors.keys()):
                problems.append(f"not in the table: {', '.join(outside)}")
            if len(set(symbols)) != len(symbols):
                problems.append("same stock twice")
            usable = draft_lists({"": symbols}, sectors, 0, rules)[""]
            if len(usable) < rules.shortlist:
                taken, there = Counter(sectors[s] for s in usable), Counter(sectors.values())
                room = {name: min(rules.shortlist_per_sector, n) - taken[name] for name, n in sorted(there.items())}
                full = [name for name, left in room.items() if left <= 0]
                still_open = [f"{name} up to {left}" for name, left in room.items() if left > 0]
                problems.append(
                    f"only {len(usable)} of the {len(set(symbols))} stocks can be used, because a list takes at most "
                    f"{rules.shortlist_per_sector} of one sector. Missing: at least {rules.shortlist - len(usable)}, better "
                    f"{rules.proposals - len(usable)}. Name no more of {', '.join(full) or 'none'}. Open: {', '.join(still_open)}"
                )
            return problems

        def add_up(before: Content, more: Content) -> Content:
            """What was named so far stays. One wrong ticker among the additions does not cost the others."""
            named = [*before.get("symbols", []), *more.get("symbols", [])]
            return {"symbols": [s for s in dict.fromkeys(named) if s in sectors]}

        jobs = [
            Job(c, "shortlist", "shortlist", {
                "wanted": {"stocks": rules.proposals, "own_list": rules.shortlist, "most_of_one_sector": rules.shortlist_per_sector},
                "economy": start.macro,
                "your_portfolio": self._held_view(start.held.get(c.id, {}), set(start.pool), start.bought.get(c.id, {})),
                "table": table,
            }, check, add_up=add_up)
            for c in contestants
        ]
        answers = self._ask(jobs, is_needed)
        # Still not right after the corrections: what fits is used.
        named = {c.id: list(answers[c.id, "shortlist"].content.get("symbols", [])) for c in contestants}
        lists = draft_lists(named, sectors, start.seed, rules)
        everybody = sorted({s for mine in lists.values() for s in mine})
        # Too few names for a portfolio: better to choose from everybody's than to sit in cash for a month.
        lists = {
            c: mine if len({*mine, *start.held.get(c, {})}) >= rules.min_picks else everybody for c, mine in lists.items()
        }
        # Kept, because next month needs to know which stocks were borrowed.
        return self.freeze("lists", lambda: lists)

    def _cards(self, symbols: Sequence[str], start: RoundStart) -> Dict[str, Card]:
        raw = self.freeze("research", lambda: self._fetch(symbols))
        return cards_from(symbols, start.rows, raw, self._day)

    def _fetch(self, symbols: Sequence[str]) -> Dict[str, Any]:
        """Raises AiNotReadyError while something is missing and there is time. What has come is kept for the next run."""
        before = self._store.parts_named(self._season.id, self._day, "stocks-")
        # Prices of another day do not belong beside those of today.
        today = [p["found"] for p in before.values() if datetime.fromisoformat(p["at"]).astimezone(BANGKOK_TZ).date() == self._today()]
        found = {s: _research_from(raw) for part in today for s, raw in part.items() if s in set(symbols)}
        new: Dict[str, Research] = {}
        failure = None
        try:
            self.gather([s for s in symbols if s not in found], new)
        except ResearchUnavailableError as exc:
            failure = exc
        found.update(new)
        # By now the source has had a rest.
        if (thin := sorted(s for s, r in found.items() if r.is_sparse)) and self._clock() - self._started < START_RESEARCH_FOR:
            self.extend_lease()
            try:
                again = self._research.fetch(thin)
            except ResearchUnavailableError:
                again = {}
            new.update({s: filled(found[s], r) for s, r in again.items()})
            found.update(new)
            thin = [s for s in thin if found[s].is_sparse]
        missing = [s for s in symbols if s not in found]
        if missing and new:
            self.freeze(f"stocks-{len(before) + 1}", lambda: {"at": stamp(self._clock()), "found": to_keep(new)})
        self.check(STOCKS, [stocks_item(symbols, missing, thin)])
        kept = self._store.parts_named(self._season.id, self._day, GO_ON)
        if len(missing) > len(symbols) * MOST_MISSING and self._left() > GIVE_UP_BEFORE and GO_ON + STOCKS not in kept:
            raise AiNotReadyError("ข้อมูลเชิงลึกของหุ้นขาดมากเกินไป จะลองใหม่", "stocks") from failure
        return to_keep(found)

    def gather(self, symbols: Sequence[str], found: Dict[str, Research]) -> None:
        """Full data of many stocks, added to `found` as it comes. Raises ResearchUnavailableError when too much is missing."""
        if self._clock() - self._started > START_RESEARCH_FOR:
            raise AiNotReadyError("จะดึงข้อมูลหุ้นต่อในการทำงานครั้งถัดไป")
        for i in range(0, len(symbols), FETCH_AT_ONCE):
            if self._left() <= LAST_CALL_BEFORE:
                break
            self.extend_lease()
            found.update(self._research.fetch(symbols[i : i + FETCH_AT_ONCE]))
        if len(symbols) - len(found) > len(symbols) * MOST_MISSING:
            raise ResearchUnavailableError("ข้อมูลเชิงลึกของหุ้นขาดมากเกินไป")

    def _notes(
        self, contestants: Sequence[Contestant], start: RoundStart, listed: Mapping[str, Sequence[str]],
        shared: Sequence[Card], cards: Mapping[str, Card], number: int,
    ) -> List[_Desk]:
        rules = self._season.rules
        everybody = card_groups(shared, rules.card_groups, number)
        shares = topic_shares(rules.topics, max(1, len(everybody)))
        jobs, groups_of, own_of = [], {}, {}
        for c in contestants:
            own_of[c.id] = {*listed[c.id], *start.held.get(c.id, {})}
            # Stocks that left the list are nobody else's business.
            own = [cards[s] for s in sorted(start.held.get(c.id, {})) if s not in start.pool]
            groups = [list(g) for g in everybody] or ([[]] if own else [])
            if own:
                groups[-1] += own
            groups_of[c.id] = groups
            jobs += [
                Job(c, f"notes-{i + 1}", "notes", {
                    "economy": start.macro, "may_open": shares[i],
                    "your_list": [card.symbol for card in group if card.symbol in own_of[c.id]],
                    "cards": [card_view(card) for card in group],
                }, lambda content, group=group: _check_notes(content, group), lambda content, group=group: _without_wrong_moats(content, group),
                    wish=lambda content, group=group: _silent_on_news(content, group))
                for i, group in enumerate(groups)
            ]
        answers = self._ask(jobs)
        desks = []
        for c in contestants:
            notes: List[Mapping[str, Any]] = []
            opened: Dict[str, Dict[str, Decimal]] = {}
            seen: Dict[str, Card] = {}
            for i, group in enumerate(groups_of[c.id]):
                here = {card.symbol: card for card in group}
                seen.update(here)
                answer = answers[c.id, f"notes-{i + 1}"]
                if answer.status != "ok":
                    continue
                notes += answer.content["notes"]
                for symbol, topic in opened_topics(answer.content, here, shares[i]):
                    opened.setdefault(symbol, {}).update(
                        {f"{topic}.{name}": value for name, value in here[symbol].topics[topic].items()}
                    )
            buyable = {s for s in seen if s in set(start.pool)}
            desks.append(_Desk(
                c, seen, buyable, own_of[c.id], set(start.borrowed.get(c.id, ())) - set(listed[c.id]),
                start.held.get(c.id, {}), notes, opened, start.bought.get(c.id, {}),
            ))
        return desks

    def _desk_view(self, desk: _Desk, start: RoundStart) -> Dict[str, Any]:
        return {
            "rules": rules_view(self._season.rules),
            "economy": start.macro,
            "your_portfolio": self._held_view(desk.held, desk.buyable, desk.bought),
            "your_notes": list(desk.notes),
            "opened": desk.opened,
            "table": short_table(list(desk.cards.values())),
            "warnings": {s: list(c.warnings) for s, c in sorted(desk.cards.items()) if c.warnings},
            "results_before_held_until": self._results_ahead(desk),
        }

    def _results_ahead(self, desk: _Desk) -> Dict[str, str]:
        """Stocks whose results are expected while this round holds them, with the day."""
        sold_from = first_session(month_after(month_of(self._day))).isoformat()
        return {s: c.next_earnings for s, c in sorted(desk.cards.items()) if c.next_earnings and c.next_earnings < sold_from}

    def _drafts(self, desks: Sequence[_Desk], start: RoundStart, is_needed: bool) -> Dict[str, Draft]:
        answers = self._ask([
            Job(d.contestant, "draft", "draft", self._desk_view(own, start),
                 lambda content, own=own: self._check_portfolio(content, own, start.macro),
                 lambda content, own=own: self._within_limits(content, own),
                 wish=lambda content, own=own: [*self._silent_on_results(content, own), *_silent_on_warnings(content, own)])
            for d in desks for own in [d.only(d.own)]
        ], is_needed)
        found = {}
        for d in desks:
            answer = answers[d.contestant.id, "draft"]
            if answer.status == "ok":
                picks = read_picks(answer.content)
                turned_down = {n["symbol"] for n in d.notes if n["view"] == "reject"} - {p.symbol for p in picks}
                found[d.contestant.id] = Draft(picks, answer.content["favourite"], frozenset(turned_down))
        return found

    def _debate(
        self, desks: Sequence[_Desk], drafts: Mapping[str, Draft], start: RoundStart
    ) -> Dict[str, Tuple[Pick, ...]]:
        """Portfolios of those who both spoke and decided; the others stay with their draft."""
        if len(desks) < 2:
            return {}
        schools = {d.contestant.id: d.contestant.recipe or "" for d in desks}
        # A stock that left the list is known to its holder only.
        common = set(desks[0].cards).intersection(*(d.cards for d in desks))
        shown = {i: Draft([p for p in x.picks if p.symbol in common], x.favourite, x.turned_down) for i, x in drafts.items()}
        stocks = [s for s in stocks_to_debate(shown, self._season.rules.debate_stocks + len(desks)) if s in common]
        stocks = stocks[: self._season.rules.debate_stocks]
        subjects = [
            {
                **card_view(desks[0].cards[symbol]),
                "held_by": [
                    {"school": schools[i], "weight_pct": p.weight * 100, "reason": p.reason}
                    for i, draft in drafts.items() for p in draft.picks if p.symbol == symbol
                ],
                "turned_down_by": [
                    {"school": schools[d.contestant.id], "why": n["against"]}
                    for d in desks if symbol in drafts[d.contestant.id].turned_down
                    for n in d.notes if n["symbol"] == symbol
                ],
            }
            for symbol in stocks
        ]
        answers = self._ask([
            Job(d.contestant, "comment", "comment", {"economy": start.macro, "stocks": subjects, "opened": {s: d.opened[s] for s in stocks if s in d.opened}},
                 lambda content, d=d: _check_comments(content, stocks, d, start.macro))
            for d in desks
        ])
        said = [
            {"school": schools[d.contestant.id], **{k: c[k] for k in ("symbol", "stance", "text", "cites")}}
            for d in desks if answers[d.contestant.id, "comment"].status == "ok"
            for c in answers[d.contestant.id, "comment"].content["comments"]
        ]
        jobs = []
        for d in desks:
            mine = schools[d.contestant.id]
            others = [s for s in said if s["school"] != mine]
            if answers[d.contestant.id, "comment"].status != "ok" or not others:
                continue
            draft = drafts[d.contestant.id]
            may_borrow = {s["symbol"] for s in others} & d.buyable - d.own
            desk = d.only(d.own | may_borrow)
            asked = objections_to(draft.picks, others)
            data = {
                **self._desk_view(desk, start),
                "may_borrow": {"most": self._season.rules.max_borrowed, "already": sorted(d.borrowed), "stocks": sorted(may_borrow)},
                "your_draft": [{"symbol": p.symbol, "weight_pct": p.weight * 100, "reason": p.reason} for p in draft.picks],
                "your_comments": [s for s in said if s["school"] == mine],
                "comments": others,
                "must_answer": asked,
            }
            jobs.append(Job(
                d.contestant, "final", "final", data,
                lambda content, desk=desk, others=others, draft=draft, asked=asked: self._check_final(
                    content, desk, start.macro, others, draft.picks, asked
                ),
                lambda content, desk=desk: self._within_limits(content, desk),
                wish=lambda content, desk=desk: [*self._silent_on_results(content, desk), *_silent_on_warnings(content, desk)],
            ))
        finals = self._ask(jobs)
        return {
            job.contestant.id: (
                tuple(drafts[job.contestant.id].picks) if answer.content["keep_draft"] else read_picks(answer.content)
            )
            for job in jobs
            if (answer := finals[job.contestant.id, "final"]).status == "ok"
        }

    # --- checks ----------------------------------------------------------------------------------

    def _check_portfolio(self, content: Content, desk: _Desk, macro: Mapping[str, Any]) -> List[str]:
        rules = self._season.rules
        picks = read_picks(content)
        sectors = {s: c.sector for s, c in desk.cards.items()}
        problems = violations(picks, sectors, desk.buyable, rules, desk.held)
        if not rules.min_picks <= len(picks) <= rules.max_picks:
            problems.append(f"{len(picks)} stocks, wanted {rules.min_picks} to {rules.max_picks}")
        for raw in content.get("picks", []):
            symbol = raw["symbol"]
            if symbol not in desk.cards:
                continue  # already named above
            if not raw["reason"].strip():
                problems.append(f"{symbol}: no reason")
            known = desk.known(symbol, macro)
            problems += [f"{symbol}: {p}" for p in (*wrong_citations(cited(raw), known, 2), *wrong_numbers(raw["reason"], known))]
        if content.get("favourite") not in {p.symbol for p in picks}:
            problems.append("favourite must be one of the stocks in the portfolio")
        return problems

    def _silent_on_results(self, content: Content, desk: _Desk) -> List[str]:
        ahead = self._results_ahead(desk)
        return [
            f"{p['symbol']}: results come on {ahead[p['symbol']]}, before held_until. Say in \"reason\" why you hold it through them, with the word {RESULTS_WORD}"
            for p in content.get("picks", []) if p["symbol"] in ahead and RESULTS_WORD not in p["reason"]
        ]

    def _within_limits(self, content: Content, desk: _Desk) -> Content:
        """The models add up badly. Once they had their tries, code cuts weights above a limit, nothing else."""
        sectors = {s: c.sector for s, c in desk.cards.items()}
        cut = cut_to_limits(read_picks(content), sectors, desk.buyable, self._season.rules, desk.held)
        return {**content, "picks": [{**raw, "weight_pct": p.weight * 100} for raw, p in zip(content.get("picks", []), cut)]}

    def _check_final(
        self, content: Content, desk: _Desk, macro: Mapping[str, Any], others: Sequence[Mapping[str, Any]],
        draft: Sequence[Pick], asked: Sequence[Mapping[str, Any]],
    ) -> List[str]:
        if not content:
            return ["the answer could not be read"]
        problems = wrong_replies(content, asked, draft, lambda symbol: desk.known(symbol, macro))
        if content["keep_draft"]:
            return problems
        problems += self._check_portfolio(content, desk, macro)
        for change in content["changes"]:
            if change["symbol"] in desk.cards:
                known = desk.known(change["symbol"], macro)
                problems += [f"{change['symbol']}: {p}" for p in wrong_numbers(change["why"], known)]
        said = {(c["school"], c["symbol"]) for c in others}
        explained = {c["symbol"] for c in content["changes"] if (c["school"], c["symbol"]) in said and c["why"].strip()}
        borrowed = sorted({p["symbol"] for p in content["picks"]} & desk.cards.keys() - desk.own)
        with_old = sorted({*borrowed, *(p["symbol"] for p in content["picks"] if p["symbol"] in desk.borrowed)})
        if borrowed and len(with_old) > (most := self._season.rules.max_borrowed):
            problems.append(f"{len(with_old)} stocks of others ({', '.join(with_old)}), at most {most}")
        if unexplained := [s for s in borrowed if s not in explained]:
            problems.append(f"taken from may_borrow without naming in changes whose comment on it convinced you: {', '.join(unexplained)}")
        if not explained and not convinced(content):
            comments = ", ".join(f"{school} on {symbol}" for school, symbol in sorted(said))
            problems.append(f"changes must name at least one comment by another school that changed your mind: {comments}")
        return problems

    # --- asking ----------------------------------------------------------------------------------

    def _left(self) -> timedelta:
        """Time until orders close."""
        return self._closes - self._clock()

    @staticmethod
    def _held_view(
        held: Mapping[str, Decimal], buyable: Set[str], bought: Mapping[str, Mapping[str, Any]]
    ) -> List[Dict[str, Any]]:
        return [
            {"symbol": s, "weight_pct": w * 100, "may_buy_more": s in buyable, **bought.get(s, {})} for s, w in sorted(held.items())
        ]

    def _saved(self) -> Dict[Tuple[str, str], List[AiAnswer]]:
        found: Dict[Tuple[str, str], List[AiAnswer]] = {}
        for answer in self._store.answers(self._season.id, self._day):
            found.setdefault((answer.contestant_id, answer.step), []).append(answer)
        return found

    def _ask(self, jobs: Sequence[Job], is_needed: bool = False) -> Dict[Tuple[str, str], AiAnswer]:
        """The last answer to every job, asking only for those not settled yet. What `is_needed` is never given up."""
        saved = self._saved()
        todo = [job for job in jobs if not _settled(job, saved)]
        if todo:
            self.extend_lease()
            if self._left() > LAST_CALL_BEFORE:
                if self._clock() - self._started > START_STEPS_FOR:
                    raise AiNotReadyError("ผู้แข่ง AI กำลังเลือกหุ้น จะทำต่อในการทำงานครั้งถัดไป")
                log.info("[ARENA AI] | %s | %d to ask", todo[0].task, len(todo))
                self._ask_at_once(todo, saved)
                saved = self._saved()
                todo = [job for job in todo if not _settled(job, saved)]
            if todo and (is_needed or self._left() > GIVE_UP_BEFORE):
                raise AiNotReadyError(self.no_answer_from([job.contestant for job in todo]), NO_ANSWER)
            for job in todo:
                attempt = len(saved.get((job.contestant.id, job.step), [])) + 1
                self._save(AiAnswer(job.contestant.id, job.step, attempt, "gave_up", self._clock()))
            saved = self._saved()
        return {(job.contestant.id, job.step): saved[job.contestant.id, job.step][-1] for job in jobs}

    def no_answer_from(self, contestants: Sequence[Contestant]) -> str:
        """For the user: who has not answered, and what can be done about it."""
        names = ", ".join(sorted({c.name for c in contestants}))
        advice = sorted({text for c in contestants if (text := self._advice.get(c.id))})
        return " · ".join([f"{names} ยังไม่ตอบ จะถามใหม่", *advice])

    def ask_when_possible(self, jobs: Sequence[Job]) -> Dict[Tuple[str, str], AiAnswer]:
        """Like `_ask` without the hours of an opening round: whoever cannot answer now is asked by a later run."""
        saved = self._saved()
        todo = [job for job in jobs if not _settled(job, saved)]
        if todo and self._clock() - self._started <= START_STEPS_FOR:
            self.extend_lease()
            log.info("[ARENA AI] | %s | %d to ask", todo[0].step, len(todo))
            self._ask_at_once(todo, saved)
            saved = self._saved()
        return {(j.contestant.id, j.step): saved[j.contestant.id, j.step][-1] for j in jobs if _settled(j, saved)}

    def _ask_at_once(self, jobs: Sequence[Job], saved: Mapping[Tuple[str, str], Sequence[AiAnswer]]) -> None:
        pool = ThreadPoolExecutor(AT_ONCE, thread_name_prefix="arena-ai")
        running = [pool.submit(self._answer, job, list(saved.get((job.contestant.id, job.step), []))) for job in jobs]
        try:
            finished = wait(running, timeout=STEP_SECONDS).done
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        for future in finished:
            future.result()

    def _answer(self, job: Job, before: List[AiAnswer]) -> None:
        setup = self._season.ai
        assert setup is not None
        while len(before) < ATTEMPTS[job.task]:
            try:
                content, model = self._ai.ask(setup, job.contestant.recipe or "", job.task, job.data, before[-1] if before else None)
            except AiUnavailableError as exc:
                log.warning("[ARENA AI] | %s %s | no answer: %s", job.contestant.id, job.step, exc)
                self._advice[job.contestant.id] = exc.advice
                return
            content = json.loads(json.dumps(content), parse_float=Decimal, parse_int=Decimal)
            if job.add_up and before:
                content = job.add_up(before[-1].content, content)
            problems = job.check(content) if content else ["the answer could not be read"]
            accepted = not problems
            if problems and content and job.mend and len(before) + 1 == ATTEMPTS[job.task]:
                mended = job.mend(content)
                if accepted := not job.check(mended):
                    log.info("[ARENA AI] | %s %s | weights cut to the limits", job.contestant.id, job.step)
                    content = mended
            is_last = len(before) + 1 == ATTEMPTS[job.task]
            if job.wish and is_last and not accepted:
                # An earlier answer that only left a wish open is better than none
                if earlier := next((b.content for b in reversed(before) if b.content and not job.check(b.content)), None):
                    content, problems, accepted = earlier, [], True
            if content and job.wish and (wishes := job.wish(content)):
                problems = [*problems, *wishes]
                accepted = accepted and is_last
            answer = AiAnswer(
                job.contestant.id, job.step, len(before) + 1, "ok" if accepted else "rejected",
                self._clock(), model, content, problems,
            )
            self._save(answer)
            if accepted:
                return
            before.append(answer)

    def _save(self, answer: AiAnswer) -> None:
        self._store.save_answer(self._season.id, self.holder, self._day, answer)


def to_keep(found: Mapping[str, Research]) -> Dict[str, Any]:
    return {
        symbol: {
            "values": dict(r.values), "not_used": sorted(r.not_used), "topics": {k: dict(v) for k, v in r.topics.items()},
            "warnings": list(r.warnings), "as_of": r.as_of, "industry": r.industry, "business": r.business,
            "revenue_parts": dict(r.revenue_parts), "revenue_year": r.revenue_year,
            "headlines": None if r.headlines is None else [dict(h) for h in r.headlines],
            "data_ids": list(r.data_ids),
        }
        for symbol, r in found.items()
    }


def cards_from(
    symbols: Sequence[str], rows: Mapping[str, Mapping[str, Any]], raw: Mapping[str, Any], day: date
) -> Dict[str, Card]:
    """As they are on `day`: results expected before it are no longer to come."""
    cards = {}
    for symbol in symbols:
        row, found = rows[symbol], raw.get(symbol)
        research = None if found is None else _research_from(found)
        expected = row["next_earnings"] or ""
        cards[symbol] = make_card(
            symbol, row["name"], row["sector"], row["values"], row["flags"], research, expected if expected >= day.isoformat() else "",
        )
    return cards


def _research_from(kept: Mapping[str, Any]) -> Research:
    return Research(
        kept["values"], frozenset(kept["not_used"]), kept["topics"], kept["warnings"], kept["as_of"],
        kept.get("industry", ""), kept.get("business", ""), kept.get("revenue_parts", {}), kept.get("revenue_year", ""),
        kept.get("headlines"), kept.get("data_ids", ()),
    )


def _settled(job: Job, saved: Mapping[Tuple[str, str], Sequence[AiAnswer]]) -> bool:
    answers = saved.get((job.contestant.id, job.step), [])
    return bool(answers) and (answers[-1].status != "rejected" or len(answers) >= ATTEMPTS[job.task])


def read_picks(content: Content) -> Tuple[Pick, ...]:
    return tuple(
        Pick(raw["symbol"], (raw["weight_pct"] / 100).quantize(WEIGHT_STEP, ROUND_DOWN), raw["reason"])
        for raw in content.get("picks", [])
    )


def opened_topics(content: Content, here: Mapping[str, Card], most: int) -> List[Tuple[str, str]]:
    """Stocks and topics a contestant gets full data of: the first ones it asked for that there are."""
    asked = dict.fromkeys(
        (o["symbol"], o["topic"]) for o in content["open"] if o["symbol"] in here and o["topic"] in here[o["symbol"]].topics
    )
    return list(asked)[:most]


def cited(raw: Mapping[str, Any]) -> List[Tuple[str, Decimal]]:
    return [(c["name"], Decimal(c["value"])) for c in raw["cites"]]


def _check_notes(content: Content, group: Sequence[Card]) -> List[str]:
    symbols = [n["symbol"] for n in content["notes"]]
    wanted = {c.symbol for c in group}
    problems = []
    if missing := sorted(wanted - set(symbols)):
        problems.append(f"no note about {', '.join(missing)}")
    if other := sorted(set(symbols) - wanted):
        problems.append(f"not among the cards: {', '.join(other)}")
    if len(set(symbols)) != len(symbols):
        problems.append("more than one note about the same stock")
    cards = {c.symbol: c for c in group}
    return problems + [f"{n['symbol']}: {p}" for n in content["notes"] if n["symbol"] in cards for p in _moat_problems(n, cards[n["symbol"]])]


def _silent_on_news(content: Content, group: Sequence[Card]) -> List[str]:
    with_news = {c.symbol for c in group if c.headlines}
    return [f"{n['symbol']}: no news, though its card has headlines" for n in content["notes"] if n["symbol"] in with_news and not n["news"].strip()]


def _silent_on_warnings(content: Content, desk: _Desk) -> List[str]:
    found = []
    for pick in content.get("picks", []):
        card = desk.cards.get(pick["symbol"])
        # Results that are near have their own word
        warnings = [w for w in card.warnings if w != FLAGS["earnings_soon"]] if card else []
        if warnings and WARNING_WORD not in pick["reason"]:
            found.append(
                f"{pick['symbol']}: warnings not answered: {'; '.join(warnings)}. Name the most serious one in \"reason\", "
                f"with the word {WARNING_WORD}, and say why you accept it. If you cannot, leave the stock out"
            )
    return found


def _moat_problems(note: Mapping[str, Any], card: Card) -> List[str]:
    judged = {**NO_MOAT, **note}
    return wrong_moat(
        judged["moat"], judged["moat_from"], judged["moat_why"], [(c["name"], Decimal(c["value"])) for c in judged["moat_cites"]], card
    )


def _without_wrong_moats(content: Content, group: Sequence[Card]) -> Content:
    """A judgement that still rests on nothing is taken out. The notes are worth keeping."""
    cards = {c.symbol: c for c in group}
    return {**content, "notes": [
        {**n, **NO_MOAT} if n["symbol"] in cards and _moat_problems(n, cards[n["symbol"]]) else n for n in content["notes"]
    ]}


def _check_comments(content: Content, stocks: Sequence[str], desk: _Desk, macro: Mapping[str, Any]) -> List[str]:
    comments = content["comments"]
    problems = []
    if sorted(c["symbol"] for c in comments) != sorted(stocks):
        problems.append(f"wanted one comment about each of {', '.join(stocks)}")
    for c in comments:
        if c["symbol"] in stocks:
            known = desk.known(c["symbol"], macro)
            problems += [f"{c['symbol']}: {p}" for p in (*wrong_citations(cited(c), known, 1), *wrong_numbers(c["text"], known))]
    return problems
