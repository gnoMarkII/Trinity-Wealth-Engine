"""The review of a season: every finished round, what decided it, medals and the hall of fame. Every figure and every
sentence is worked out from booked days; no AI is asked."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from application.arena.ai_talk import favourites, objections
from application.arena.books import SeasonBooks
from application.arena.event_view import headline
from application.arena.ports import ArenaStorePort, EventAnswer, Season
from core.arena import scoring
from core.arena.events import MARKET
from core.arena.models import BENCHMARK, Session, Stock
from core.arena.review import (
    CASH,
    Origin,
    beta,
    contributions,
    daily_returns,
    foresight,
    grown,
    opening_weights,
    origin,
)
from core.arena.rules import fill_day

ZERO = Decimal(0)
SCREENS = ("quality", "value")  # the rankings whose foresight is measured


@dataclass(frozen=True)
class Verdict:
    """A decision and the points it brought."""

    month: str  # of the round it was made in
    kind: str  # pick, answer or debate
    contestant: str
    points: Decimal
    symbol: Optional[str] = None
    why: str = ""
    about: Optional[str] = None  # the event


class SeasonReview:
    def __init__(self, store: ArenaStorePort, season: Season, finished: int, stocks: Mapping[str, Stock]) -> None:
        self._store = store
        self._season = season
        self._finished = finished
        self._stocks = stocks
        self._books = SeasonBooks(store, season)
        self._events = {e.number: e for e in store.events(season.id)}
        self._players = [c for c in self._books.contestants if not c.is_benchmark]

    # --- parts that several views share ----------------------------------------------------------

    @cached_property
    def _gains(self) -> List[Dict[str, Decimal]]:
        """Of every finished round, by contestant."""
        starts = [r.fill_on for r in self._books.rounds]
        found = {
            name: scoring.round_gains([(d.day, d.value) for d in book.days], starts, self._season.rules.start_cash)
            for name, book in self._books.now.items()
        }
        return [{name: gains[i] for name, gains in found.items()} for i in range(self._finished)]

    def _champion(self, index: int) -> Optional[str]:
        return scoring.champion({c.id: self._gains[index][c.id] for c in self._players})

    def _inside(self, index: int) -> List[Session]:
        start = self._books.rounds[index].fill_on
        return [s for s in self._books.sessions_of(index) if s.day >= start]

    @cached_property
    def _effects(self) -> Dict[str, Any]:
        return {c.id: self._books.effects_by_round(c.id) for c in self._players if c.kind in {"ai", "monkey"}}

    @cached_property
    def _verdicts(self) -> List[List[Verdict]]:
        """Of every finished round."""
        return [self._verdicts_of(i) for i in range(self._finished)]

    def _verdicts_of(self, index: int) -> List[Verdict]:
        opened = self._books.rounds[index]
        until = self._books.sessions_of(index)
        before = [s for s in until if s.day < opened.fill_on]
        reasons = {
            (d.contestant_id, p.symbol): p.reason for d in self._books.decisions if d.round_number == opened.number for p in d.picks
        }
        found = []
        for c in self._players:
            earlier, later = self._books.work_out(c.id, before), self._books.work_out(c.id, until)
            worth = earlier.days[-1].value if earlier.days else self._season.rules.start_cash
            found += [
                Verdict(opened.month, "pick", c.id, points, symbol, reasons.get((c.id, symbol), ""))
                for symbol, points in contributions(earlier, later, worth).items()
            ]
            if c.id in self._effects and (debate := self._effects[c.id][index][1]) is not None:
                found.append(Verdict(opened.month, "debate", c.id, debate))
        for a in self._answers_of(index):
            if (worth_pts := self._books.worth_of(a)) is not None:
                found.append(Verdict(
                    opened.month, "answer", a.contestant_id, worth_pts, a.changes[0].symbol if len(a.changes) == 1 else None, a.why, self._about(a)
                ))
        return found

    def _answers_of(self, index: int) -> List[EventAnswer]:
        number = self._books.rounds[index].number
        return [a for a in self._books.answers if self._events[a.event_number].round_number == number]

    def _about(self, answer: EventAnswer) -> str:
        return " · ".join(headline(h) for h in self._events[answer.event_number].happenings)

    @staticmethod
    def _extremes(verdicts: Sequence[Verdict]) -> List[Dict[str, Any]]:
        """The best and the worst of each kind; kinds are not compared, as they are not measured over the same days."""
        shown = []
        for kind in ("pick", "answer", "debate"):
            same = sorted((v for v in verdicts if v.kind == kind), key=lambda v: (v.points, v.contestant, v.symbol or ""))
            if same and same[-1].points > 0:
                shown.append({"helped": True, **vars(same[-1])})
            if same and same[0].points < 0:
                shown.append({"helped": False, **vars(same[0])})
        return shown

    # --- medals ----------------------------------------------------------------------------------

    @cached_property
    def _medals(self) -> List[List[Dict[str, Any]]]:
        return [self._medals_of(i) for i in range(self._finished)]

    def _medals_of(self, index: int) -> List[Dict[str, Any]]:
        """Judged on everything of the kind a contestant did in the round, so that one lucky case is not enough."""
        rules, inside = self._season.rules, self._inside(index)
        turned: Dict[str, List[Tuple[Decimal, str]]] = defaultdict(list)
        held: Dict[str, List[Tuple[Decimal, str]]] = defaultdict(list)
        insisted: Dict[str, List[Tuple[Decimal, str]]] = defaultdict(list)
        for a in self._answers_of(index):
            if a.status == "changed" and (worth := self._books.worth_of(a)) is not None:
                turned[a.contestant_id].append((worth, self._about(a)))
            if a.status == "kept" and (won := self._won_by_holding(a, inside)) is not None:
                held[a.contestant_id].append((won, self._about(a)))
        market = grown(BENCHMARK, inside)
        for contestant, symbol in objections(self._store, self._season, self._books.rounds[index], self._books.decisions):
            if (moved := grown(symbol, inside)) is not None and market is not None:
                insisted[contestant].append((moved - market, symbol))

        found = []

        def award(kind: str, cases: Mapping[str, List[Tuple[Decimal, str]]], needed: Decimal, average: bool) -> None:
            for c in self._players:
                if not (mine := cases.get(c.id)):
                    continue
                points = sum((p for p, _ in mine), ZERO) / (len(mine) if average else 1)
                if points >= needed:
                    found.append({
                        "kind": kind, "contestant": c.id, "points": points, "cases": len(mine), "about": mine[0][1] if len(mine) == 1 else None
                    })

        award("timely", turned, rules.medal_answer, average=False)
        award("steady", held, rules.medal_hold, average=True)
        award("stubborn", insisted, rules.medal_month, average=True)
        gains = self._gains[index]
        found += [
            {"kind": "monkey", "contestant": c.id, "points": gains[c.id] - gains["monkey"], "cases": 1, "about": None}
            for c in self._players if gains[c.id] < gains["monkey"]
        ]
        return found

    def _won_by_holding(self, answer: EventAnswer, inside: Sequence[Session]) -> Optional[Decimal]:
        """Points over the sessions after the event: of the stocks against the index, or of the index itself when the
        event was about the whole market."""
        event = self._events[answer.event_number]
        since = fill_day(event.found_at)
        after = [s for s in inside if s.day >= since][: self._season.rules.reveal_after]
        if not after:
            return None
        market = grown(BENCHMARK, after)
        if event.is_wide or market is None:
            return market
        held = {h.symbol for h in self._books.work_out(answer.contestant_id, [s for s in self._books.sessions if s.day < since]).holdings}
        moved = [g for h in event.happenings if h.symbol in held and h.symbol and (g := grown(h.symbol, after)) is not None]
        return sum(moved, ZERO) / len(moved) - market if moved else None

    # --- where the result came from --------------------------------------------------------------

    @cached_property
    def _openings(self) -> List[Dict[str, Dict[str, Decimal]]]:
        """Weights after the first trades of every round that has begun, by contestant."""
        found = []
        for index in range(len(self._books.rounds)):
            inside = self._inside(index)
            if not inside:
                break
            until = [s for s in self._books.sessions if s.day <= inside[0].day]
            found.append({name: opening_weights(self._books.work_out(name, until), inside[0]) for name in self._books.orders})
        return found

    @cached_property
    def _origins(self) -> List[Dict[str, Origin]]:
        sectors = {symbol: stock.sector for symbol, stock in self._stocks.items()}
        found = []
        for index in range(self._finished):
            inside, weights, gains = self._inside(index), self._openings[index], self._gains[index]
            if "equal-weight" not in weights:
                return []
            returns = {s: g for s in {s for w in weights.values() for s in w} if (g := grown(s, inside)) is not None}
            found.append({
                c.id: origin(weights[c.id], weights["equal-weight"], returns, sectors, gains[c.id] - gains["equal-weight"])
                for c in self._players
            })
        return found

    def _screens(self) -> Dict[str, Any]:
        """Whether the rankings of the screener told anything about the month that followed."""
        packets = self._store.packets(self._season.id)
        rows = []
        for name in SCREENS:
            found = []
            for index in range(self._finished):
                inside = self._inside(index)
                pool = packets[self._books.rounds[index].number].pool
                ranks = {s.symbol: s.ranks[name] for s in pool if name in s.ranks}
                returns = {s: g for s in ranks if (g := grown(s, inside)) is not None}
                if (seen := foresight(ranks, returns)) is not None:
                    found.append(seen)
            if found:
                rows.append({"screen": name, "average": sum(found, ZERO) / len(found), "right": sum(f > 0 for f in found), "rounds": len(found)})
        ready = self._finished >= self._season.rules.rounds
        return {"ready": ready, "rounds_needed": self._season.rules.rounds, "rows": rows if ready else []}

    # --- views -----------------------------------------------------------------------------------

    def view(self) -> Dict[str, Any]:
        rounds = [self._round(i) for i in range(self._finished)]
        return {
            "rounds": rounds[::-1],
            "season": self._whole() if rounds else None,
            "replay": {
                "books": [
                    {
                        "fill_on": self._books.rounds[i].fill_on,
                        "holdings": {
                            c.id: [
                                {"symbol": s, "weight_pct": w * 100} for s, w in sorted(weights[c.id].items(), key=lambda x: (-x[1], x[0]))
                                if s != CASH
                            ]
                            for c in self._players
                        },
                    }
                    for i, weights in enumerate(self._openings)
                ],
                "events": [
                    {"day": h.day, "headline": headline(h), "storm": h.kind == MARKET}
                    for e in self._events.values() if not e.missed for h in e.happenings
                ],
            },
        }

    def _round(self, index: int) -> Dict[str, Any]:
        opened, gains = self._books.rounds[index], self._gains[index]
        inside = self._inside(index)
        winner = self._champion(index)
        places = scoring.places({c.id: gains[c.id] for c in self._players})
        market = grown(BENCHMARK, inside)
        picks = favourites(self._store, self._season, opened)
        origins = self._origins[index] if self._origins else {}
        return {
            "number": opened.number,
            "month": opened.month,
            "first_day": inside[0].day,
            "last_day": inside[-1].day,
            "champion": winner,
            "index_gain_pct": gains["spy"],
            "beat_index": sum(gains[c.id] > gains["spy"] for c in self._players),
            "results": sorted(
                (
                    {
                        "id": c.id, "place": places[c.id], "gain_pct": gains[c.id], "excess_pct": gains[c.id] - gains["spy"],
                        "origin": vars(origins[c.id]) if c.id in origins else None,
                    }
                    for c in self._players
                ),
                key=lambda r: r["place"],
            ),
            "decisions": self._extremes(self._verdicts[index]),
            "medals": self._medals[index],
            "favourites": [
                {"id": name, "symbol": symbol, "excess_pct": moved - market}
                for name, symbol in picks.items() if (moved := grown(symbol, inside)) is not None and market is not None
            ],
        }

    def _whole(self) -> Dict[str, Any]:
        rules = self._season.rules
        days = {name: [d.value for d in book.days] for name, book in self._books.now.items()}
        total = {name: scoring.gain(values[-1], rules.start_cash) for name, values in days.items()}
        market = daily_returns(days["spy"], rules.start_cash)
        rows = []
        for c in self._players:
            parts = [o[c.id] for o in self._origins]
            moves = beta(daily_returns(days[c.id], rules.start_cash), market)
            rows.append({
                "id": c.id,
                "excess_pct": total[c.id] - total["spy"],
                "beta": moves,
                "market_pts": None if moves is None else (moves - 1) * total["spy"],
                "origin": {part: sum((getattr(o, part) for o in parts), ZERO) for part in ("sectors", "stocks", "other")} if parts else None,
                "medals": {
                    kind: count for kind in ("timely", "steady", "stubborn", "monkey")
                    if (count := sum((m["kind"], m["contestant"]) == (kind, c.id) for medals in self._medals for m in medals))
                },
            })
        return {
            "champion": self.season_champion(),
            "decisions": self._extremes([v for verdicts in self._verdicts for v in verdicts]),
            "rows": sorted(rows, key=lambda r: -r["excess_pct"]),
            "screens": self._screens(),
        }

    def season_champion(self) -> Optional[str]:
        """Only a season that was played to its end has one."""
        if self._season.status != "finished":
            return None
        return scoring.champion({c.id: self._books.now[c.id].days[-1].value for c in self._players})

    def hall(self) -> Dict[str, Any]:
        """The season's page in the hall of fame."""
        winner = self.season_champion()
        verdicts = [v for of_round in self._verdicts for v in of_round if v.kind == "pick"]
        return {
            "season_id": self._season.id,
            "status": self._season.status,
            "first_month": self._season.first_month,
            "last_month": self._books.rounds[self._finished - 1].month,
            "champion": winner,
            "excess_pct": None if winner is None else (
                (self._books.now[winner].days[-1].value - self._books.now["spy"].days[-1].value) / self._season.rules.start_cash * 100
            ),
            "rounds": [
                {"month": self._books.rounds[i].month, "champion": self._champion(i)} for i in range(self._finished)
            ],
            "decisions": self._extremes(verdicts),
        }


def season_review(
    store: ArenaStorePort,
    finished_rounds: Callable[[Season], int],
    stocks: Callable[[Season], Mapping[str, Stock]],
) -> Dict[str, Any]:
    """The latest season in full, and every real one in the hall of fame, newest first."""
    seasons = store.seasons()
    empty = {"rounds": [], "season": None, "replay": {"books": [], "events": []}}
    if not seasons:
        return {**empty, "hall": []}
    latest = seasons[-1]
    hall = []
    shown = empty
    for season in reversed(seasons):
        if season.practice and season is not latest:
            continue
        review = SeasonReview(store, season, finished_rounds(season), stocks(season))
        if season is latest:
            shown = review.view()
        if not season.practice and finished_rounds(season):
            hall.append(review.hall())
    return {**shown, "hall": hall}
