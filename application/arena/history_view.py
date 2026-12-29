"""Looks back at why a contestant chose as it did, from what was kept at the time. Nothing here is asked or worked out anew
except the results, which come from the booked days."""
from __future__ import annotations

from collections import Counter
from datetime import date
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from application.arena.ai_round import cards_from, opened_topics
from application.arena.ai_talk import accepted, deciding, round_talk
from application.arena.books import SeasonBooks
from application.arena.event_desk import limits_left, standing_of
from application.arena.event_view import event_rows
from application.arena.packet_builder import topic_shares
from application.arena.ports import AiAnswer, ArenaStorePort, Decision, EventBatch, Round, Season
from application.arena.readiness import lacking
from core.arena import scoring
from core.arena.models import OURS, Contestant, Stock
from core.arena.our_formula import Facts, buy_checks, may_buy, why_sell
from core.arena.stock_card import SHORT_VALUES, Card

HUNDRED = Decimal(100)
TASKS = ("shortlist", "notes", "draft", "comment", "final", "event")


def why_sold(
    store: ArenaStorePort, season: Season, rounds: Sequence[Round], decisions: Sequence[Decision]
) -> Dict[Tuple[int, str], str]:
    """By round and stock, from what the house formula knew when it chose."""
    found = {}
    chosen = {d.round_number: d.picks for d in decisions}
    for opened in rounds:
        start = store.preparation(season.id, opened.fill_on, "start").get("start", {})
        for symbol, raw in start.get("formula", {}).get("facts", {}).items():
            found[opened.number, symbol] = " · ".join(why_sell(Facts.from_dict(raw), season.rules))
        found.update({(opened.number, p.symbol): p.reason for p in chosen.get(opened.number, ()) if p.hold and not p.untouched})
    return found


def season_list(store: ArenaStorePort, seasons: Sequence[Season]) -> Dict[str, Any]:
    """What can be looked back at, newest first."""
    return {
        "seasons": [
            {
                "id": s.id, "status": s.status, "practice": s.practice, "first_month": s.first_month,
                "ai_model": s.ai.model if s.ai else None,
                "rounds": [{"number": r.number, "month": r.month, "fill_on": r.fill_on} for r in store.rounds(s.id)],
                "contestants": [{"id": c.id, "name": c.name, "kind": c.kind} for c in store.contestants(s.id) if not c.is_benchmark],
            }
            for s in reversed(seasons)
        ],
    }


class History:
    """One contestant in one season."""

    def __init__(self, store: ArenaStorePort, season: Season, contestant_id: str, stocks: Mapping[str, Stock]) -> None:
        self._store = store
        self._season = season
        self._stocks = stocks
        self._books = SeasonBooks(store, season)
        found = next((c for c in self._books.contestants if c.id == contestant_id and not c.is_benchmark), None)
        if found is None:
            raise LookupError(f"ไม่พบผู้แข่ง {contestant_id}")
        self._who: Contestant = found
        self._events = store.events(season.id)
        self._trades = store.trades(season.id).get(contestant_id, [])
        mine = [d for d in self._books.decisions if d.contestant_id == contestant_id]
        self._decisions = {d.round_number: d for d in mine}
        self._why_sold = why_sold(store, season, self._books.rounds, mine) if contestant_id == OURS else {}

    def round(self, number: int, finished_rounds: int) -> Dict[str, Any]:
        """Everything of one round, in the order it happened."""
        index = next((i for i, r in enumerate(self._books.rounds) if r.number == number), None)
        if index is None or number not in self._decisions:
            raise LookupError(f"ไม่พบรอบที่ {number}")
        opened = self._books.rounds[index]
        told, _ = self._told(index)
        return {
            "season_id": self._season.id,
            "contestant": {"id": self._who.id, "name": self._who.name, "kind": self._who.kind},
            "number": number,
            "month": opened.month,
            "submitted_at": opened.submitted_at,
            "fill_on": opened.fill_on,
            "list_as_of": opened.list_as_of,
            "reveal_after": self._season.rules.reveal_after,
            "result": self._result(index, number <= finished_rounds),
            **told,
        }

    def stock(self, symbol: str) -> Dict[str, Any]:
        """One stock through all the rounds in which this contestant had it before it."""
        rounds = []
        for index, opened in enumerate(self._books.rounds):
            if opened.number not in self._decisions:
                continue
            told, kept = self._told(index)
            found = self._about_stock(symbol, opened, told, kept)
            if found is not None:
                rounds.append({"number": opened.number, "month": opened.month, "fill_on": opened.fill_on, **found})
        if not rounds and symbol not in self._stocks:
            raise LookupError(f"ไม่พบหุ้น {symbol} ในฤดูกาลนี้")
        return {
            "season_id": self._season.id,
            "contestant": {"id": self._who.id, "name": self._who.name, "kind": self._who.kind},
            **self._called(symbol),
            "reveal_after": self._season.rules.reveal_after,
            "rounds": rounds,
        }

    # --- one round -------------------------------------------------------------------------------

    def _told(self, index: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """What the page tells of a round, and what was kept while it was prepared."""
        opened = self._books.rounds[index]
        kept = self._store.preparation(self._season.id, opened.fill_on)
        start = kept.get("start", {})
        decision = self._decisions[opened.number]
        answers = [a for a in self._store.answers(self._season.id, opened.fill_on) if a.contestant_id == self._who.id]
        answers = [a for a in answers if not a.step.startswith("event-")]
        mine = accepted(answers).get(self._who.id, {})
        used = deciding(mine)
        cites = {p["symbol"]: p["cites"] for p in used.content["picks"]} if used else {}
        held = (start.get("formula", {}).get("held", {}) if self._who.kind == "formula" else start.get("held", {}).get(self._who.id, {}))
        told: Dict[str, Any] = {
            "status": decision.status,
            "seed": decision.seed,
            "held": [
                {**self._called(s), "weight_pct": Decimal(w) * HUNDRED, **start.get("bought", {}).get(self._who.id, {}).get(s, {})}
                for s, w in sorted(held.items())
            ],
            "instructions": None, "economy": None, "proposed": [], "listed": [], "notes": [], "draft": None, "debate": None,
            "lacking": lacking(kept),
            "picks": [
                {**self._called(p.symbol), "weight_pct": p.weight * HUNDRED, "reason": p.reason, "cites": cites.get(p.symbol, [])}
                for p in decision.picks
            ],
            "formula": None,
            "events": self._answered(opened, kept, {p.symbol for p in decision.picks} | held.keys()),
            "trades": self._traded(index),
            "rejected": self._rejected(answers),
        }
        if self._who.kind == "ai":
            told.update(self._ai_steps(opened, kept, answers, mine))
        elif self._who.id == OURS and "formula" in start:
            told["formula"] = self._formula(opened, start["formula"]["facts"], held, decision)
        return told, kept

    def _ai_steps(
        self, opened: Round, kept: Mapping[str, Any], answers: Sequence[AiAnswer], mine: Mapping[str, AiAnswer]
    ) -> Dict[str, Any]:
        draft = mine.get("draft")
        # A list that broke a rule to the end was still drawn from.
        proposed = next((a.content.get("symbols", []) for a in reversed(answers) if a.step == "shortlist"), [])
        listed = kept.get("lists", {}).get(self._who.id, [])
        looked_into = self._opened(opened, kept, answers, mine)
        players = round_talk(
            self._store, self._season, opened, self._books.contestants, self._books.decisions, self._stocks
        )["players"]
        me = next(p for p in players if p["id"] == self._who.id)
        return {
            "instructions": self._instructions(),
            "economy": _economy(kept.get("start", {}).get("macro")),
            "proposed": [self._called(s) for s in proposed],
            "listed": [self._called(s) for s in listed],
            "notes": [
                {
                    **self._called(n["symbol"]), "good": n["for"], "bad": n["against"], "news": n.get("news") or None, "view": n["view"],
                    "moat": {
                        "size": n["moat"], "sources": n["moat_from"], "why": n["moat_why"], "cites": n["moat_cites"],
                    } if "moat" in n else None,
                    "listed": n["symbol"] in listed, "opened": [topic for s, topic in looked_into if s == n["symbol"]],
                }
                for step, answer in mine.items() if step.startswith("notes-") for n in answer.content["notes"]
            ],
            "draft": {
                "favourite": draft.content["favourite"],
                "tease": draft.content["tease"],
                "picks": [
                    {**self._called(p["symbol"]), "weight_pct": p["weight_pct"], "reason": p["reason"], "cites": p["cites"]}
                    for p in draft.content["picks"]
                ],
            } if draft else None,
            "debate": {
                "said": [{"contestant": me["id"], **c} for c in me["comments"]],
                "heard": [{"contestant": p["id"], **c} for p in players if p is not me for c in p["comments"]],
                "moves": me["moves"],
                "because": me["because"],
                "replies": me["replies"],
            } if "comment" in mine else None,
        }

    def _instructions(self) -> Optional[Dict[str, Any]]:
        """What it is told every time and for each task, frozen when the season started."""
        setup = self._season.ai
        if setup is None:
            return None
        parts = ("common", self._who.recipe, *TASKS)
        return {
            "model": setup.model,
            "parts": [
                {"name": "school" if name == self._who.recipe else name, "text": setup.prompts[f"{name}.md"]}
                for name in parts if f"{name}.md" in setup.prompts
            ],
        }

    def _opened(
        self, opened: Round, kept: Mapping[str, Any], answers: Sequence[AiAnswer], mine: Mapping[str, AiAnswer]
    ) -> List[Tuple[str, str]]:
        """Stocks and topics whose full data was opened, by the same limit as then."""
        steps = sorted({a.step for a in answers if a.step.startswith("notes-")}, key=lambda s: int(s.split("-")[1]))
        shares = topic_shares(self._season.rules.topics, max(1, len(steps)))
        found: List[Tuple[str, str]] = []
        for step, most in zip(steps, shares):
            if step in mine and "research" in kept:
                content = mine[step].content
                cards = cards_from([n["symbol"] for n in content["notes"]], kept["start"]["rows"], kept["research"], opened.fill_on)
                found += opened_topics(content, cards, most)
        return found

    def _formula(
        self, opened: Round, raw: Mapping[str, Any], held: Mapping[str, Any], decision: Decision
    ) -> Dict[str, Any]:
        rules = self._season.rules
        facts = {symbol: Facts.from_dict(values) for symbol, values in raw.items()}
        pool = self._store.packets(self._season.id)[opened.number].pool
        chosen = {p.symbol for p in decision.picks}
        sectors = {s.symbol: s.sector for s in (*self._stocks.values(), *pool)}
        taken = Counter(sectors.get(s, "") for s in chosen)

        def outcome(symbol: str) -> str:
            if symbol in held:
                return "kept" if symbol in chosen else "sold"
            if symbol in chosen:
                return "bought"
            if not may_buy(facts.get(symbol), rules):
                return "failed"
            return "sector_full" if taken[sectors.get(symbol, "")] >= rules.per_sector else "no_room"

        rows = [
            {
                **self._called(symbol),
                "outcome": outcome(symbol),
                "checks": [
                    {"name": c.name, "value": c.value, "limit": c.limit, "passed": c.passed} for c in buy_checks(facts[symbol], rules)
                ] if symbol in facts else [],
                "marks": list(facts[symbol].odd_profit) if symbol in facts else [],
                "why_sold": self._why_sold.get((opened.number, symbol), "") if symbol in held else "",
            }
            for symbol in sorted({*(s.symbol for s in pool), *held})
        ]
        return {"looked_at": len(rows), "stocks": rows}

    def _answered(self, opened: Round, kept: Mapping[str, Any], owned: Set[str]) -> List[Dict[str, Any]]:
        """Events of the round this contestant had to do with, oldest first. One batch may tell of the stocks of others too."""
        found = []
        batches = [e for e in self._events if e.round_number == opened.number]
        by_number = {e.number: e for e in batches}
        for row in reversed(event_rows(self._books, batches, self._stocks, only=self._who.id)):
            owned = owned | {c["symbol"] for a in row["answers"] for c in a["changes"]}
            happenings = [h for h in row["happenings"] if h["symbol"] is None or h["symbol"] in owned]
            if not row["answers"] or not happenings:
                continue
            batch = by_number[row["number"]]
            asked = [
                a for a in self._store.answers(self._season.id, batch.day)
                if a.contestant_id == self._who.id and a.step == f"event-{row['number']}"
            ]
            found.append({
                "number": row["number"], "found_at": row["found_at"], "happenings": happenings, "answer": row["answers"][0],
                "lacking": row["lacking"], "data_pending": row["data_pending"],
                "seen": self._seen_at_event(opened, kept, batch) if asked else None,
                "touched": [
                    {**self._called(t["symbol"]), "effect": t["effect"], "how": t["how"]}
                    for a in asked if a.status == "ok" for t in a.content.get("touched", []) if t["effect"] != "none"
                ],
                "rejected": self._rejected(asked),
            })
        return found

    def _seen_at_event(self, opened: Round, kept: Mapping[str, Any], batch: EventBatch) -> Optional[Dict[str, Any]]:
        """The portfolio, rights and data an AI answered from. Of an event of the whole market it saw a line about every
        stock it could buy; the full card only of the stocks an event is about."""
        name = f"event-{batch.number}"
        seen = self._store.preparation(self._season.id, batch.day, name).get(name)
        answer = next(a for a in self._books.answers if (a.event_number, a.contestant_id) == (batch.number, self._who.id))
        if seen is None or "start" not in kept:
            return None
        now = standing_of(self._books, self._who.id, answer.answered_at)
        before = [a for a in self._books.answers if a.answered_at < answer.answered_at]
        limits = limits_left(self._events, before, self._who.id, batch, self._season.rules)
        rows = kept["start"]["rows"]
        about = {h.symbol for h in batch.happenings if h.symbol}
        listed = set(kept.get("lists", {}).get(self._who.id, [])) if batch.is_wide else set()
        cards = cards_from(sorted((listed | now.weights.keys()) & rows.keys()), rows, {**kept.get("research", {}), **seen["research"]}, batch.day)

        def data(symbol: str) -> Optional[Dict[str, Any]]:
            card = cards.get(symbol)
            if card is None or not (symbol in about or batch.is_wide):
                return None
            as_of = card.as_of or None
            if symbol in about:
                return {
                    "full": True, "as_of": as_of, "values": _values(card.values), "warnings": list(card.warnings),
                    "topics": [{"topic": t, "values": _values(values)} for t, values in card.topics.items()],
                }
            line = {**{v: card.values[v] for v in SHORT_VALUES}, "warnings": Decimal(len(card.warnings))}
            return {"full": False, "as_of": as_of, "values": _values(line), "warnings": [], "topics": []}

        def told(symbol: str) -> Dict[str, Any]:
            background = seen["background"].get(symbol, {}) if symbol in about else {}
            return {
                **self._called(symbol),
                "weight_pct": now.weights[symbol] * HUNDRED if symbol in now.weights else None,
                "since_round_pct": seen["since"].get(symbol),
                "data": data(symbol),
                "headlines": [{"day": h["date"], "title": h["title"]} for h in background.get("headlines", [])],
                "talked_about": background.get("talked_about"),
                "earlier_reports": _values(background.get("after_earlier_reports") or {}),
            }

        return {
            "cash_pct": now.cash * HUNDRED,
            "may_change_pct": limits.turnover * HUNDRED,
            "answers_left": limits.answers,
            "economy": _economy(seen["macro"]),
            "stocks": [told(s) for s in sorted(cards.keys() | now.weights.keys(), key=lambda s: (s not in about, s not in now.weights, s))],
        }

    def _traded(self, index: int) -> List[Dict[str, Any]]:
        opened, until = self._books.rounds[index], self._end(index)
        return [
            {
                **self._called(t.symbol), "day": t.day, "side": t.side, "why": t.reason,
                "note": self._why_sold.get((opened.number, t.symbol), "") if (t.side, t.reason) == ("sell", "rebalance") else "",
                "shares": t.shares, "price": t.price, "cost": t.cost,
            }
            for t in self._trades if opened.fill_on <= t.day < until
        ]

    def _result(self, index: int, is_finished: bool) -> Optional[Dict[str, Any]]:
        """None before the first session of the round is booked."""
        starts = [r.fill_on for r in self._books.rounds]
        values = self._store.values(self._season.id)
        mine, spy = (
            scoring.round_gains([(d.day, d.value) for d in values.get(name, [])], starts, self._season.rules.start_cash)
            for name in (self._who.id, "spy")
        )
        if index >= len(mine):
            return None
        effects = self._books.effects_by_round(self._who.id)
        by_events, by_debate = effects[index] if index < len(effects) else (None, None)
        return {
            "finished": is_finished, "gain_pct": mine[index], "spy_gain_pct": spy[index] if index < len(spy) else None,
            "events_pts": by_events, "debate_pts": by_debate,
        }

    def _rejected(self, answers: Iterable[AiAnswer]) -> List[Dict[str, Any]]:
        return [
            {
                "step": a.step, "attempt": a.attempt, "gave_up": a.status == "gave_up", "answered_at": a.answered_at,
                "problems": list(a.problems), "lines": _in_words(a.content),
            }
            for a in answers if a.status != "ok"
        ]

    def _end(self, index: int) -> date:
        rounds = self._books.rounds
        return rounds[index + 1].fill_on if index + 1 < len(rounds) else date.max

    def _called(self, symbol: str) -> Dict[str, Any]:
        stock = self._stocks.get(symbol)
        return {"symbol": symbol, "name": stock.name if stock else symbol, "sector": stock.sector if stock else None}

    # --- one stock -------------------------------------------------------------------------------

    def _about_stock(
        self, symbol: str, opened: Round, told: Mapping[str, Any], kept: Mapping[str, Any]
    ) -> Optional[Dict[str, Any]]:
        def one(rows: Iterable[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
            return next((r for r in rows if r["symbol"] == symbol), None)

        def some(rows: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
            return [r for r in rows if r["symbol"] == symbol]

        debate, draft, before = told["debate"] or {}, told["draft"], one(told["held"])
        note = one(told["notes"])
        found = {
            "status": told["status"],
            "held_pct": before["weight_pct"] if before else None,
            "data": self._data_seen(symbol, opened, kept, note["opened"] if note else []),
            "proposed": one(told["proposed"]) is not None,
            "listed": one(told["listed"]) is not None,
            "note": note,
            "draft": one(draft["picks"]) if draft else None,
            "comments": some([*debate.get("said", []), *debate.get("heard", [])]),
            "move": one(debate.get("moves", [])),
            "because": some(debate.get("because", [])),
            "replies": some(debate.get("replies", [])),
            "pick": one(told["picks"]),
            "formula": one(told["formula"]["stocks"]) if told["formula"] else None,
            "events": [
                {
                    **e, "happenings": about_it or e["happenings"], "touched": some(e["touched"]),
                    "seen": {**e["seen"], "stocks": some(e["seen"]["stocks"])} if e["seen"] else None,
                } for e in told["events"]
                if (about_it := some(e["happenings"])) or one(e["answer"]["changes"]) is not None
            ],
            "trades": some(told["trades"]),
        }
        return found if any(v for name, v in found.items() if name != "status") else None

    def _data_seen(
        self, symbol: str, opened: Round, kept: Mapping[str, Any], topics: Sequence[str]
    ) -> Optional[Dict[str, Any]]:
        """The full card when this contestant read it, else the line of the first table, else nothing."""
        start = kept.get("start", {})
        row = start.get("rows", {}).get(symbol)
        if self._who.kind != "ai" or row is None:
            return None
        in_pool = symbol in {s.symbol for s in self._store.packets(self._season.id)[opened.number].pool}
        held = start["held"]
        listed = {s for symbols in kept.get("lists", {}).values() for s in symbols}
        # A stock that left the list is known to its holder only.
        if symbol in held.get(self._who.id, {}) or in_pool and (symbol in listed or any(symbol in h for h in held.values())):
            card: Card = cards_from([symbol], start["rows"], kept.get("research", {}), opened.fill_on)[symbol]
            return {
                "full": True, "industry": card.industry or None, "business": card.business or None,
                "revenue_year": card.revenue_year or None, "revenue_parts": _values(card.revenue_parts), "as_of": card.as_of or None, "values": _values(card.values), "warnings": list(card.warnings),
                "topics": [{"topic": t, "values": _values(card.topics[t])} for t in topics if t in card.topics],
                "next_earnings": card.next_earnings or None,
                "headlines": None if card.headlines is None else [{"day": h["date"], "title": h["title"]} for h in card.headlines],
            }
        if not in_pool:
            return None
        return {
            "full": False, "as_of": start["as_of"], "values": _values(row["values"]), "warnings": list(row["flags"]), "topics": [],
        }


def _values(values: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """A value, or in words why there is none."""
    return [
        {"name": n, "value": None, "note": v} if isinstance(v, str) else {"name": n, "value": v, "note": None} for n, v in values.items()
    ]


def _economy(macro: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not macro:
        return None
    report, sectors = macro.get("report") or {}, macro.get("sectors") or {}
    return {
        "numbers": [{"name": name, "value": n["value"], "day": n["date"]} for name, n in macro["numbers"].items()],
        "report_on": report.get("date"),
        "regimes": [{"name": name, "pct": pct} for name, pct in report.get("regime_probabilities_pct", {}).items()],
        "risks": report.get("main_risks", []),
        "sectors_on": sectors.get("date"),
        "sectors": sectors.get("against_sp500", []),
        "ahead": [{"day": e["date"], "title": e["event"]} for e in macro.get("events", [])],
    }


def _in_words(content: Mapping[str, Any]) -> List[str]:
    """An answer that did not count, whatever its step, in lines to read."""
    lines = [", ".join(content["symbols"])] if content.get("symbols") else []
    lines += [f"{n['symbol']} ({n['view']}): + {n['for']} / - {n['against']}" for n in content.get("notes", [])]
    lines += [f"{p['symbol']} {p['weight_pct'].normalize():f}%: {p['reason']}" for p in content.get("picks", [])]
    lines += [f"{c['symbol']} ({c['stance']}): {c['text']}" for c in content.get("comments", [])]
    lines += [f"{r['symbol']} ({r['school']}, {'yes' if r['convinced'] else 'no'}): {r['text']}" for r in content.get("replies", [])]
    for c in content.get("changes", []):
        about = f" -> {c['to_weight_pct'].normalize():f}%" if "to_weight_pct" in c else f" ({c['school']})"
        lines.append(f"{c['symbol']}{about}: {c['why']}")
    return [*lines, content["why"]] if content.get("why") else lines
