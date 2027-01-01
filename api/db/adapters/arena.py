"""The simulated stock league."""
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.arena_repository as arena_repo_dao
from application.arena.ports import (
    AiAnswer,
    AiSetup,
    Announcement,
    ArenaStorePort,
    Booking,
    Decision,
    EventAnswer,
    EventBatch,
    LeaseLostError,
    Prediction,
    Round,
    RoundPacket,
    Season,
    SeasonConflictError,
)
from core.arena.events import Happening
from core.arena.models import (
    Bar,
    Change,
    Contestant,
    Correction,
    DayValue,
    Pick,
    Rules,
    Session,
    Settlement,
    Stock,
    Trade,
)


def _prediction_row(p: Prediction) -> Sequence[Any]:
    return p.round_number, p.who, p.champion, p.below_monkey, p.made_at.isoformat()


def _number_json(value: Any) -> str:
    """Decimals as plain numbers; the ones kept this way have been rounded, so nothing is lost."""
    return json.dumps(value, ensure_ascii=False, default=lambda v: float(v) if isinstance(v, Decimal) else str(v))


def _exact_json(text: str) -> Any:
    return json.loads(text, parse_float=Decimal, parse_int=Decimal)


class SqliteArenaStoreAdapter(_SqliteAdapterBase, ArenaStorePort):
    """The simulated stock league. Each call is one transaction."""

    def latest_season(self) -> Optional[Season]:
        with self._connection() as conn:
            row = arena_repo_dao.latest_season(conn)
        return None if row is None else self._season(row)

    def seasons(self) -> List[Season]:
        with self._connection() as conn:
            return [self._season(row) for row in arena_repo_dao.seasons(conn)]

    @staticmethod
    def _season(row: sqlite3.Row) -> Season:
        return Season(
            id=row["season_id"],
            status=row["status"],
            practice=bool(row["practice"]),
            first_month=row["first_month"],
            rules=Rules.from_dict(json.loads(row["rules_json"])),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_run_at=datetime.fromisoformat(row["last_run_at"]) if row["last_run_at"] else None,
            last_error=row["last_error"],
            ai=AiSetup(**json.loads(row["ai_json"])) if row["ai_json"] else None,
        )

    def create_season(
        self, practice: bool, first_month: str, rules: Rules, contestants: Sequence[Contestant], now: datetime,
        ai: Optional[AiSetup] = None,
    ) -> Season:
        frozen = None if ai is None else json.dumps({"model": ai.model, "prompts": dict(ai.prompts)}, ensure_ascii=False)
        try:
            with self._connection(write=True) as conn:
                season_id = arena_repo_dao.insert_season(
                    conn, practice, first_month, json.dumps(rules.to_dict()), now.isoformat(), frozen
                )
                arena_repo_dao.insert(
                    conn, "arena_contestants", season_id,
                    [(i, c.id, c.name, c.kind, c.recipe) for i, c in enumerate(contestants)],
                )
        except sqlite3.IntegrityError as exc:
            raise SeasonConflictError("มีฤดูกาลที่กำลังแข่งอยู่แล้ว") from exc
        return Season(season_id, "active", practice, first_month, rules, now, ai=ai)

    def end_season(self, season_id: int, status: str, now: datetime) -> bool:
        with self._connection(write=True) as conn:
            return arena_repo_dao.end_season(conn, season_id, status, now.isoformat())

    def note_run(self, season_id: int, now: datetime, error: Optional[str]) -> None:
        with self._connection(write=True) as conn:
            arena_repo_dao.note_run(conn, season_id, now.isoformat(), error)

    def _rows(self, table: str, season_id: int) -> List[sqlite3.Row]:
        with self._connection() as conn:
            return arena_repo_dao.rows(conn, table, season_id)

    def contestants(self, season_id: int) -> List[Contestant]:
        return [
            Contestant(r["contestant_id"], r["name"], r["kind"], r["recipe"])
            for r in self._rows("arena_contestants", season_id)
        ]

    def rounds(self, season_id: int) -> List[Round]:
        return [
            Round(
                r["number"], r["month"], datetime.fromisoformat(r["submitted_at"]), date.fromisoformat(r["fill_on"]),
                date.fromisoformat(r["list_as_of"]), r["recipe_version"],
            )
            for r in self._rows("arena_rounds", season_id)
        ]

    def open_round(
        self, season_id: int, opened: Round, packet: RoundPacket, decisions: Sequence[Decision], guess: Prediction
    ) -> bool:
        def stocks(items: Sequence[Stock]) -> List[Dict[str, Any]]:
            return [
                {"symbol": s.symbol, "name": s.name, "sector": s.sector, "ranks": dict(s.ranks), "member_of": s.member_of}
                for s in items
            ]

        payload = {
            "pool": stocks(packet.pool),
            "outside_pool": stocks(packet.outside_pool),
            "random_books": packet.random_books,
            "random_seed": packet.random_seed,
        }
        with self._connection(write=True) as conn:
            months = {r["month"] for r in arena_repo_dao.rows(conn, "arena_rounds", season_id)}
            if opened.month in months or not arena_repo_dao.is_active(conn, season_id):
                return False
            arena_repo_dao.insert(conn, "arena_rounds", season_id, [(
                opened.number, opened.month, opened.submitted_at.isoformat(), opened.fill_on.isoformat(),
                opened.list_as_of.isoformat(), opened.recipe_version,
            )])
            arena_repo_dao.insert(
                conn, "arena_packets", season_id, [(opened.number, json.dumps(payload, ensure_ascii=False))]
            )
            arena_repo_dao.insert(conn, "arena_decisions", season_id, [
                (
                    d.round_number, d.contestant_id,
                    json.dumps([[p.symbol, str(p.weight), p.reason, p.hold, p.untouched] for p in d.picks], ensure_ascii=False),
                    d.seed, d.status,
                )
                for d in decisions
            ])
            arena_repo_dao.insert(conn, "arena_predictions", season_id, [_prediction_row(guess)])
        return True

    def predictions(self, season_id: int) -> List[Prediction]:
        return [
            Prediction(
                r["round_number"], r["who"], r["champion"], r["below_monkey"], datetime.fromisoformat(r["made_at"])
            )
            for r in self._rows("arena_predictions", season_id)
        ]

    def add_prediction(self, season_id: int, prediction: Prediction) -> bool:
        try:
            with self._connection(write=True) as conn:
                arena_repo_dao.insert(conn, "arena_predictions", season_id, [_prediction_row(prediction)])
        except sqlite3.IntegrityError:
            return False
        return True

    def take_lease(self, season_id: int, holder: str, now: datetime, until: datetime) -> bool:
        with self._connection(write=True) as conn:
            return arena_repo_dao.take_lease(
                conn, season_id, holder, *(t.astimezone(timezone.utc).isoformat() for t in (now, until))
            )

    def end_lease(self, season_id: int, holder: str) -> None:
        with self._connection(write=True) as conn:
            arena_repo_dao.end_lease(conn, season_id, holder)

    def preparation(self, season_id: int, day: date, part: Optional[str] = None) -> Dict[str, Any]:
        with self._connection() as conn:
            if part is None:
                found = arena_repo_dao.rows_of_day(conn, "arena_preparations", season_id, day.isoformat())
            else:
                found = arena_repo_dao.part_of_day(conn, season_id, day.isoformat(), part)
        return {r["part"]: _exact_json(r["payload_json"]) for r in found}

    def parts_named(self, season_id: int, day: date, prefix: str) -> Dict[str, Any]:
        with self._connection() as conn:
            found = arena_repo_dao.parts_named(conn, season_id, day.isoformat(), prefix)
        return {r["part"]: _exact_json(r["payload_json"]) for r in found}

    def add_request(self, season_id: int, day: date, part: str, payload: Mapping[str, Any]) -> bool:
        try:
            with self._connection(write=True) as conn:
                if not arena_repo_dao.is_active(conn, season_id):
                    return False
                arena_repo_dao.insert(conn, "arena_preparations", season_id, [(day.isoformat(), part, _number_json(payload))])
        except sqlite3.IntegrityError:
            return False
        return True

    def _insert_as_holder(
        self, season_id: int, holder: str, table: str, row: Sequence[Any], not_booked: Optional[str] = None
    ) -> None:
        try:
            with self._connection(write=True) as conn:
                if not arena_repo_dao.has_lease(conn, season_id, holder):
                    raise LeaseLostError("งานอีกชุดกำลังเตรียมรอบนี้อยู่")
                if not_booked is not None and (arena_repo_dao.last_day(conn, season_id) or "") >= not_booked:
                    raise LeaseLostError(f"ปิดบัญชีวันที่ {not_booked} ไปแล้ว คำสั่งนี้มาช้าเกินไป")
                arena_repo_dao.insert(conn, table, season_id, [row])
        except sqlite3.IntegrityError as exc:
            raise LeaseLostError("งานอีกชุดบันทึกขั้นนี้ไปแล้ว") from exc

    def save_preparation(self, season_id: int, holder: str, day: date, part: str, payload: Mapping[str, Any]) -> None:
        self._insert_as_holder(season_id, holder, "arena_preparations", (day.isoformat(), part, _number_json(payload)))

    def answers(self, season_id: int, day: date) -> List[AiAnswer]:
        with self._connection() as conn:
            found = arena_repo_dao.rows_of_day(conn, "arena_ai_answers", season_id, day.isoformat())
        return sorted(
            (
                AiAnswer(
                    r["contestant_id"], r["step"], r["attempt"], r["status"], datetime.fromisoformat(r["answered_at"]),
                    r["model"], _exact_json(r["content_json"]), json.loads(r["problems_json"]),
                )
                for r in found
            ),
            key=lambda a: (a.contestant_id, a.step, a.attempt),
        )

    def save_answer(self, season_id: int, holder: str, day: date, answer: AiAnswer) -> None:
        self._insert_as_holder(season_id, holder, "arena_ai_answers", (
            day.isoformat(), answer.contestant_id, answer.step, answer.attempt, answer.status,
            answer.answered_at.isoformat(), answer.model, _number_json(answer.content),
            json.dumps(list(answer.problems), ensure_ascii=False),
        ))

    def decisions(self, season_id: int) -> List[Decision]:
        return [
            Decision(
                r["round_number"], r["contestant_id"],
                tuple(Pick(symbol, Decimal(weight), *rest) for symbol, weight, *rest in json.loads(r["picks_json"])),
                r["seed"], r["status"],
            )
            for r in self._rows("arena_decisions", season_id)
        ]

    def announcements(self, season_id: int) -> List[Announcement]:
        return [
            Announcement(r["number"], r["title"], r["detail"], r["link"], datetime.fromisoformat(r["made_at"]))
            for r in self._rows("arena_announcements", season_id)
        ]

    def add_announcement(self, season_id: int, title: str, detail: str, link: str, now: datetime) -> Optional[Announcement]:
        with self._connection(write=True) as conn:
            if not arena_repo_dao.is_active(conn, season_id):
                return None
            number = len(arena_repo_dao.rows(conn, "arena_announcements", season_id)) + 1
            arena_repo_dao.insert(conn, "arena_announcements", season_id, [(number, title, detail, link, now.isoformat())])
        return Announcement(number, title, detail, link, now)

    def events(self, season_id: int) -> List[EventBatch]:
        found = []
        for r in self._rows("arena_events", season_id):
            raw = _exact_json(r["payload_json"])
            found.append(EventBatch(
                r["number"], r["round_number"], date.fromisoformat(r["day"]), datetime.fromisoformat(r["found_at"]),
                tuple(
                    Happening(**{
                        **h, "day": date.fromisoformat(h["day"]),
                        "number": None if h["number"] is None else int(h["number"]),
                        "facts": {name: Decimal(value) for name, value in h["facts"].items()},
                    })
                    for h in raw["happenings"]
                ),
                raw["missed"],
            ))
        return found

    def add_event(self, season_id: int, holder: str, batch: EventBatch) -> None:
        payload = {
            "missed": batch.missed,
            "happenings": [
                {
                    "kind": h.kind, "day": h.day.isoformat(), "symbol": h.symbol,
                    "facts": {name: str(value) for name, value in h.facts.items()},
                    "title": h.title, "detail": h.detail, "link": h.link, "number": h.number,
                }
                for h in batch.happenings
            ],
        }
        self._insert_as_holder(season_id, holder, "arena_events", (
            batch.number, batch.round_number, batch.day.isoformat(), batch.found_at.isoformat(), _number_json(payload),
        ))

    def event_answers(self, season_id: int) -> List[EventAnswer]:
        found = []
        for r in self._rows("arena_event_answers", season_id):
            raw = _exact_json(r["payload_json"])
            found.append(EventAnswer(
                r["event_number"], r["contestant_id"], r["status"], datetime.fromisoformat(r["answered_at"]),
                tuple(Change(s, Decimal(before), Decimal(after), why) for s, before, after, why in raw["changes"]),
                raw["why"], date.fromisoformat(r["fill_on"]) if r["fill_on"] else None, raw["cites"],
                None if raw["seed"] is None else int(raw["seed"]), raw["model"],
                tuple(Stock(s["symbol"], s["name"], s["sector"], {}, ()) for s in raw["stocks"]),
            ))
        return found

    def add_event_answer(self, season_id: int, holder: str, answer: EventAnswer) -> None:
        payload = {
            "changes": [[c.symbol, str(c.from_weight), str(c.to_weight), c.reason] for c in answer.changes],
            "why": answer.why, "cites": dict(answer.cites), "seed": answer.seed, "model": answer.model,
            "stocks": [{"symbol": s.symbol, "name": s.name, "sector": s.sector} for s in answer.stocks],
        }
        fill_on = answer.fill_on.isoformat() if answer.fill_on else None
        self._insert_as_holder(season_id, holder, "arena_event_answers", (
            answer.event_number, answer.contestant_id, answer.status, answer.answered_at.isoformat(), fill_on, _number_json(payload),
        ), not_booked=fill_on)

    def packets(self, season_id: int) -> Dict[int, RoundPacket]:
        def stocks(items: List[Dict[str, Any]]) -> List[Stock]:
            return [Stock(**{**s, "member_of": tuple(s["member_of"])}) for s in items]

        found = {}
        for r in self._rows("arena_packets", season_id):
            raw = json.loads(r["payload_json"])
            found[r["round_number"]] = RoundPacket(
                stocks(raw["pool"]), stocks(raw["outside_pool"]), raw["random_books"], raw["random_seed"]
            )
        return found

    def sessions(self, season_id: int) -> List[Session]:
        by_day: Dict[str, Dict[str, Bar]] = {}
        for r in self._rows("arena_prices", season_id):
            by_day.setdefault(r["day"], {})[r["symbol"]] = Bar(
                None if r["open"] is None else Decimal(r["open"]),
                Decimal(r["close"]), Decimal(r["dividend"]), Decimal(r["split"]),
            )
        return [Session(date.fromisoformat(day), bars) for day, bars in by_day.items()]

    def corrections(self, season_id: int) -> List[Correction]:
        return [
            Correction(
                r["symbol"], date.fromisoformat(r["ex_day"]), r["kind"], Decimal(r["amount"]),
                date.fromisoformat(r["booked_on"]),
            )
            for r in self._rows("arena_corrections", season_id)
        ]

    def settlements(self, season_id: int) -> List[Settlement]:
        return [
            Settlement(
                r["symbol"], Decimal(r["price"]), r["source"], datetime.fromisoformat(r["confirmed_at"]),
                date.fromisoformat(r["effective_on"]),
            )
            for r in self._rows("arena_settlements", season_id)
        ]

    def add_settlement(self, season_id: int, settlement: Settlement) -> bool:
        try:
            with self._connection(write=True) as conn:
                arena_repo_dao.insert(conn, "arena_settlements", season_id, [(
                    settlement.symbol, str(settlement.price), settlement.source,
                    settlement.confirmed_at.isoformat(), settlement.effective_on.isoformat(),
                )])
        except sqlite3.IntegrityError:
            return False
        return True

    def book(self, season_id: int, after: Optional[date], booking: Booking) -> bool:
        with self._connection(write=True) as conn:
            last = arena_repo_dao.last_day(conn, season_id)
            if last != (after.isoformat() if after else None) or not arena_repo_dao.is_active(conn, season_id):
                return False
            arena_repo_dao.insert(conn, "arena_prices", season_id, [
                (
                    s.day.isoformat(), symbol, None if bar.open is None else str(bar.open),
                    str(bar.close), str(bar.dividend), str(bar.split),
                )
                for s in booking.sessions for symbol, bar in s.bars.items()
            ])
            arena_repo_dao.insert(conn, "arena_corrections", season_id, [
                (c.symbol, c.ex_day.isoformat(), c.kind, str(c.amount), c.booked_on.isoformat())
                for c in booking.corrections
            ])
            arena_repo_dao.insert(conn, "arena_daily_values", season_id, [
                (d.day.isoformat(), name, str(d.value), str(d.cash)) for name, days in booking.values.items() for d in days
            ])
            seq = arena_repo_dao.next_seq(conn, season_id)
            trades = [(name, t) for name, made in booking.trades.items() for t in made]
            arena_repo_dao.insert(conn, "arena_trades", season_id, [
                (
                    seq + i, name, t.day.isoformat(), t.symbol, t.side, t.reason,
                    str(t.shares), str(t.price), str(t.cost),
                )
                for i, (name, t) in enumerate(trades)
            ])
            arena_repo_dao.insert(conn, "arena_random_values", season_id, [
                (day.isoformat(), json.dumps([str(v) for v in values])) for day, values in booking.random_values.items()
            ])
        return True

    def values(self, season_id: int) -> Dict[str, List[DayValue]]:
        found: Dict[str, List[DayValue]] = {}
        for r in self._rows("arena_daily_values", season_id):
            found.setdefault(r["contestant_id"], []).append(
                DayValue(date.fromisoformat(r["day"]), Decimal(r["value"]), Decimal(r["cash"]))
            )
        return found

    def trades(self, season_id: int) -> Dict[str, List[Trade]]:
        found: Dict[str, List[Trade]] = {}
        for r in self._rows("arena_trades", season_id):
            found.setdefault(r["contestant_id"], []).append(Trade(
                date.fromisoformat(r["day"]), r["symbol"], r["side"], r["reason"],
                Decimal(r["shares"]), Decimal(r["price"]), Decimal(r["cost"]),
            ))
        return found

    def random_values(self, season_id: int) -> Dict[date, List[Decimal]]:
        return {
            date.fromisoformat(r["day"]): [Decimal(v) for v in json.loads(r["values_json"])]
            for r in self._rows("arena_random_values", season_id)
        }
