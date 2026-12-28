"""What the page shows about events and about the past week. Every figure comes from booked days."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from application.arena.books import SeasonBooks
from application.arena.ports import Announcement, EventBatch
from core.arena.events import EARNINGS, MARKET, WORLD, Happening
from core.arena.models import BENCHMARK, Session, Stock
from core.arena.review import grown
from core.arena.rules import fill_day, next_session, sessions_between

HUNDRED = Decimal(100)
STORM_FOR = 3  # sessions after a market event
HEADLINE_FOR = 5


def headline(h: Happening) -> str:
    if h.kind == WORLD:
        return h.title
    if h.kind == MARKET:
        move, vix = h.facts.get("index_move_pct"), h.facts.get("vix_close")
        parts = [f"S&P 500 {move:+.1f}%" if move is not None else "", f"VIX {vix:.0f}" if vix is not None else ""]
        return "ตลาดแกว่งแรง " + " ".join(filter(None, parts))
    if h.kind == EARNINGS:
        return f"{h.symbol} ประกาศงบ"
    return f"{h.symbol} {h.facts['move_pct']:+.1f}% ในวันเดียว"


def _after(symbol: str, sessions: Sequence[Session], since: date, count: int) -> Optional[Decimal]:
    """Percent from the first open after the event to the close `count` sessions on. None while it is too early."""
    days = [s for s in sessions if s.day >= since][:count]
    if len(days) < count or any(symbol not in s.bars for s in days):
        return None
    return grown(symbol, days)


def event_rows(
    books: SeasonBooks, events: Sequence[EventBatch], stocks: Mapping[str, Stock], only: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Newest first, with the answers of everybody or of one contestant."""
    names = {c.id: c.name for c in books.contestants}
    order = list(names)

    def called(symbol: str) -> str:
        return stocks[symbol].name if symbol in stocks else symbol

    shown = []
    for e in reversed(events):
        since = fill_day(e.found_at)
        answers = sorted((a for a in books.answers if a.event_number == e.number and only in (None, a.contestant_id)), key=lambda a: order.index(a.contestant_id))
        shown.append({
            "number": e.number,
            "round_number": e.round_number,
            "found_at": e.found_at,
            "wide": e.is_wide,
            "missed": e.missed,
            **books.lacking_at(e),
            "happenings": [
                {
                    "kind": h.kind, "day": h.day, "headline": headline(h), "symbol": h.symbol,
                    "name": called(h.symbol) if h.symbol else None, "facts": h.facts, "detail": h.detail, "link": h.link or None,
                    "after_pct": _after(h.symbol or BENCHMARK, books.sessions, since, books.season.rules.reveal_after),
                }
                for h in e.happenings
            ],
            "answers": [
                {
                    "id": a.contestant_id, "name": names[a.contestant_id], "status": a.status, "why": a.why, "fill_on": a.fill_on,
                    "filled": a.fill_on is not None and bool(books.sessions) and a.fill_on <= books.sessions[-1].day,
                    "worth_pts": books.worth_of(a),
                    "changes": [
                        {
                            "symbol": c.symbol, "name": called(c.symbol), "from_pct": c.from_weight * 100, "to_pct": c.to_weight * 100,
                            "why": c.reason, "cites": a.cites.get(c.symbol, []),
                        }
                        for c in a.changes
                    ],
                }
                for a in answers if a.status != "unconcerned"
            ],
        })
    return shown


def events_view(
    books: SeasonBooks, events: Sequence[EventBatch], announcements: Sequence[Announcement], stocks: Mapping[str, Stock]
) -> Dict[str, Any]:
    heard = {h.number for e in events for h in e.happenings if h.kind == WORLD}
    opened = books.rounds[-1].submitted_at if books.rounds else None
    return {
        "can_announce": books.season.status == "active" and opened is not None,
        "reveal_after": books.season.rules.reveal_after,
        "events": event_rows(books, events, stocks),
        "waiting": [
            {"title": a.title, "made_at": a.made_at, "too_late": opened is not None and a.made_at < opened}
            for a in announcements if a.number not in heard
        ],
        "week": last_week(books),
    }


def weather(books: SeasonBooks, events: Sequence[EventBatch]) -> Dict[str, Any]:
    """What the city shows: a storm after a market event, and the latest headline."""
    if not books.sessions:
        return {"storm": False, "headline": None}
    now = books.sessions[-1].day
    recent = [h for e in events if not e.missed for h in e.happenings if sessions_between(h.day, now) <= HEADLINE_FOR]
    loud = sorted(recent, key=lambda h: (h.is_wide, h.day))
    return {
        "storm": any(h.kind == MARKET and sessions_between(h.day, now) <= STORM_FOR for h in recent),
        "headline": headline(loud[-1]) if loud else None,
    }


def _week_of(day: date) -> Tuple[int, int]:
    year, week, _ = day.isocalendar()
    return year, week


def last_week(books: SeasonBooks) -> Optional[Dict[str, Any]]:
    """The latest week whose sessions are all booked."""
    days = [s.day for s in books.sessions]
    if not days:
        return None
    last = days[-1]
    if _week_of(next_session(last)) == _week_of(last):  # still running
        monday = last - timedelta(days=last.weekday())
        days = [d for d in days if d < monday]
        if not days:
            return None
        last = days[-1]
    inside = [d for d in days if _week_of(d) == _week_of(last)]
    before = [s for s in books.sessions if s.day < inside[0]]
    until = [s for s in books.sessions if s.day <= last]
    gains: Dict[str, Decimal] = {}
    parts: List[Tuple[Decimal, str, str]] = []
    for c in books.contestants:
        start, end = books.work_out(c.id, before), books.work_out(c.id, until)
        worth = start.days[-1].value if start.days else books.season.rules.start_cash
        gains[c.id] = (end.days[-1].value / worth - 1) * HUNDRED
        if c.is_benchmark:
            continue
        made: Dict[str, Decimal] = {h.symbol: -h.shares * h.price for h in start.holdings}
        for t in end.trades:
            if t.day >= inside[0]:
                made[t.symbol] = made.get(t.symbol, Decimal(0)) + t.shares * t.price * (1 if t.side == "sell" else -1)
        for h in end.holdings:
            made[h.symbol] = made.get(h.symbol, Decimal(0)) + h.shares * h.price
        parts += [(points / worth * HUNDRED, c.id, symbol) for symbol, points in made.items()]
    names = {c.id: c.name for c in books.contestants if not c.is_benchmark}
    ranked = sorted(names, key=lambda n: gains[n], reverse=True)
    lines = [
        f"{names[ranked[0]]} นำสัปดาห์นี้ {gains[ranked[0]]:+.1f}% ส่วน {names[ranked[-1]]} อยู่ท้าย {gains[ranked[-1]]:+.1f}%",
        f"S&P 500 {gains['spy']:+.1f}% มีผู้แข่งชนะ {sum(gains[n] > gains['spy'] for n in names)} จาก {len(names)} ราย",
    ]
    if parts and (best := max(parts))[0] > 0:
        lines.append(f"หุ้นพระเอก {best[2]} ช่วย {names[best[1]]} {best[0]:+.2f} จุด")
    if parts and (worst := min(parts))[0] < 0:
        lines.append(f"หุ้นผู้ร้าย {worst[2]} ถ่วง {names[worst[1]]} {worst[0]:+.2f} จุด")
    return {"first_day": inside[0], "last_day": last, "lines": lines}
