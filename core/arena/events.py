"""What counts as an event during the month, and how far an answer to one may go."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal
import random
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from core.arena.models import Bar, Change, Rules
from core.arena.rules import WEIGHT_STEP, next_session, sessions_between

ZERO = Decimal(0)
ONE = Decimal(1)
LEAST_HISTORY = Decimal("0.75")  # of the usual days; a stock with less has no normal move yet
SAME_REPORT = timedelta(days=45)  # sources move the date of a report afterwards; the next one is a quarter away

EARNINGS, MOVE, MARKET, WORLD = "earnings", "move", "market", "world"


@dataclass(frozen=True)
class Happening:
    kind: str  # earnings, move, market or world
    day: date  # the session, or the day it was announced
    symbol: Optional[str] = None  # none for the market and the world
    facts: Mapping[str, Decimal] = field(default_factory=dict)
    title: str = ""  # these three only for what the user announced
    detail: str = ""
    link: str = ""
    number: Optional[int] = None

    @property
    def is_wide(self) -> bool:
        return self.symbol is None


# --- finding them --------------------------------------------------------------------------------


def _returns(bars: Mapping[date, Bar]) -> Dict[date, Decimal]:
    """What a holder gained each session. Prices are as traded, so splits and dividends are put back."""
    days = sorted(bars)
    return {
        day: (bars[day].close + bars[day].dividend) * bars[day].split / bars[before].close - 1
        for before, day in zip(days, days[1:])
        if next_session(before) == day  # a gap in the prices is no move of one day
    }


def unusual_move(symbol: str, stock: Mapping[date, Bar], index: Mapping[date, Bar], day: date, rules: Rules) -> Optional[Happening]:
    """A session in which the stock left the index by several times its normal distance."""
    ours, theirs = _returns(stock), _returns(index)
    if day not in ours or day not in theirs:
        return None
    before = [ours[d] - theirs[d] for d in sorted(ours.keys() & theirs.keys()) if d < day][-rules.usual_days :]
    if len(before) < rules.usual_days * LEAST_HISTORY:
        return None
    mean = sum(before, ZERO) / len(before)
    normal = (sum(((x - mean) ** 2 for x in before), ZERO) / (len(before) - 1)).sqrt()
    away = ours[day] - theirs[day]
    if not normal or abs(away) <= rules.unusual_move * normal:
        return None
    return Happening(MOVE, day, symbol, {
        "move_pct": ours[day] * 100, "move_vs_index_pts": away * 100,
        "normal_move_pts": normal * 100, "times_normal": abs(away) / normal,
    })


def market_event(
    index: Mapping[date, Bar], vix: Mapping[date, Bar], day: date, latest: Optional[date], rules: Rules
) -> Optional[Happening]:
    """`latest` is the day of the last one; the same storm is not announced twice."""
    if latest is not None and sessions_between(latest, day) < rules.market_quiet:
        return None
    facts: Dict[str, Decimal] = {}
    found = False
    if (move := _returns(index).get(day)) is not None:
        facts["index_move_pct"] = move * 100
        found = abs(move) > rules.market_move
    earlier = [d for d in vix if d < day]
    if day in vix and earlier:
        old, new = vix[max(earlier)].close, vix[day].close
        facts.update(vix_close=new, vix_before=old)
        found = found or old < rules.vix_level <= new
    return Happening(MARKET, day, None, facts) if found else None


def is_known(new: Happening, known: Sequence[Happening]) -> bool:
    """Whether the same news was an event before. A report and the jump it causes are one piece of news."""
    for old in known:
        if old.symbol != new.symbol or new.kind in (MARKET, WORLD):
            if (old.kind, old.day, old.number) == (new.kind, new.day, new.number) and old.symbol == new.symbol:
                return True
            continue
        if old.kind == new.kind == MOVE:
            same = old.day == new.day
        elif old.kind == new.kind == EARNINGS:
            same = abs(old.day - new.day) < SAME_REPORT
        else:
            report, move = (old, new) if old.kind == EARNINGS else (new, old)
            same = report.day <= move.day <= next_session(report.day)
        if same:
            return True
    return False


# --- answering them ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Standing:
    """One portfolio when an event reaches it, orders that wait for their price included."""

    weights: Mapping[str, Decimal]
    stopped: bool = False  # the drawdown rule fired this round: no larger share of stocks
    sold_out: bool = False  # its second step: nothing may be bought at all

    @property
    def cash(self) -> Decimal:
        return max(ZERO, ONE - sum(self.weights.values(), ZERO))


def after(weights: Mapping[str, Decimal], changes: Sequence[Change]) -> Dict[str, Decimal]:
    found = {**weights, **{c.symbol: c.to_weight for c in changes}}
    return {symbol: weight for symbol, weight in found.items() if weight}


def _bought(changes: Sequence[Change]) -> Decimal:
    return sum((max(ZERO, c.to_weight - c.from_weight) for c in changes), ZERO)


def _sold(changes: Sequence[Change]) -> Decimal:
    return sum((max(ZERO, c.from_weight - c.to_weight) for c in changes), ZERO)


def turnover(changes: Sequence[Change]) -> Decimal:
    """The larger side, so that swapping 10% counts as 10%."""
    return max(_bought(changes), _sold(changes))


def _can_spend(changes: Sequence[Change], now: Standing, rules: Rules) -> Decimal:
    """Share of the portfolio that may be bought, after costs."""
    if now.sold_out:
        return ZERO
    proceeds = _sold(changes) * (ONE - rules.cost_rate)
    return (proceeds if now.stopped else now.cash + proceeds) / (ONE + rules.cost_rate)


def _pct(weight: Decimal) -> str:
    return f"{(weight * 100).quantize(Decimal('0.01'), ROUND_DOWN).normalize():f}%"


def broken_rules(
    changes: Sequence[Change], now: Standing, sectors: Mapping[str, str], allowed: Collection[str],
    buyable: Collection[str], left: Decimal, rules: Rules,
) -> List[str]:
    """Empty when the changes may be traded. `left` is the turnover still free."""
    found = []
    symbols = [c.symbol for c in changes]
    if twice := sorted({s for s in symbols if symbols.count(s) > 1}):
        found.append(f"same stock twice: {', '.join(twice)}")
    new = after(now.weights, changes)
    by_sector: Dict[str, Decimal] = defaultdict(Decimal)
    for symbol, weight in new.items():
        by_sector[sectors.get(symbol, "")] += weight
    for c in changes:
        if c.symbol not in allowed:
            found.append(f"{c.symbol}: not one of the stocks you may change")
        elif c.to_weight < 0:
            found.append(f"{c.symbol}: weight below zero")
        elif c.to_weight == c.from_weight:
            found.append(f"{c.symbol}: {_pct(c.to_weight)} is what you hold, leave it out")
        elif c.to_weight > c.from_weight:
            sector = sectors.get(c.symbol, "")
            if c.symbol not in buyable:
                found.append(f"{c.symbol}: may only be reduced")
            if c.to_weight > rules.max_weight:
                found.append(f"{c.symbol}: {_pct(c.to_weight)}, limit of one stock {_pct(rules.max_weight)}")
            if by_sector[sector] > rules.max_sector:
                found.append(f"{c.symbol}: {sector} would be {_pct(by_sector[sector])}, limit {_pct(rules.max_sector)}")
    if len(new) > max(rules.max_picks, len(now.weights)):
        found.append(f"{len(new)} stocks, at most {rules.max_picks}")
    if turnover(changes) > left:
        found.append(f"changes add up to {_pct(turnover(changes))}, at most {_pct(left)}")
    if _bought(changes) > (free := _can_spend(changes, now, rules)):
        found.append(f"buys {_pct(_bought(changes))} but only {_pct(free)} is free, sales in this answer included")
    return found


def shrunk(changes: Sequence[Change], now: Standing, sectors: Mapping[str, str], left: Decimal, rules: Rules) -> List[Change]:
    """The same changes made smaller until they fit. Nothing else in the portfolio is touched."""
    def scaled(c: Change, part: Decimal) -> Change:
        step = ((c.to_weight - c.from_weight) * part).quantize(WEIGHT_STEP, ROUND_DOWN)
        return replace(c, to_weight=c.from_weight + step)

    fit = [
        replace(c, to_weight=max(c.from_weight, min(c.to_weight, rules.max_weight))) if c.to_weight > c.from_weight else c
        for c in changes
    ]
    if (sold := _sold(fit)) > left:
        fit = [scaled(c, left / sold) if c.to_weight < c.from_weight else c for c in fit]
    for sector in {sectors.get(c.symbol, "") for c in fit}:
        inside = [c for c in fit if sectors.get(c.symbol, "") == sector and c.to_weight > c.from_weight]
        total = sum((w for s, w in after(now.weights, fit).items() if sectors.get(s, "") == sector), ZERO)
        if inside and total > rules.max_sector:
            part = max(ZERO, ONE - (total - rules.max_sector) / _bought(inside))
            fit = [scaled(c, part) if c in inside else c for c in fit]
    most = min(left, _can_spend(fit, now, rules))
    if (bought := _bought(fit)) > most:
        fit = [scaled(c, most / bought) if c.to_weight > c.from_weight else c for c in fit]
    return [c for c in fit if c.to_weight != c.from_weight]


# --- the monkey ----------------------------------------------------------------------------------

MONKEY_SELLS = ("ปาลูกดอกใส่แล้วหลุดมือ", "เบื่อชื่อนี้แล้ว", "กล้วยหมด เลยขาย", "ตกใจเสียงประกาศ")
MONKEY_BUYS = ("เห็นคนวิ่ง เลยวิ่งตาม", "ชื่อนี้ยังไม่เคยปาโดน", "ลูกดอกปักซ้ำที่เดิม", "ฟังไม่รู้เรื่อง แต่ชอบ")
MONKEY_KEEPS = ("กำลังหลับ", "กินกล้วยอยู่ ไม่ว่าง", "อ่านข่าวไม่ออก", "ไม่รู้ว่าเกิดอะไรขึ้น")


def monkey_answer(
    symbols: Sequence[str], wide: bool, now: Standing, sectors: Mapping[str, str], left: Decimal, seed: int, rules: Rules
) -> Tuple[List[Change], str]:
    """Keep, sell or buy more of each stock; for the market and the world keep or swap one. Never thinks."""
    rng = random.Random(seed)
    changes: List[Change] = []
    if wide:
        if rng.random() < 0.5 and now.weights:
            out = rng.choice(sorted(now.weights))
            kept = [sectors.get(s, "") for s in now.weights if s != out]
            choices = [s for s in sorted(sectors) if s not in now.weights and kept.count(sectors[s]) < rules.per_sector]
            size = min(now.weights[out], rules.max_weight)
            changes.append(Change(out, now.weights[out], ZERO, rng.choice(MONKEY_SELLS)))
            if choices:
                changes.append(Change(rng.choice(choices), ZERO, size, rng.choice(MONKEY_BUYS)))
    else:
        for symbol in symbols:
            weight = now.weights[symbol]
            what = rng.choice(("keep", "sell", "buy"))
            if what == "sell":
                changes.append(Change(symbol, weight, ZERO, rng.choice(MONKEY_SELLS)))
            elif what == "buy" and weight < rules.max_weight:
                changes.append(Change(symbol, weight, rules.max_weight, rng.choice(MONKEY_BUYS)))
    return shrunk(changes, now, sectors, left, rules), rng.choice(MONKEY_KEEPS)
