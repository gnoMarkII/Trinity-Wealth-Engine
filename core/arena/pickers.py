"""How the players without AI choose: the shared list, the formulas, the monkey and the random books."""
from __future__ import annotations

from collections import Counter
from decimal import ROUND_DOWN, Decimal
import random
from typing import Iterable, List, Optional, Sequence, Tuple

from core.arena.models import BENCHMARK, Contestant, Pick, Rules, Stock

RECIPES = ("quality", "value", "growth", "dividend")
RECIPE_NAMES = {"quality": "Quality", "value": "Value", "growth": "Growth", "dividend": "ปันผล"}
WEIGHT_STEP = Decimal("0.000001")

MONKEY_REASONS = (
    "กล้วยหล่นทับชื่อนี้พอดี",
    "ปาแล้วโดน ไม่ต้องถามต่อ",
    "ชื่อย่อดูน่าเคี้ยว",
    "ฝันเห็นตัวอักษรนี้เมื่อคืน",
    "ลูกดอกมันเลี้ยวไปเอง",
    "เห็นสีเขียวแล้วนึกถึงใบไม้",
    "เพื่อนลิงข้างต้นไม้บอกมา แต่เพื่อนก็หลับตาปา",
    "ตั้งใจปาตัวข้าง ๆ",
    "เกาหัวสามทีแล้วได้ตัวนี้",
    "เปลือกกล้วยชี้มาทางนี้",
    "ไม่รู้ว่าบริษัททำอะไร แต่ฟังดูดี",
    "งบการเงินคืออะไร กินได้ไหม",
    "ปาพลาดกระดาน เด้งมาโดนตัวนี้",
    "วันนี้อากาศดี เลยเลือกตัวนี้",
    "นักวิเคราะห์คงมีเหตุผลที่ดีกว่านี้",
    "จามตอนปา ถือว่าเป็นลาง",
)


def equal_weight(count: int) -> Decimal:
    return (Decimal(1) / count).quantize(WEIGHT_STEP, ROUND_DOWN)


def build_pool(stocks: Iterable[Stock], rules: Rules) -> List[Stock]:
    """The best of every recipe, once each, in order of symbol."""
    stocks = list(stocks)
    chosen = {}
    for recipe in RECIPES:
        members = sorted((s for s in stocks if recipe in s.member_of), key=lambda s: (s.ranks[recipe], s.symbol))
        chosen.update({s.symbol: s for s in members[: rules.pool_per_recipe]})
    return [chosen[symbol] for symbol in sorted(chosen)]


def _within_sectors(ordered: Iterable[Stock], rules: Rules) -> List[Stock]:
    """The first stocks that leave no sector with more than its share."""
    chosen: List[Stock] = []
    taken: Counter[str] = Counter()
    for stock in ordered:
        if len(chosen) == rules.picks:
            break
        if taken[stock.sector] < rules.per_sector:
            chosen.append(stock)
            taken[stock.sector] += 1
    return chosen


def formula_picks(pool: Sequence[Stock], recipe: str, rules: Rules) -> Tuple[Pick, ...]:
    members = sorted((s for s in pool if recipe in s.member_of), key=lambda s: (s.ranks[recipe], s.symbol))
    # The weight does not grow when fewer qualify: the rest stays in cash.
    weight = equal_weight(rules.picks)
    return tuple(
        Pick(s.symbol, weight, f"อันดับ {s.ranks[recipe]} ของสูตร {RECIPE_NAMES[recipe]}")
        for s in _within_sectors(members, rules)
    )


def _draw(stocks: Sequence[Stock], rng: random.Random, rules: Rules) -> List[Stock]:
    shuffled = sorted(stocks, key=lambda s: s.symbol)
    rng.shuffle(shuffled)
    return _within_sectors(shuffled, rules)


def monkey_picks(stocks: Sequence[Stock], seed: int, rules: Rules) -> Tuple[Pick, ...]:
    rng = random.Random(seed)
    chosen = _draw(stocks, rng, rules)
    reasons = rng.sample(MONKEY_REASONS, min(len(chosen), len(MONKEY_REASONS)))
    weight = equal_weight(rules.picks)
    return tuple(Pick(s.symbol, weight, reasons[i % len(reasons)]) for i, s in enumerate(chosen))


def monkey_guess(players: Sequence[str], seed: int) -> Tuple[str, Optional[str]]:
    """Who wins the round and who does worse than the monkey, or nobody. It may well bet on itself."""
    rng = random.Random(seed)
    return rng.choice(players), rng.choice([None, *(p for p in players if p != "monkey")])


def random_books(pool: Sequence[Stock], seed: int, rules: Rules) -> List[Tuple[str, ...]]:
    rng = random.Random(seed)
    return [tuple(s.symbol for s in _draw(pool, rng, rules)) for _ in range(rules.random_books)]


def book_picks(symbols: Sequence[str], rules: Rules) -> Tuple[Pick, ...]:
    weight = equal_weight(rules.picks)
    return tuple(Pick(symbol, weight) for symbol in symbols)


def choose(contestant: Contestant, stocks: Sequence[Stock], pool: Sequence[Stock], seed: int, rules: Rules) -> Tuple[Pick, ...]:
    if contestant.kind == "formula":
        return formula_picks(pool, contestant.recipe or "", rules)
    if contestant.kind == "monkey":
        return monkey_picks(stocks, seed, rules)
    if not contestant.is_benchmark:
        raise ValueError(f"{contestant.id} does not choose by a formula")
    if contestant.id == "spy":
        return (Pick(BENCHMARK, Decimal(1)),)
    weight = equal_weight(len(pool))
    return tuple(Pick(s.symbol, weight) for s in pool)
