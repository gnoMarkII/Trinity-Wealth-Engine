"""The house formula: sound, fairly priced companies with a rising dividend, held until they stop being that."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace
from decimal import ROUND_DOWN, Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.arena.models import Pick, Rules, Stock
from core.arena.pickers import WEIGHT_STEP, equal_weight
from core.arena.rules import cut_to_limits

# Marks of the screener that make the profit doubtful
ODD_PROFIT = frozenset({
    "losing_money", "peak_earnings", "falling_earnings", "non_operating_gain", "size_changed", "pe_differs_from_accounts",
})


@dataclass(frozen=True)
class Facts:
    """What the formula looks at. None means not known, which is no reason to buy and none to sell."""

    quality: Optional[Decimal]  # percentile within the sector
    value: Optional[Decimal]
    dividend_yield: Optional[Decimal]
    dividend_years: Optional[Decimal]  # in a row in which it grew
    net_income: Optional[Decimal]
    odd_profit: Tuple[str, ...]  # why the profit is doubtful, in the words of the page

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: str(v) if isinstance(v := getattr(self, f.name), Decimal) else v for f in fields(self)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Facts":
        numbers = {name: None if v is None else Decimal(v) for name, v in raw.items() if name != "odd_profit"}
        return cls(**numbers, odd_profit=tuple(raw["odd_profit"]))


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    value: Optional[Decimal] = None  # None when not known, or when the check is not about a number
    limit: Optional[int] = None


def buy_checks(facts: Facts, rules: Rules) -> Tuple[Check, ...]:
    """Every bar a stock has to pass to be bought."""
    return (
        *(
            Check(name, value is not None and value >= limit, value, limit) for name, value, limit in (
                ("quality", facts.quality, rules.buy_quality),
                ("value", facts.value, rules.buy_value),
                ("dividend_years", facts.dividend_years, rules.buy_dividend_years),
            )
        ),
        Check("pays_dividend", facts.dividend_yield is not None and facts.dividend_yield > 0, facts.dividend_yield),
        Check("makes_profit", facts.net_income is not None and facts.net_income > 0, facts.net_income),
        Check("sound_profit", not facts.odd_profit),
    )


def may_buy(facts: Optional[Facts], rules: Rules) -> bool:
    return facts is not None and all(check.passed for check in buy_checks(facts, rules))


def why_sell(facts: Optional[Facts], rules: Rules) -> List[str]:
    """Every rule for keeping a stock that this one is known to break; empty when it may stay."""
    if facts is None:
        return []
    found = [
        f"{name} เหลือ {value:f} ต่ำกว่า {limit}"
        for name, value, limit in (("Quality", facts.quality, rules.keep_quality), ("Value", facts.value, rules.keep_value))
        if value is not None and value < limit
    ]
    if facts.dividend_yield is not None and facts.dividend_yield <= 0:
        found.append("ไม่จ่ายปันผลแล้ว")
    elif facts.dividend_years is not None and facts.dividend_years <= 0:
        found.append("ปันผลหยุดโต")
    if facts.net_income is not None and facts.net_income <= 0:
        found.append("ขาดทุน")
    if marks := [mark for mark in facts.odd_profit if mark not in found]:
        found.append(f"งบมีป้ายเตือน: {', '.join(marks)}")
    return found


def our_picks(
    pool: Sequence[Stock],
    facts: Mapping[str, Facts],
    held: Mapping[str, Decimal],
    sectors: Mapping[str, str],
    rules: Rules,
    *,
    refill: bool = False,
) -> Tuple[Pick, ...]:
    """What is held and still sound stays as it is; free places go to the best that qualify.

    `refill` is for the round after the drawdown rule sold part of the portfolio: what stays is bought back up.
    """
    buyable = {s.symbol for s in pool}
    kept = [symbol for symbol in sorted(held) if not why_sell(facts.get(symbol), rules)]
    refilled = [symbol for symbol in kept if refill and symbol in buyable]
    picks = [_kept(symbol, held[symbol], facts.get(symbol), rules) for symbol in kept if symbol not in refilled]

    taken = Counter(sectors.get(symbol, "") for symbol in kept)
    new: List[str] = []
    qualified = [s for s in pool if s.symbol not in held and may_buy(facts.get(s.symbol), rules)]
    for stock in sorted(qualified, key=lambda s: (-_score(facts[s.symbol]), s.symbol)):
        if len(kept) + len(new) >= rules.picks:
            break
        if taken[stock.sector] < rules.per_sector:
            new.append(stock.symbol)
            taken[stock.sector] += 1

    if bought := refilled + new:
        # The weight does not grow when fewer qualify: the rest stays in cash.
        free = max(Decimal(0), 1 - sum((p.weight for p in picks), Decimal(0)))
        weight = min(equal_weight(rules.picks), (free / len(bought)).quantize(WEIGHT_STEP, ROUND_DOWN))
        if weight:
            picks += [
                Pick(symbol, weight, f"{'ถือต่อ' if symbol in held else 'ผ่านเกณฑ์'}: {_words(facts.get(symbol))}") for symbol in bought
            ]
        else:
            picks += [_kept(symbol, held[symbol], facts.get(symbol), rules) for symbol in refilled]
    limited = cut_to_limits(picks, sectors, buyable, rules, held)
    return tuple(replace(p, untouched=p.untouched and p.weight == held[p.symbol]) for p in limited)


def _kept(symbol: str, weight: Decimal, facts: Optional[Facts], rules: Rules) -> Pick:
    if weight > rules.max_weight:
        return Pick(symbol, rules.max_weight, f"ลดเหลือ {rules.max_weight * 100:.0f}% ตามเพดานต่อหุ้น: {_words(facts)}", hold=True)
    return Pick(symbol, weight, f"ถือต่อ: {_words(facts)}", hold=True, untouched=True)


def _score(facts: Facts) -> Decimal:
    return (facts.quality or Decimal(0)) + (facts.value or Decimal(0))


def _words(facts: Optional[Facts]) -> str:
    if facts is None:
        return "รอบนี้ไม่มีข้อมูลใหม่"

    def shown(value: Optional[Decimal]) -> str:
        return "ไม่มีข้อมูล" if value is None else f"{value.to_integral_value(ROUND_DOWN)}"

    return f"Quality {shown(facts.quality)} · Value {shown(facts.value)} · ปันผลโตต่อเนื่อง {shown(facts.dividend_years)} ปี"
