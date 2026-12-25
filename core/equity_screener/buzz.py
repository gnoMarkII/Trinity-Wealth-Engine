"""Which stocks people talk about most, from counts of posts. It says nothing about whether a stock is good."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

LIST_SIZE = 50
RISING_MENTIONS = 10
RISING_RATIO = 2
DOUBTFUL_MENTIONS = 5  # rarer ones are not worth a line

# Tickers that posts also use as a word or as trading slang, so their counts are mostly about something else.
_ALSO_WORDS = frozenset(
    """
    AGI ALL ALLY AM AN ANY API ARE ASIC ATH ATM ATR BE BIG BIT BY CAN CASH CC CEO CFO CIA COO CPI CUZ DD DM DTE EDIT EOD EPS ES ET EU EV
    EVER FAST FIG FOR FUN GAIN GDP GO GOAT GOOD GPS HAS HE HOLD HOPE HR IG IP IPO IQ IRS IT ITM IV JUST KEY LIFE LINK LOAN LOT
    LOVE LOW MA MAIN MAN MOVE MTG NET NEW NEXT NICE NOW ODD OI ON ONE OPEN OR OTM OUT PAY PC PE PLAY PM POST PR PT PUMP RE REAL RH RR RSI
    RUN SAFE SEE SMA SO SOC SOLO TA TD TELL TRUE TV TWO UK UP USA USD VERY VS WAY WELL WTI WTF YOLO YOU
    """.split()
)


@dataclass(frozen=True)
class Mentions:
    symbol: str
    count: int
    day_before: Optional[int]  # None when it was not on the source's list


@dataclass(frozen=True)
class ListedNow:
    name: str
    is_stock: bool
    price: Optional[Decimal] = None
    change_pct: Optional[Decimal] = None


@dataclass(frozen=True)
class TalkedAbout:
    symbol: str
    name: str
    mentions: int
    day_before: Optional[int]
    price: Optional[Decimal]
    change_pct: Optional[Decimal]
    is_trending: bool

    @property
    def is_rising(self) -> bool:
        return self.mentions >= RISING_MENTIONS and self.mentions >= RISING_RATIO * (self.day_before or 0)


def rank_buzz(
    mentions: Sequence[Mentions], listed: Mapping[str, ListedNow], trending: Collection[str]
) -> Tuple[List[TalkedAbout], List[TalkedAbout]]:
    """(most talked-about stocks, stocks whose ticker is also a word). Funds and unknown tickers are left out.

    A ticker that is also a word is believed when Yahoo's visitors look the stock up too.
    """
    companies: Dict[str, TalkedAbout] = {}
    for m in sorted(mentions, key=lambda m: (-m.count, m.symbol)):
        quote = listed.get(m.symbol)
        if quote is None or not quote.is_stock:
            continue
        key = quote.name.strip().casefold()
        first = companies.get(key)
        if first is None:
            companies[key] = TalkedAbout(
                m.symbol, quote.name, m.count, m.day_before, quote.price, quote.change_pct, m.symbol in trending
            )
            continue
        # Another share class of the same company.
        known = [d for d in (first.day_before, m.day_before) if d is not None]
        companies[key] = replace(
            first,
            mentions=first.mentions + m.count,
            day_before=sum(known) if known else None,
            is_trending=first.is_trending or m.symbol in trending,
        )
    ranked = sorted(companies.values(), key=lambda t: (-t.mentions, t.symbol))
    doubtful = [t for t in ranked if t.symbol in _ALSO_WORDS and not t.is_trending]
    kept = [t for t in ranked if t not in doubtful][:LIST_SIZE]
    return kept, [t for t in doubtful if t.mentions >= DOUBTFUL_MENTIONS]
