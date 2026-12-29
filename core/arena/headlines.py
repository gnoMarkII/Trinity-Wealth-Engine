"""Which titles of a news feed are worth reading before a stock is chosen."""
from __future__ import annotations

from datetime import date
import re
from typing import FrozenSet, List, Sequence, Tuple

Title = Tuple[date, str]

# Columns that rank, compare or guess, and pages that are no news at all. They repeat what the card says, or an opinion.
_NOT_NEWS = re.compile(
    r"\?|\bvs\.?\b|\bversus\b|\b(?:call|put)\b.*\d|\bstock chart|price, news|stock price forecast|stock forecasts?\b|market cap\b"
    r"|\bstocks\b|\b(?:strong|top|best) (?:buy|pick)|\bbetter (?:buy|dividend)|\bis attracting\b|trending stock|key takeaways|\bmomentum\b"
    r"|\byear run\b|valued\b|\bfair value\b|\bbargain\b|discount\b|looks? (?:cheap|reasonable)|investors? (?:might|should)|what (?:to|you) (?:know|sh)"
    r"|transcript|a (?:month|year) in dividends|premium price|reader rankings|to present at|(?:out|under)performs|\bsector update|featured highlights|only pick|stay ahead|\bwall street support",
    re.IGNORECASE,
)
_LEGAL = re.compile(r"\b(?:joint stock company|the|inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|group|holdings?|n\.?v|s\.?a|class [a-c])\b\.?", re.IGNORECASE)
# Too common in front of a company name to tell one from another
_COMMON = frozenset({
    "american", "bank", "first", "general", "global", "international", "national", "north", "new", "south", "united", "west", "western",
    "white", "applied", "advanced", "companhia", "royal", "southern", "eastern", "northern", "central", "pacific", "texas", "old",
})


def _words(text: str) -> FrozenSet[str]:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3)


def is_about(title: str, symbol: str, name: str) -> bool:
    """A feed also carries news of others. The ticker counts only in capitals; short ones are words."""
    if len(symbol) > 2 and re.search(rf"\b{re.escape(symbol)}\b", title) or f"({symbol})" in title or f":{symbol})" in title:
        return True
    for part in name.split(" - "):  # such as "Long Official Name S.A. - Short"
        words = re.findall(r"[\w&'.-]*\w", _LEGAL.sub(" ", part).replace(",", " "))
        if not words:
            continue
        known_as = " ".join(words[:2]) if words[0].lower() in _COMMON or len(words[0]) < 4 else words[0]
        if re.search(rf"\b{re.escape(known_as)}\b", title, re.IGNORECASE):
            return True
    return False


def worth_reading(titles: Sequence[Title], symbol: str, name: str, most: int) -> List[Title]:
    """The latest ones about the company itself, each story once."""
    chosen: List[Title] = []
    told: List[FrozenSet[str]] = []
    for day, title in sorted(titles, key=lambda t: t[0], reverse=True):
        if len(chosen) == most:
            break
        words = _words(title)
        if _NOT_NEWS.search(title) or not is_about(title, symbol, name):
            continue
        if any(len(words & other) * 2 >= min(len(words), len(other)) for other in told):
            continue
        chosen.append((day, title))
        told.append(words)
    return chosen
