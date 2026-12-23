"""Currency the statements are reported in, which can differ from the currency the share trades in."""
from typing import Mapping, Optional

# The service also reads this: statements carrying it are fetched again sooner.
CURRENCY_UNCHECKED_WARNING = "Could not confirm the reporting currency; the label shown is the market's own currency."


def resolve_reporting_currency(by_end: Mapping[str, str], default: str) -> tuple[str, list[str]]:
    """Return (currency of the newest period, warnings). `by_end` maps a period's end date to its currency."""
    if not by_end:
        return default, [CURRENCY_UNCHECKED_WARNING]
    current = by_end[max(by_end)]
    others = sorted(end for end, currency in by_end.items() if currency != current)
    if not others:
        return current, []
    listed = ", ".join(f"{end} ({by_end[end]})" for end in others)
    return current, [f"Amounts are in {current}, except the periods ending {listed}."]


def in_same_currency(by_end: Mapping[str, str], end: str, other_end: Optional[str]) -> bool:
    """False only when both currencies are known and differ."""
    first, second = by_end.get(end), by_end.get(other_end or "")
    return first is None or second is None or first == second
