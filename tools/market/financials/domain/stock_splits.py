"""Restating per-share figures that were filed before a stock split."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Iterable, Optional

from tools.market.financials.domain.models import FinancialCellDTO

SPLITS_UNCHECKED_WARNING = "Stock splits could not be checked: EPS from before a split may not be adjusted."

_PER_SHARE_KEYS = ("eps_basic", "eps_diluted")


@dataclass(frozen=True)
class StockSplit:
    """New shares per old share, from the first day the stock trades on the new basis."""

    effective: date
    ratio: Fraction

    @property
    def label(self) -> str:
        return f"{self.ratio.numerator}-for-{self.ratio.denominator} split on {self.effective.isoformat()}"


def parse_split(effective: date, ratio: float) -> Optional[StockSplit]:
    """Return the split, or None for a spin-off.

    Price feeds list spin-offs as odd ratios such as 1.253; companies do not restate EPS by those.
    """
    if not ratio > 0:
        return None
    size = ratio if ratio > 1 else 1 / ratio
    simple = Fraction(size).limit_denominator(4)
    if simple < Fraction(5, 4) or abs(float(simple) - size) > 1e-4:
        return None
    return StockSplit(effective, simple if ratio > 1 else 1 / simple)


def restate_per_share(
    items: dict[str, FinancialCellDTO], filed: Optional[date], splits: Iterable[StockSplit]
) -> None:
    """Divide EPS by every split that came after it was filed; later filings are already restated."""
    later = [split for split in splits if filed is not None and split.effective > filed]
    if not later:
        return
    ratio = Fraction(1)
    for split in later:
        ratio *= split.ratio
    for key in _PER_SHARE_KEYS:
        cell = items.get(key)
        if cell is None or cell.value is None:
            continue
        restated = Decimal(str(cell.value)) * ratio.denominator / ratio.numerator
        items[key] = cell.model_copy(update={
            "value": float(restated.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)),
            "source_type": "derived",
            "derivation": f"Filed as {cell.value}, restated for the {', '.join(s.label for s in later)}",
            "is_derived": True,
        })
