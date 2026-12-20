"""Cash-earnings normalisation: put operating earnings and free cash flow on one basis before
they reach the DCF.

Architecture Layer: core/equity_analytics (pure domain).
Strict Pure Python — no numpy, pandas, pydantic, sqlite3, or API imports.

Two mismatches distort a DCF built on reported EBIT and reported FCF:

* Acquired-intangible amortisation is a non-cash charge inside EBIT that no capex replaces,
  so a serial acquirer's EBIT understates its operating earnings. EBITA adds it back.
* Stock-based compensation is expensed in EBIT but added back in operating cash flow, so
  reported FCF sits above the earnings it is compared with. Treating SBC as the expense it is,
  FCF after SBC is the like-for-like figure.

Invested capital for organic growth excludes goodwill and acquired intangibles: they are the
price of past acquisitions, not capital that new growth has to earn on.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Optional

_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")
_Q4 = Decimal("0.0001")

MAX_REINVESTMENT_RATE = Decimal("0.90")


def amortization_addback_pct(
    amortization: Optional[Decimal], revenue: Optional[Decimal], goodwill: Optional[Decimal],
) -> Optional[Decimal]:
    """Acquired-intangible amortisation as % of revenue (EBITA margin = EBIT margin + this).

    Data feeds file other amortisation under the same line (Netflix content amortisation, a
    recurring operating cost). Amortisation of acquired intangibles comes with acquisitions, which
    leave goodwill: without goodwill at least one year's amortisation, no add-back is made.
    """
    if amortization is None or revenue is None or revenue <= 0 or amortization < 0:
        return None
    if goodwill is None or goodwill < amortization:
        return None
    return (amortization / revenue * _HUNDRED).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def fcf_after_sbc(fcf: Optional[Decimal], sbc: Optional[Decimal]) -> Optional[Decimal]:
    """Reported FCF minus stock compensation; None when FCF is missing (SBC missing counts as 0)."""
    if fcf is None:
        return None
    return fcf - (abs(sbc) if sbc is not None else _ZERO)


def actual_reinvestment_rate(nopat: Optional[Decimal], fcf_after_sbc_value: Optional[Decimal]) -> Optional[Decimal]:
    """Share of NOPAT the business reinvested: 1 - FCF / NOPAT, bounded to [0, MAX_REINVESTMENT_RATE].

    None when NOPAT is not positive (the rate is undefined) or FCF is missing.
    """
    if nopat is None or fcf_after_sbc_value is None or nopat <= 0:
        return None
    rate = _ONE - (fcf_after_sbc_value / nopat)
    return max(_ZERO, min(MAX_REINVESTMENT_RATE, rate)).quantize(_Q4, rounding=ROUND_HALF_UP)


def operating_invested_capital(
    total_debt: Optional[Decimal],
    equity: Optional[Decimal],
    cash: Optional[Decimal],
    goodwill: Optional[Decimal] = None,
    acquired_intangibles: Optional[Decimal] = None,
) -> Optional[Decimal]:
    """Debt + equity - cash - goodwill - acquired intangibles; None when not positive or incomplete."""
    if total_debt is None or equity is None or cash is None:
        return None
    capital = total_debt + equity - cash
    capital -= goodwill if (goodwill is not None and goodwill > 0) else _ZERO
    capital -= acquired_intangibles if (acquired_intangibles is not None and acquired_intangibles > 0) else _ZERO
    return capital if capital > 0 else None


def blend_reinvestment_rate(anchor_rate: Decimal, fundamental_rate: Decimal, year: int, years: int = 5) -> Decimal:
    """Explicit-year reinvestment rate: the observed rate in year 1, moving in a straight line to the
    fundamental g / ROIC rate by the final explicit year."""
    if years < 2 or year >= years:
        return fundamental_rate
    weight = Decimal(max(0, year - 1)) / Decimal(years - 1)
    return (anchor_rate + (fundamental_rate - anchor_rate) * weight).quantize(_Q4, rounding=ROUND_HALF_UP)
