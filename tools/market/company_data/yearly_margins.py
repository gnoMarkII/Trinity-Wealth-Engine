"""The operating margin that a company with a deep cycle goes back to, from as many years as there are."""
from __future__ import annotations

from decimal import Decimal
import logging
from typing import List, Optional, Sequence

from core.company_data.models import Part
from core.equity_analytics.cycle import is_high, margin_after_the_peak
from tools.market.company_data.bootstrap import get_company_data

log = logging.getLogger(__name__)


def cycle_margin(symbol: str, known: Sequence[Decimal], now: Decimal, market: str) -> Optional[Decimal]:
    """`known` are the usual source's three or four years, oldest first. The older ones are asked for only where today
    is far above those; when the SEC has none or does not answer, the known ones have to do."""
    if not is_high(known, now):
        return None
    years: List[Decimal] = []
    if market == "US":
        try:
            years = [Decimal(margin) for margin in get_company_data().get(symbol, Part.YEARS).content["margins_pct"]]
        except Exception as exc:
            log.warning("[CYCLE] | %s | only %d years known: %s", symbol, len(known), type(exc).__name__)
    return margin_after_the_peak(years if len(years) > len(known) else known, now)
