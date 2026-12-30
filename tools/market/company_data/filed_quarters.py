"""The last four quarters from the SEC, where Yahoo does not have the newest one yet."""
from __future__ import annotations

from datetime import date, datetime, timezone
import logging
import os
from typing import Optional, Sequence, Tuple

from core.company_data.filed_accounts import FiledPeriod, newer_four_quarters
from core.company_data.four_quarters import AccountsPeriod, a_newer_quarter_may_be_out
from core.company_data.models import CompanyAnswer, Part
from core.company_data.one_off import LARGE, OneOffGain, find_one_off_gain
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_data.sec_source import filed_amounts

log = logging.getLogger(__name__)

SWITCH = "ACCOUNTS_FROM_SEC"


def is_on() -> bool:
    """Off until the user has seen which figures it changes and turns it on."""
    return os.getenv(SWITCH, "").strip().lower() in ("1", "true", "yes", "on")


def filed_four_quarters(
    symbol: str, known: Sequence[AccountsPeriod], newest_known: Optional[date],
) -> Optional[Tuple[FiledPeriod, CompanyAnswer]]:
    """`known` is what Yahoo has: its last four quarters, then its last year. None to keep those; raises when the SEC
    does not answer."""
    if not a_newer_quarter_may_be_out(known[0].end, newest_known, datetime.now(timezone.utc).date()):
        return None
    answer = get_company_data().get(symbol, Part.FILED)
    period, reason = newer_four_quarters(filed_amounts(answer.content), known)
    if period is None:
        log.info("[ACCOUNTS] | %s | kept Yahoo's to %s: %s", symbol, known[0].end, reason)
        return None
    log.info("[ACCOUNTS] | %s | to %s from the SEC, Yahoo has them to %s", symbol, period.end, known[0].end)
    return period, answer


def one_off_gain(symbol: str, four_quarters: AccountsPeriod) -> Optional[Tuple[OneOffGain, CompanyAnswer]]:
    """Raises when the SEC does not answer. Yahoo's own figures are looked into only where its profit as filed is well
    above the one that it gives without special items, which spares a download for almost every company."""
    profit = four_quarters.figures.get("operating_income")
    ordinary = None if isinstance(four_quarters, FiledPeriod) else four_quarters.figures.get("operating_income_before_special_items")
    if profit is None or profit <= 0:
        return None
    if not isinstance(four_quarters, FiledPeriod) and (ordinary is None or profit - ordinary < profit * LARGE):
        return None
    answer = get_company_data().get(symbol, Part.FILED)
    gain = find_one_off_gain(filed_amounts(answer.content), four_quarters.end, profit, ordinary)
    if gain is None:
        return None
    log.info("[ACCOUNTS] | %s | one-off gain %s, taken out %s", symbol, gain.filed.amount, gain.taken_out)
    return gain, answer
