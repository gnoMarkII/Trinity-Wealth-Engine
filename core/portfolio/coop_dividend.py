"""The yearly dividend of savings cooperative shares, estimated from the rate and the months they were held."""
from __future__ import annotations

from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Iterable, Sequence

_ZERO = Decimal("0")
_MONTHS = 12


def is_month_end(day: date) -> bool:
    return day.day == monthrange(day.year, day.month)[1]


def month_end_after(day: date, months: int) -> date:
    """The last day of the month ``months`` after the one of ``day``; earlier when negative."""
    year, month = divmod(day.year * _MONTHS + day.month - 1 + months, _MONTHS)
    return date(year, month + 1, monthrange(year, month + 1)[1])


def full_month_units(year_end: date, opening: Decimal, moves: Iterable[tuple[date, Decimal]]) -> list[Decimal]:
    """Units held through each whole month of the accounting year that ends on ``year_end``.

    A month counts its lowest balance at the end of a day, so what is bought on the 1st counts for
    that month and what is bought or withdrawn later in it does not. Months to come keep the
    latest balance.

    Args:
        year_end: Last day of the accounting year, the end of a month.
        opening: Units held before the first of ``moves``.
        moves: Day and units of every purchase (positive) and withdrawal (negative).
    """
    by_day: dict[date, Decimal] = {}
    for day, units in moves:
        by_day[day] = by_day.get(day, _ZERO) + units
    days = sorted(by_day)
    months = []
    for back in range(_MONTHS - 1, -1, -1):
        last = month_end_after(year_end, -back)
        first = last.replace(day=1)
        balance = opening + sum((by_day[d] for d in days if d <= first), _ZERO)
        lowest = balance
        for d in days:
            if first < d <= last:
                balance += by_day[d]
                lowest = min(lowest, balance)
        months.append(max(lowest, _ZERO))
    return months


def estimate_dividend(month_units: Sequence[Decimal], price: Decimal, rate_percent: Decimal) -> Decimal:
    """Baht before tax: a twelfth of the yearly rate for each whole month, rounded once at the end."""
    held = sum(month_units, _ZERO) * price
    return (held * rate_percent / Decimal(100 * _MONTHS)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def pays_for(year_end: date, paid_on: date) -> bool:
    """Whether money received on ``paid_on`` belongs to the year ended ``year_end``: any day of the 12 months after."""
    return year_end < paid_on <= month_end_after(year_end, _MONTHS)


def check_year(year_end: date, rate_percent: Decimal, pay_date: date, tracked_from: date, today: date) -> None:
    """Refuse an accounting year that cannot be estimated.

    Args:
        tracked_from: First pay date that waits for the user to confirm it.
    """
    if not is_month_end(year_end):
        raise ValueError("วันสิ้นปีบัญชีต้องเป็นวันสุดท้ายของเดือน")
    if year_end > month_end_after(today, _MONTHS):
        raise ValueError("ใส่ได้ถึงปีบัญชีปัจจุบันเท่านั้น")
    if not (rate_percent.is_finite() and _ZERO < rate_percent <= 100):
        raise ValueError("อัตราปันผลต้องมากกว่า 0 และไม่เกิน 100%")
    if not pays_for(year_end, pay_date):
        first, last = year_end + timedelta(days=1), month_end_after(year_end, _MONTHS)
        raise ValueError(f"วันจ่ายต้องอยู่ระหว่าง {first} ถึง {last}")
    if pay_date < tracked_from:
        raise ValueError(f"ปันผลที่จ่ายก่อน {tracked_from} ให้บันทึกยอดจริงที่ปุ่มบันทึกปันผล")
