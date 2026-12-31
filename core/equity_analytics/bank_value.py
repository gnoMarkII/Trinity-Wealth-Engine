"""What a bank, an insurer or another lender is worth, by its equity and what it earns on it (justified price to book)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from core.equity_analytics.country_risk import US_INFLATION_PCT, CountryRisk

GROWTH_PCT = Decimal("2.5")  # for ever, and never above the interest on government bonds
PRICE_TO_BOOK_RANGE = (Decimal("0.2"), Decimal(4))
# Small stocks and those that hardly follow their index measure far too low, and a bank is not safer than the market.
LEAST_BETA_IN_THAILAND = Decimal(1)
# The formula takes today's return as lasting for ever. That far above the cost of equity, the answer is that guess.
# 20 points: at 15 it also stopped lenders whose return had stayed that high for years.
MOST_RETURN_ABOVE_COST = Decimal(20)
# Above that many times the price, one of the figures is more likely to be odd than the market to be that wrong.
MOST_VALUE_TO_PRICE = Decimal(2)

UNKNOWN_COUNTRY = "ยังไม่มีค่าความเสี่ยงและเงินเฟ้อของประเทศที่บริษัททำธุรกิจ"


@dataclass(frozen=True)
class Lender:
    """Returns are percent a year on the equity of common holders, in the currency of the accounts."""

    country: Optional[CountryRisk]
    trades_in_dollars: bool
    return_pct: Optional[Decimal]
    average_return_pct: Optional[Decimal]  # of the last three years


@dataclass(frozen=True)
class BankValue:
    today: Optional[Decimal] = None
    target_12m: Optional[Decimal] = None
    today_on_average_return: Optional[Decimal] = None
    lowest: Optional[Decimal] = None  # if the cost of equity were a point higher, and the highest if a point lower
    highest: Optional[Decimal] = None
    return_in_price_pct: Optional[Decimal] = None  # what the bank has to earn to be worth its price
    cost_pct: Optional[Decimal] = None
    beta: Optional[Decimal] = None
    return_used_pct: Optional[Decimal] = None  # in the currency in which the share trades
    withheld_because: Optional[str] = None


def in_dollars(return_pct: Decimal, inflation_pct: Decimal) -> Decimal:
    """A return without the part that only makes up for higher inflation than in the US. Never more than it was."""
    return min(return_pct, ((1 + return_pct / 100) * (1 + US_INFLATION_PCT / 100) / (1 + inflation_pct / 100) - 1) * 100)


def value_lender(
    bank: Lender, *, book_value: Optional[Decimal], price: Decimal, dividend: Decimal,
    risk_free_pct: Decimal, premium_pct: Decimal, beta: Decimal,
) -> BankValue:
    """``risk_free_pct`` is of the currency in which the share trades, ``premium_pct`` that of a mature market."""
    if bank.country is None:
        return BankValue(withheld_because=UNKNOWN_COUNTRY)
    if not book_value or book_value <= 0 or bank.return_pct is None or bank.return_pct <= 0:
        return BankValue()
    if not bank.trades_in_dollars:
        beta = max(beta, LEAST_BETA_IN_THAILAND)
    cost = risk_free_pct + beta * premium_pct + bank.country.risk_premium_pct
    growth = min(GROWTH_PCT, risk_free_pct)
    if cost <= growth:
        return BankValue()

    def comparable(return_pct: Decimal) -> Decimal:
        return in_dollars(return_pct, bank.country.inflation_pct) if bank.trades_in_dollars else return_pct

    def worth(return_pct: Decimal, cost: Decimal = cost) -> Decimal:
        lowest, highest = PRICE_TO_BOOK_RANGE
        return book_value * max(lowest, min(highest, (comparable(return_pct) - growth) / (cost - growth)))

    if (earned := comparable(bank.return_pct)) - cost > MOST_RETURN_ABOVE_COST:
        return BankValue(cost_pct=cost, beta=beta, return_used_pct=earned, withheld_because=(
            f"กำไรต่อทุน {earned:.0f}% สูงกว่าต้นทุนเงินทุน {cost:.0f}% มาก "
            "มูลค่าจึงขึ้นกับว่าจะรักษาไว้ได้นานแค่ไหน ซึ่งวิธีจากทุนต่อหุ้นตอบไม่ได้"
        ))
    today = worth(bank.return_pct)
    return BankValue(
        today=today,
        target_12m=max(Decimal(0), today * (1 + cost / 100) - dividend),
        today_on_average_return=worth(bank.average_return_pct) if bank.average_return_pct is not None else None,
        lowest=worth(bank.return_pct, cost + 1),
        highest=worth(bank.return_pct, cost - 1) if cost - 1 > growth else None,
        return_in_price_pct=growth + price / book_value * (cost - growth),
        cost_pct=cost,
        beta=beta,
        return_used_pct=earned,
    )


def is_far_above_the_price(price: Decimal, today: Optional[Decimal]) -> bool:
    return today is not None and price > 0 and today > price * MOST_VALUE_TO_PRICE


def careful_upside_pct(
    upside_pct: Decimal, price: Decimal, target_12m: Decimal, today: Decimal, on_average_return: Decimal, cost_pct: Decimal,
) -> Decimal:
    """The upside by this year's profit, or by the average one where that is nearer to the price on the same side."""
    on_average = ((target_12m + (on_average_return - today) * (1 + cost_pct / 100)) / price - 1) * 100
    return min(upside_pct, on_average, key=abs) if upside_pct * on_average > 0 else upside_pct


def values_disagree(price: Decimal, today: Optional[Decimal], on_average_return: Optional[Decimal]) -> bool:
    """One says cheap and the other dear."""
    if today is None or on_average_return is None:
        return False
    return (today - price) * (on_average_return - price) < 0
