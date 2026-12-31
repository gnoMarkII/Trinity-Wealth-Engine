"""A company's value, share count, debt, cash and price ratios, with the meaning kept next to the number.

Architecture Layer: core/equity_analytics/ (Pure Domain)

The figures come from ``tools.market.company_facts_source``, the only file that reads the
provider's own field names. Everything else takes a :class:`CompanyFacts`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, Optional

# The balance sheet can be almost a year old, and a company can buy back up to a tenth of its shares in that time.
BALANCE_SHEET_TOLERANCE = Decimal("0.10")
# The profit is spread over the average diluted count of four quarters, not over today's shares.
EARNINGS_TOLERANCE = Decimal("0.15")
# Reported to the cent, a smaller figure is rounded by more than 5 %.
MIN_EPS = Decimal("0.10")
# Quoted book value against the last yearly accounts. A young company can triple its equity within a year and
# buybacks can halve it; a figure for another share class (BRK-B: 1,500 times) or for an ADR's part is further off.
BOOK_VALUE_RANGE = (Decimal(1) / Decimal(3), Decimal(4))

ShareCountStatus = Literal["confirmed", "partly_confirmed", "conflict", "unchecked"]


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str


@dataclass(frozen=True)
class CompanyFacts:
    trading_currency: Optional[str] = None
    # As the quote states it, which is wrong for some companies: the accounts' own currency goes first.
    quoted_accounts_currency: Optional[str] = None
    # Every share class together, in units of the listed share (an ADR counts as one).
    whole_company_shares: Optional[Decimal] = None
    market_value: Optional[Money] = None

    # In the accounts' currency. Debt counts loans and every lease, finance and operating: the provider's balance
    # sheet table leaves leases out for some companies (MSFT: 57 of 134 billion), so it is not a second source.
    total_debt: Optional[Decimal] = None
    cash: Optional[Decimal] = None
    ebitda: Optional[Decimal] = None
    latest_quarter: Optional[date] = None  # the balance sheet that the debt and cash are from
    trailing_net_income: Optional[Decimal] = None  # the last four quarters, for ordinary shareholders

    # Per share, in the trading currency.
    trailing_eps: Optional[Decimal] = None
    forward_eps: Optional[Decimal] = None
    book_value_per_share: Optional[Decimal] = None
    trailing_pe: Optional[Decimal] = None
    forward_pe: Optional[Decimal] = None
    price_to_book: Optional[Decimal] = None
    debt_to_equity_pct: Optional[Decimal] = None

    # Of a year, in the trading currency. The provider divides the dividends of the last four quarters, which are in the
    # accounts' currency, by the price in the trading currency: with two currencies there is no trailing yield.
    dividend_per_share: Optional[Decimal] = None
    trailing_dividend_yield: Optional[Decimal] = None  # a fraction

    def dividend_yield_at(self, price: Optional[Decimal]) -> Optional[Decimal]:
        if self.trailing_dividend_yield is not None or self.one_currency is not False:
            return self.trailing_dividend_yield
        if self.dividend_per_share is None or not price or price <= 0:
            return None
        return self.dividend_per_share / price

    @property
    def one_currency(self) -> Optional[bool]:
        """Whether the accounts are in the currency the share trades in, or None when either is unknown."""
        if not self.trading_currency or not self.quoted_accounts_currency:
            return None
        return self.trading_currency == self.quoted_accounts_currency


@dataclass(frozen=True)
class ShareCountCheck:
    status: ShareCountStatus
    # Each source's share count divided by the one in use, None when that source could not be compared.
    balance_sheet_ratio: Optional[Decimal] = None
    earnings_ratio: Optional[Decimal] = None


def check_share_count(
    whole_company_shares: Optional[Decimal],
    balance_sheet_shares: Optional[Decimal],
    net_income: Optional[Decimal],
    eps: Optional[Decimal],
) -> ShareCountCheck:
    """Compare a share count with two sources that do not depend on it.

    ``net_income`` and ``eps`` must be in one currency. The provider's market value is no use here: it is
    price times the same count, so it agrees even when the count is wrong.

    One source alone may differ for a good reason: a balance sheet counts ordinary shares, not ADRs, and one-off
    items move the profit. Only when both differ is the count called wrong.
    """
    if not whole_company_shares or whole_company_shares <= 0:
        return ShareCountCheck("unchecked")

    by_balance_sheet = by_earnings = None
    if balance_sheet_shares and balance_sheet_shares > 0:
        by_balance_sheet = balance_sheet_shares / whole_company_shares
    if net_income and eps and abs(eps) >= MIN_EPS and net_income / eps > 0:
        by_earnings = net_income / eps / whole_company_shares

    agrees = [
        abs(ratio - 1) <= tolerance
        for ratio, tolerance in ((by_balance_sheet, BALANCE_SHEET_TOLERANCE), (by_earnings, EARNINGS_TOLERANCE))
        if ratio is not None
    ]
    status: ShareCountStatus
    if not agrees:
        status = "unchecked"
    elif all(agrees):
        status = "confirmed"
    elif len(agrees) == 2 and not any(agrees):
        status = "conflict"
    else:
        status = "partly_confirmed"
    return ShareCountCheck(status, by_balance_sheet, by_earnings)


def ev_to_ebitda(
    market_value: Optional[Decimal],
    total_debt: Optional[Decimal],
    cash: Optional[Decimal],
    minority_interest: Optional[Decimal],
    ebitda: Optional[Decimal],
) -> Optional[Decimal]:
    """Enterprise value over EBITDA, all in one currency.

    None when a part is missing and when either side is not positive: cash above the company's price or an
    operating loss makes the ratio negative, which reads as "cheap" but says nothing.
    """
    if not market_value or total_debt is None or cash is None or not ebitda or ebitda <= 0:
        return None
    # EBITDA includes all of a subsidiary's profit, so the part others own belongs in the value too.
    value = market_value + total_debt - cash + (minority_interest or 0)
    return value / ebitda if value > 0 else None


def equity_of_common_holders(
    equity: Optional[Decimal], other_instruments: Optional[Decimal], paid_on_them: Optional[Decimal],
) -> Optional[Decimal]:
    """A bank's perpetual bonds (AT1) count as equity in its accounts, but belong to those who hold the bonds.

    The same line of the accounts can hold reserves of the shareholders, on which nothing is paid: those stay in.
    """
    if equity is None or not other_instruments or other_instruments <= 0 or not paid_on_them:
        return equity
    return equity - other_instruments


def return_on_equity_pct(
    profit: Optional[Decimal], paid_to_others: Optional[Decimal], equity_before: Decimal, equity_after: Decimal,
) -> Optional[Decimal]:
    """A year's profit for the common holders in percent of what they owned on average. ``paid_to_others``: to those who
    hold perpetual bonds or preferred stock."""
    if profit is None or equity_before <= 0 or equity_after <= 0:
        return None
    return (profit - (paid_to_others or 0)) / ((equity_before + equity_after) / 2) * 100


def checked_book_value(
    quoted: Optional[Decimal],
    whole_company_shares: Optional[Decimal],
    accounts_equity: Optional[Decimal],
) -> tuple[Optional[Decimal], bool]:
    """Book value per listed share, and whether it had to be taken from the accounts instead of the quote."""
    if not quoted or quoted <= 0 or not whole_company_shares or not accounts_equity or accounts_equity <= 0:
        return quoted, False
    lowest, highest = BOOK_VALUE_RANGE
    from_accounts = accounts_equity / whole_company_shares
    if lowest <= quoted / from_accounts <= highest:
        return quoted, False
    return from_accounts, True
