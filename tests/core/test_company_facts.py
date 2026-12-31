"""Checks on a company's share count and book value, and its EV/EBITDA. All figures are made up."""
from decimal import Decimal as D

import pytest

from core.equity_analytics.company_facts import (
    CompanyFacts, check_share_count, checked_book_value, equity_of_common_holders, ev_to_ebitda,
)


@pytest.mark.parametrize(
    ("shares", "balance_sheet", "net_income", "eps", "status"),
    [
        (1000, 1005, 5100, 5, "confirmed"),
        (1000, 1080, 5100, 5, "confirmed"),  # bought back since the yearly accounts
        (480, 1000, 5000, 5, "conflict"),  # one class of two, the mistake this exists for
        (1350, 1000, 5000, 5, "conflict"),  # the provider's own total is wrong
        (200, 1000, 1000, 5, "partly_confirmed"),  # an ADR for five ordinary shares
        (1000, 1000, 2600, 5, "partly_confirmed"),  # preferred dividends or a one-off item
        (1000, None, 5000, 5, "confirmed"),
        (1000, None, 9000, 5, "partly_confirmed"),  # one source alone never blocks a valuation
        (1000, 1000, -300, "-0.3", "confirmed"),  # a loss still tells the count
        (1000, 1000, 20, "0.02", "confirmed"),  # too small to divide by: only the balance sheet is used
        (1000, None, 20, "0.02", "unchecked"),
        (1000, None, -300, "0.3", "unchecked"),
        (1000, None, None, None, "unchecked"),
        (None, 1000, 5000, 5, "unchecked"),
        (0, 1000, 5000, 5, "unchecked"),
    ],
)
def test_share_count_is_wrong_only_when_both_sources_say_so(shares, balance_sheet, net_income, eps, status):
    figures = [None if v is None else D(str(v)) for v in (shares, balance_sheet, net_income, eps)]
    assert check_share_count(*figures).status == status


def test_check_says_how_far_off_each_source_is():
    check = check_share_count(D(500), D(1000), D(4500), D(5))
    assert (check.balance_sheet_ratio, check.earnings_ratio) == (D(2), D("1.8"))


@pytest.mark.parametrize(
    ("trading", "accounts", "same"),
    [("USD", "USD", True), ("USD", "TWD", False), ("USD", None, None), (None, "USD", None)],
)
def test_unknown_currency_is_not_called_the_same(trading, accounts, same):
    assert CompanyFacts(trading_currency=trading, quoted_accounts_currency=accounts).one_currency is same


@pytest.mark.parametrize(
    ("value", "debt", "cash", "others_share", "ebitda", "ratio"),
    [
        (1000, 300, 100, None, 100, 12),
        (1000, 300, 100, 200, 100, 14),  # EBITDA includes the part of a subsidiary that others own
        (1000, 0, 100, 0, 100, 9),
        (1000, 100, 1500, None, 100, None),  # more cash than the price: not a cheap company
        (1000, 300, 100, None, -50, None),
        (1000, 300, 100, None, 0, None),
        (1000, None, 100, None, 100, None),
        (1000, 300, None, None, 100, None),
        (None, 300, 100, None, 100, None),
        (1000, 300, 100, None, None, None),
    ],
)
def test_ev_to_ebitda_is_missing_rather_than_negative(value, debt, cash, others_share, ebitda, ratio):
    figures = [None if v is None else D(v) for v in (value, debt, cash, others_share, ebitda)]
    assert ev_to_ebitda(*figures) == ratio


@pytest.mark.parametrize(
    ("quoted", "equity", "expected"),
    [
        (10, 1000, (D(10), False)),
        (35, 1000, (D(35), False)),  # raised money since the yearly accounts
        (4, 1000, (D(4), False)),  # bought back shares since
        (15000, 1000, (D(10), True)),  # the figure of another share class
        (2, 1000, (D(10), True)),  # the figure of one of an ADR's five shares
        (-3, 1000, (D(-3), False)),  # buybacks can use up all equity
        (10, -500, (D(10), False)),
        (10, None, (D(10), False)),
        (None, 1000, (None, False)),
    ],
)
def test_book_value_of_another_kind_of_share_is_replaced(quoted, equity, expected):
    assert checked_book_value(*(None if v is None else D(v) for v in (quoted, 100, equity))) == expected


@pytest.mark.parametrize(
    ("equity", "others", "paid", "expected"),
    [
        (1000, 200, 14, 800),  # perpetual bonds with a coupon
        (1000, 200, None, 1000),  # a reserve of the shareholders
        (1000, 200, 0, 1000),
        (1000, -20, 14, 1000),
        (1000, None, 14, 1000),
        (None, 200, 14, None),
    ],
)
def test_perpetual_bonds_do_not_belong_to_the_shareholders(equity, others, paid, expected):
    assert equity_of_common_holders(*(None if v is None else D(v) for v in (equity, others, paid))) == expected
