"""The cash flow, the net cash and the EBITDA of one share."""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import List, Optional, Tuple

from tools.market.forward_dcf.inputs import ForwardInputs
from tools.market.forward_dcf.rates import Fractions

ZERO = Decimal("0")
ONE = Decimal("1")


@dataclass(frozen=True)
class OneShare:
    price: Decimal
    shares: Decimal  # how many there are
    cash_flow: Decimal  # before interest, so that the debt is counted once
    net_cash: Decimal
    ebitda: Optional[Decimal]
    flags: Tuple[str, ...]


def of_one_share(given: ForwardInputs, fractions: Fractions) -> OneShare:
    flags: List[str] = []
    price = Decimal(str(given.current_price))
    market_cap = Decimal(str(given.market_cap))
    cash = Decimal(str(given.cash_and_equivalents))
    debt = Decimal(str(given.total_debt))
    cash_flow = Decimal(str(given.fcf_per_share))
    interest, ebit, depreciation = given.interest_expense, given.ebit, given.depreciation

    shares = (market_cap / price) if (price > ZERO and market_cap > ZERO) else ZERO
    # Consolidated FCF includes the minority holders' share of subsidiaries: their claim is
    # deducted in the bridge like debt (book value; Damodaran's fallback when no market value).
    minority = Decimal(str(given.minority_interest)) if (given.minority_interest and given.minority_interest > 0) else ZERO
    if minority > ZERO:
        flags.append("minority_interest_deducted:dcf")
    net_cash = ZERO
    if shares > ZERO and (cash > ZERO or debt > ZERO or minority > ZERO):
        net_cash = (cash - debt - minority) / shares

    # Reported FCF is levered (after interest). Discounting at WACC and then subtracting debt
    # counts the debt twice, so add back after-tax interest to get FCFF before the bridge.
    if debt > ZERO and shares > ZERO:
        if interest is not None and math.isfinite(interest) and interest != 0:
            cash_flow = cash_flow + (Decimal(str(abs(interest))) * (ONE - fractions.tax_rate)) / shares
        else:
            flags.append("fcff_interest_unavailable:dcf")

    # EBITDA from the statements (EBIT + D&A of the same period). Without both, exit multiples are
    # not reported rather than derived from FCF with an invented gross-up.
    ebitda: Optional[Decimal] = None
    if (
        ebit is not None and depreciation is not None and math.isfinite(ebit) and math.isfinite(depreciation)
        and shares > ZERO and (ebit + abs(depreciation)) > 0
    ):
        ebitda = (Decimal(str(ebit)) + Decimal(str(abs(depreciation)))) / shares
    else:
        flags.append("exit_multiple_unavailable:dcf")
    return OneShare(price, shares, cash_flow, net_cash, ebitda, tuple(flags))
