"""Reporting-currency basis for equity fundamentals.

Architecture Layer: core/equity_analytics/ (Pure Domain)

A security can trade in one currency while its fundamentals are reported in
another (ADRs such as TSM trade in USD but report in TWD; some SET companies
report in USD). Yahoo also mixes currencies by source: the ``info`` money fields
follow ``financialCurrency`` while the statement frames may be in either the
financial or the trading currency. Every money figure must be put in the trading
currency before it is combined with price or market cap.

The statement currency is identified by comparing the statements' trailing
four-quarter revenue with ``info.totalRevenue`` (always in the financial
currency): a near-exact match means the statements share the financial
currency, a ratio near the FX rate means they are already in the trading
currency. When revenue does not settle it, the currency the provider states for
the statements themselves does. Anything else is unknown, as is a stated currency
that contradicts the comparison, and callers must fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal, Optional, Union

CurrencyBasisStatus = Literal[
    "same",
    "converted",
    "fx_unavailable",
    "statement_currency_unknown",
    "financial_currency_unreported",
]

StatementCurrency = Literal["financial", "trading"]

# Statements in the financial currency reproduce info.totalRevenue almost exactly
# (both are the same four reported quarters), so the same-currency test is tight.
SAME_CURRENCY_TOLERANCE = Decimal("0.02")
# Statements already converted to the trading currency use the provider's own
# historical rates, so they only land near today's FX rate.
FX_MATCH_TOLERANCE = Decimal("0.10")
# Below this distance from 1.0 the two hypotheses cannot be told apart.
MIN_FX_DISTANCE_FROM_PARITY = Decimal("0.12")

_ONE = Decimal("1")


@dataclass(frozen=True)
class CurrencyBasis:
    """How to put each fundamentals source in the trading currency."""

    status: CurrencyBasisStatus
    trading_currency: str
    financial_currency: Optional[str]
    statement_currency: Optional[StatementCurrency] = None
    fx_rate: Optional[Decimal] = None  # 1 unit of financial currency in trading currency
    info_factor: Optional[Decimal] = None
    statement_factor: Optional[Decimal] = None
    revenue_ratio: Optional[Decimal] = None

    @property
    def is_usable(self) -> bool:
        """True when every money source can be expressed in the trading currency."""
        return self.status in ("same", "converted", "financial_currency_unreported")


def _to_decimal(val: Union[Decimal, int, float, str, None]) -> Optional[Decimal]:
    if val is None or isinstance(val, bool):
        return None
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return dec if dec.is_finite() else None


def _norm_ccy(code: Optional[str]) -> Optional[str]:
    if code is None:
        return None
    text = str(code).strip().upper()
    return text or None


def resolve_currency_basis(
    trading_currency: str,
    financial_currency: Optional[str],
    fx_rate: Union[Decimal, float, None],
    statement_ttm_revenue: Union[Decimal, float, None],
    info_ttm_revenue: Union[Decimal, float, None],
    stated_statement_currency: Optional[str] = None,
) -> CurrencyBasis:
    """Resolve conversion factors for the ``info`` and statement money fields.

    Args:
        trading_currency: Currency the security is quoted in.
        financial_currency: Provider's reporting currency for ``info`` money fields.
        fx_rate: Units of trading currency per unit of financial currency, or None.
        statement_ttm_revenue: Sum of the last four reported quarters from the statements.
        info_ttm_revenue: Provider ``totalRevenue`` (trailing, financial currency).
        stated_statement_currency: Currency the provider states for the statements, when known.

    Returns:
        CurrencyBasis whose factors multiply source values into the trading currency.
    """
    trading = _norm_ccy(trading_currency) or ""
    financial = _norm_ccy(financial_currency)
    stated = _norm_ccy(stated_statement_currency)

    if stated is not None and stated != trading and financial in (None, trading):
        # The quote says or implies one currency, the statements another.
        return CurrencyBasis(
            status="statement_currency_unknown",
            trading_currency=trading,
            financial_currency=financial,
        )

    if financial is None:
        # Nothing says the sources differ; keep values but let callers flag it.
        return CurrencyBasis(
            status="financial_currency_unreported",
            trading_currency=trading,
            financial_currency=None,
            statement_currency="trading",
            info_factor=_ONE,
            statement_factor=_ONE,
        )

    if financial == trading:
        return CurrencyBasis(
            status="same",
            trading_currency=trading,
            financial_currency=financial,
            statement_currency="trading",
            fx_rate=_ONE,
            info_factor=_ONE,
            statement_factor=_ONE,
        )

    fx = _to_decimal(fx_rate)
    if fx is None or fx <= 0:
        return CurrencyBasis(
            status="fx_unavailable",
            trading_currency=trading,
            financial_currency=financial,
        )

    stmt_rev = _to_decimal(statement_ttm_revenue)
    info_rev = _to_decimal(info_ttm_revenue)
    ratio = (
        stmt_rev / info_rev
        if stmt_rev is not None and info_rev is not None and stmt_rev > 0 and info_rev > 0
        else None
    )
    matches_financial = ratio is not None and abs(ratio - _ONE) <= SAME_CURRENCY_TOLERANCE
    matches_trading = (
        ratio is not None
        and abs(fx - _ONE) > MIN_FX_DISTANCE_FROM_PARITY
        and abs((ratio / fx) - _ONE) <= FX_MATCH_TOLERANCE
    )

    if matches_financial == matches_trading:
        matches_financial, matches_trading = stated == financial, stated == trading
    elif stated is not None and stated != (financial if matches_financial else trading):
        matches_financial = matches_trading = False

    if matches_financial and not matches_trading:
        return CurrencyBasis(
            status="converted",
            trading_currency=trading,
            financial_currency=financial,
            statement_currency="financial",
            fx_rate=fx,
            info_factor=fx,
            statement_factor=fx,
            revenue_ratio=ratio,
        )
    if matches_trading and not matches_financial:
        return CurrencyBasis(
            status="converted",
            trading_currency=trading,
            financial_currency=financial,
            statement_currency="trading",
            fx_rate=fx,
            info_factor=fx,
            statement_factor=_ONE,
            revenue_ratio=ratio,
        )
    return CurrencyBasis(
        status="statement_currency_unknown",
        trading_currency=trading,
        financial_currency=financial,
        fx_rate=fx,
        info_factor=fx,
        revenue_ratio=ratio,
    )
