"""Put Yahoo fundamentals in the trading currency before any price-based math.

Applies a :class:`core.equity_analytics.currency_basis.CurrencyBasis` to the
``info`` dict and the financial-autopsy periods. Money fields are scaled with
Decimal; provider-computed cross-currency ratios (EV/EBITDA, P/B, book value per
share) are dropped whenever the reporting and trading currencies differ, because
Yahoo builds them from mixed-currency inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.equity_analytics.currency_basis import CurrencyBasis, resolve_currency_basis
from core.logger import get_logger
from tools.market.financial_autopsy import FinancialAutopsyPeriod, FinancialAutopsySnapshot
from tools.market.fx_quote import FxQuote, fetch_fx_close

log = get_logger(__name__)

# info money fields reported in info.financialCurrency.
INFO_MONEY_FIELDS: Tuple[str, ...] = (
    "freeCashflow",
    "operatingCashflow",
    "totalDebt",
    "totalCash",
    "ebitda",
    "totalRevenue",
    "grossProfits",
    "netIncomeToCommon",
    "interestExpense",
    "totalStockholderEquity",
    "stockholderEquity",
)

# Provider ratios/per-share values built from mixed-currency inputs when the
# currencies differ (observed: TSM EV/EBITDA 3.3x, SONY 0.3x, PTTEP 85x).
INFO_MIXED_CURRENCY_FIELDS: Tuple[str, ...] = (
    "enterpriseValue",
    "enterpriseToEbitda",
    "enterpriseToRevenue",
    "priceToBook",
    "bookValue",
    "totalCashPerShare",
    "revenuePerShare",
)

PERIOD_MONEY_FIELDS: Tuple[str, ...] = (
    "free_cash_flow",
    "operating_cash_flow",
    "capital_expenditure",
    "depreciation",
    "total_debt",
    "total_revenue",
    "net_income",
    "dividends_paid",
    "ebit",
    "operating_income",
    "interest_expense",
    "tax_expense",
    "income_before_tax",
    "gross_profit",
    "research_and_development",
    "selling_general_admin",
    "total_assets",
    "current_assets",
    "current_liabilities",
    "long_term_debt",
    "stockholders_equity",
    "cash_and_equivalents",
    "minority_interest",
    "inventory",
    "goodwill",
    "other_intangible_assets",
    "stock_based_compensation",
    "amortization_of_intangibles",
    "acquisitions",
)

CURRENCY_FLAG_BY_STATUS: Dict[str, str] = {
    "converted": "currency_converted:fundamentals",
    "fx_unavailable": "currency_mismatch_fx_unavailable:fundamentals",
    "statement_currency_unknown": "statement_currency_unknown:fundamentals",
    "financial_currency_unreported": "financial_currency_unreported:fundamentals",
}


@dataclass(frozen=True)
class NormalizedFundamentals:
    info: Dict[str, Any]
    autopsy: Optional[FinancialAutopsySnapshot]
    basis: CurrencyBasis
    fx_quote: Optional[FxQuote]

    @property
    def flag(self) -> Optional[str]:
        return CURRENCY_FLAG_BY_STATUS.get(self.basis.status)

    @property
    def currencies_differ(self) -> bool:
        return self.basis.status not in ("same", "financial_currency_unreported")

    def metric_basis(self) -> Dict[str, str]:
        b = self.basis
        out = {
            "currency_basis": b.status,
            "trading_currency": b.trading_currency,
            "financial_currency": b.financial_currency or "unreported",
            "statement_currency": (
                (b.trading_currency if b.statement_currency == "trading" else (b.financial_currency or ""))
                if b.statement_currency
                else "unknown"
            ),
        }
        if self.fx_quote is not None and self.currencies_differ:
            out["fx_rate"] = str(self.fx_quote.rate)
            out["fx_pair"] = self.fx_quote.symbol
            out["fx_as_of"] = self.fx_quote.as_of
        return out


def _scale(value: Any, factor: Decimal) -> Any:
    if value is None or isinstance(value, bool) or factor == Decimal("1"):
        return value
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not dec.is_finite():
        return None
    return float(dec * factor)


def _scale_period(period: Optional[FinancialAutopsyPeriod], factor: Decimal) -> Optional[FinancialAutopsyPeriod]:
    if period is None or factor == Decimal("1"):
        return period
    updates = {name: _scale(getattr(period, name, None), factor) for name in PERIOD_MONEY_FIELDS}
    return period.model_copy(update=updates)


def normalize_fundamentals(
    info: Dict[str, Any],
    autopsy: Optional[FinancialAutopsySnapshot],
    market_currency: str,
    fx_fetcher: Optional[Callable[[str, str], Optional[FxQuote]]] = None,
) -> NormalizedFundamentals:
    """Resolve the currency basis and return trading-currency copies of the inputs.

    When the basis is not usable (no FX or unknown statement currency) the money
    values are returned unscaled; callers must not combine them with price.
    """
    info = dict(info or {})
    trading = str(info.get("currency") or market_currency or "").upper()
    financial_raw = info.get("financialCurrency")
    financial = str(financial_raw).upper() if financial_raw else None

    fx_quote: Optional[FxQuote] = None
    if financial and financial != trading:
        fx_quote = (fx_fetcher or fetch_fx_close)(financial, trading)

    ttm = autopsy.ttm_period if autopsy is not None else None
    basis = resolve_currency_basis(
        trading_currency=trading,
        financial_currency=financial,
        fx_rate=fx_quote.rate if fx_quote is not None else None,
        statement_ttm_revenue=ttm.total_revenue if ttm is not None else None,
        info_ttm_revenue=info.get("totalRevenue"),
        stated_statement_currency=autopsy.statement_currency if autopsy is not None else None,
    )

    if basis.status not in ("same", "financial_currency_unreported"):
        for key in INFO_MIXED_CURRENCY_FIELDS:
            info.pop(key, None)

    if basis.is_usable:
        info_factor = basis.info_factor or Decimal("1")
        for key in INFO_MONEY_FIELDS:
            if key in info:
                info[key] = _scale(info[key], info_factor)
        stmt_factor = basis.statement_factor or Decimal("1")
        if autopsy is not None and stmt_factor != Decimal("1"):
            periods: List[FinancialAutopsyPeriod] = [
                p for p in (_scale_period(p, stmt_factor) for p in autopsy.periods) if p is not None
            ]
            autopsy = autopsy.model_copy(
                update={
                    "periods": periods,
                    "ttm_period": _scale_period(autopsy.ttm_period, stmt_factor),
                    "currency": basis.trading_currency or autopsy.currency,
                    "statement_currency": basis.trading_currency or autopsy.statement_currency,
                }
            )

    if basis.status != "same":
        log.info(
            "[CURRENCY BASIS] | %s -> %s | status=%s statement=%s fx=%s",
            financial, trading, basis.status, basis.statement_currency,
            fx_quote.rate if fx_quote else None,
        )
    return NormalizedFundamentals(info=info, autopsy=autopsy, basis=basis, fx_quote=fx_quote)
