"""Pure domain engine for Price Move Decomposition.

Architecture Rule (Layer 1 - Core):
Pure Python standard library only — strictly zero external dependencies (no FastAPI, Pydantic,
SQLite, or yfinance) per Hexagonal Architecture AST Domain Layer Isolation rules.
"""
from decimal import Decimal, ROUND_HALF_UP
from core.equity_analytics.models import PriceMoveDecomposition

_Q2 = Decimal("0.01")
_HUNDRED = Decimal("100")


def _to_dec(val: float | int | Decimal) -> Decimal:
    return val if isinstance(val, Decimal) else Decimal(str(val))


def _q2(val: Decimal) -> float:
    return float(val.quantize(_Q2, rounding=ROUND_HALF_UP))


class PriceMoveDecompositionEngine:
    """Calculates deterministic attribution of stock price returns between EPS growth and Multiple Expansion."""

    @staticmethod
    def evaluate(
        horizon_label: str,
        start_date: str,
        end_date: str,
        start_price: float | Decimal,
        end_price: float | Decimal,
        start_eps: float | Decimal,
        end_eps: float | Decimal,
    ) -> PriceMoveDecomposition:
        """Decomposes price return into EPS growth and P/E multiple expansion components using Decimal.

        Mathematical identity:
            (1 + TotalReturn) = (1 + EPSGrowth) * (1 + MultipleExpansion)
        """
        s_price = _to_dec(start_price)
        e_price = _to_dec(end_price)
        s_eps = _to_dec(start_eps)
        e_eps = _to_dec(end_eps)

        # Guard against non-positive price values
        if s_price <= Decimal("0") or e_price <= Decimal("0"):
            return PriceMoveDecomposition(
                horizon_label=horizon_label,
                start_date=start_date,
                end_date=end_date,
                start_price=_q2(s_price),
                end_price=_q2(e_price),
                total_return_pct=0.0,
                start_eps=_q2(s_eps),
                end_eps=_q2(e_eps),
                eps_growth_pct=0.0,
                start_pe=0.0,
                end_pe=0.0,
                pe_expansion_pct=0.0,
                primary_driver="earnings_growth",
                diagnosis_tier="TWIN_DETERIORATION",
                diagnosis_summary="Invalid price data (zero or non-positive price).",
            )

        total_return_dec = ((e_price - s_price) / s_price) * _HUNDRED
        total_return_pct = _q2(total_return_dec)

        # Non-positive EPS boundary condition (loss-making company or turnaround)
        if s_eps <= Decimal("0") or e_eps <= Decimal("0"):
            eps_denom = max(abs(s_eps), Decimal("0.0001"))
            eps_growth_dec = ((e_eps - s_eps) / eps_denom) * _HUNDRED
            eps_growth_pct = _q2(eps_growth_dec)
            tier = "SPECULATIVE_EXPANSION" if total_return_dec >= Decimal("0") else "TWIN_DETERIORATION"
            summary = (
                f"Negative/Zero EPS in period (start: {_q2(s_eps):.2f}, end: {_q2(e_eps):.2f}). "
                "Multiple decomposition not meaningful; driven by turn-around speculation or cash burn."
            )
            return PriceMoveDecomposition(
                horizon_label=horizon_label,
                start_date=start_date,
                end_date=end_date,
                start_price=_q2(s_price),
                end_price=_q2(e_price),
                total_return_pct=total_return_pct,
                start_eps=_q2(s_eps),
                end_eps=_q2(e_eps),
                eps_growth_pct=eps_growth_pct,
                start_pe=0.0,
                end_pe=0.0,
                pe_expansion_pct=0.0,
                primary_driver="earnings_growth" if abs(eps_growth_dec) > Decimal("0") else "multiple_expansion",
                diagnosis_tier=tier,
                diagnosis_summary=summary,
            )

        # Compute unrounded Decimal multiples first to preserve geometric identity without intermediate rounding drift
        start_pe_dec = s_price / s_eps
        end_pe_dec = e_price / e_eps
        eps_growth_dec = ((e_eps - s_eps) / s_eps) * _HUNDRED
        pe_expansion_dec = (
            ((end_pe_dec - start_pe_dec) / start_pe_dec) * _HUNDRED
            if start_pe_dec > Decimal("0")
            else Decimal("0")
        )

        start_pe = _q2(start_pe_dec)
        end_pe = _q2(end_pe_dec)
        eps_growth_pct = _q2(eps_growth_dec)
        pe_expansion_pct = _q2(pe_expansion_dec)

        # Classification & diagnosis
        if total_return_pct >= 0:
            if eps_growth_pct > 0 and pe_expansion_pct <= 0:
                tier = "VALUATION_COMPRESSION_CUSHION"
                driver = "earnings_growth"
                summary = (
                    f"Earnings grew strongly (+{eps_growth_pct}%) while P/E contracted by {abs(pe_expansion_pct)}%. "
                    "Gains are fundamentally backed with strong valuation margin of safety."
                )
            elif eps_growth_pct >= pe_expansion_pct:
                tier = "FUNDAMENTAL_DRIVEN"
                driver = "earnings_growth"
                summary = (
                    f"Price gain (+{total_return_pct}%) was primarily supported by solid earnings growth (+{eps_growth_pct}%), "
                    f"outpacing multiple re-rating (+{pe_expansion_pct}%)."
                )
            else:
                tier = "SPECULATIVE_EXPANSION"
                driver = "multiple_expansion"
                summary = (
                    f"Multiple expansion (+{pe_expansion_pct}%) dominated earnings growth (+{eps_growth_pct}%). "
                    "Fragile re-rating: price is vulnerable to multiple contraction if upcoming guidance misses."
                )
        else:
            if eps_growth_pct < 0 and pe_expansion_pct < 0:
                tier = "TWIN_DETERIORATION"
                driver = "twin_headwinds"
                summary = (
                    f"Both earnings contraction ({eps_growth_pct}%) and valuation de-rating ({pe_expansion_pct}%) "
                    "compounded the stock decline."
                )
            elif pe_expansion_pct < 0:
                tier = "VALUATION_COMPRESSION_CUSHION"
                driver = "multiple_expansion"
                summary = (
                    f"Decline was driven by market multiple contraction ({pe_expansion_pct}%) despite earnings holding "
                    f"({eps_growth_pct}%). Potential value stabilization candidate."
                )
            else:
                tier = "TWIN_DETERIORATION"
                driver = "earnings_growth"
                summary = (
                    f"Fundamental deterioration in earnings ({eps_growth_pct}%) caused the decline, "
                    f"even while P/E multiple adjusted by {pe_expansion_pct}%."
                )

        return PriceMoveDecomposition(
            horizon_label=horizon_label,
            start_date=start_date,
            end_date=end_date,
            start_price=_q2(s_price),
            end_price=_q2(e_price),
            total_return_pct=total_return_pct,
            start_eps=_q2(s_eps),
            end_eps=_q2(e_eps),
            eps_growth_pct=eps_growth_pct,
            start_pe=start_pe,
            end_pe=end_pe,
            pe_expansion_pct=pe_expansion_pct,
            primary_driver=driver,
            diagnosis_tier=tier,
            diagnosis_summary=summary,
        )
