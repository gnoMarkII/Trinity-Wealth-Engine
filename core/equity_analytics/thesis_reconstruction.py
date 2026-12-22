"""Pure domain engine for Historical Thesis Reconstruction (Then vs Now).

Architecture Rule (Layer 1 - Core):
Pure Python standard library only — strictly zero external dependencies (no FastAPI, Pydantic,
SQLite, or yfinance) per Hexagonal Architecture AST Domain Layer Isolation rules.
"""
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional
from core.equity_analytics.models import ThenVsNowSnapshot

_TWO_DP = Decimal("0.01")
_MIN_PRICE = Decimal("0.01")
_ZERO = Decimal("0")


def _to_dec(val: float | int | Decimal) -> Decimal:
    return val if isinstance(val, Decimal) else Decimal(str(val))


def _q2(val: Decimal) -> float:
    return float(val.quantize(_TWO_DP, rounding=ROUND_HALF_UP))


class ThenVsNowReconstructionEngine:
    """Contrasts historical market expectations and valuations at entry versus today."""

    @staticmethod
    def evaluate(
        is_held: bool,
        entry_date: Optional[str],
        entry_price: Optional[float],
        current_price: float,
        then_pe: Optional[float] = None,
        now_pe: Optional[float] = None,
        then_growth_pct: Optional[float] = None,
        now_growth_pct: Optional[float] = None,
        purchase_count: int = 1,
        what_was_true_then: Optional[str] = None,
        what_is_true_now: Optional[str] = None,
    ) -> ThenVsNowSnapshot:
        """Constructs an objective Then vs Now comparison to mitigate anchoring bias."""
        c_price = max(_to_dec(current_price), _MIN_PRICE)
        t_price = max(_to_dec(entry_price), _MIN_PRICE) if entry_price else c_price
        then_pe_d = _to_dec(then_pe) if then_pe is not None else None
        now_pe_d = _to_dec(now_pe) if now_pe is not None else None
        then_g_d = _to_dec(then_growth_pct) if then_growth_pct is not None else None
        now_g_d = _to_dec(now_growth_pct) if now_growth_pct is not None else None

        if is_held and entry_date and purchase_count > 1:
            period_label = f"Average of {purchase_count} Purchases since {entry_date}"
            then_date = f"{purchase_count} purchases since {entry_date}"
        elif is_held and entry_date:
            period_label = f"Purchase ({entry_date})"
            then_date = entry_date
        elif is_held:
            period_label = "Purchase (Date Unknown)"
            then_date = "Purchase date unknown"
        else:
            period_label = "Baseline (1 Year Ago)"
            then_date = "1 Year Ago"

        now_date = "Today"

        # Determine narrative descriptions if not explicitly supplied
        if what_was_true_then:
            then_desc = what_was_true_then
        else:
            parts = [f"Bought at an average of ${t_price:.2f}" if is_held else f"Trading at ${t_price:.2f}"]
            if then_pe_d is not None:
                parts.append(f"at {then_pe_d:.1f}x P/E")
            if then_g_d is not None:
                parts.append(f"with annual growth around {then_g_d:.1f}%")
            then_desc = " ".join(parts) + ". Market pricing reflected earlier cycle expectations."

        if what_is_true_now:
            now_desc = what_is_true_now
        else:
            parts = [f"Current price is ${c_price:.2f}"]
            if now_pe_d is not None:
                parts.append(f"at {now_pe_d:.1f}x P/E")
            if now_g_d is not None:
                parts.append(f"with expected growth of {now_g_d:.1f}%")
            now_desc = " ".join(parts) + ". Multiple and growth expectations have reset to current market reality."

        # Objective reflection question (Anti-Anchoring)
        if (
            then_pe_d is not None
            and then_pe_d > _ZERO
            and now_pe_d is not None
            and now_pe_d > then_pe_d * Decimal("1.25")
            and now_g_d is not None
            and now_g_d <= (then_g_d if then_g_d is not None else _ZERO)
        ):
            reflection = (
                f"Stocks bought around this level in {period_label} were generally bought for growth acceleration. "
                f"Today, the multiple expanded ({then_pe_d:.1f}x ➔ {now_pe_d:.1f}x) while growth moderated. "
                "Does your holding thesis rely on further multiple expansion, or on business re-acceleration?"
            )
        elif (
            then_pe_d is not None
            and then_pe_d > _ZERO
            and now_pe_d is not None
            and now_pe_d < then_pe_d * Decimal("0.8")
        ):
            reflection = (
                f"Valuation has compressed significantly from {then_pe_d:.1f}x to {now_pe_d:.1f}x since {period_label}. "
                "Does the current price offer an attractive margin of safety, or has the core business thesis permanently impaired?"
            )
        else:
            reflection = (
                f"Given what is true today at ${c_price:.2f}, is this position worth holding at its current size, "
                f"independent of what it cost in {period_label}?"
            )

        return ThenVsNowSnapshot(
            is_held=is_held,
            period_label=period_label,
            then_date=then_date,
            now_date=now_date,
            then_price=_q2(t_price),
            now_price=_q2(c_price),
            then_pe=_q2(then_pe_d) if then_pe_d is not None else None,
            now_pe=_q2(now_pe_d) if now_pe_d is not None else None,
            then_growth_pct=_q2(then_g_d) if then_g_d is not None else None,
            now_growth_pct=_q2(now_g_d) if now_g_d is not None else None,
            what_was_true_then=then_desc,
            what_is_true_now=now_desc,
            thesis_reflection_question=reflection,
        )
