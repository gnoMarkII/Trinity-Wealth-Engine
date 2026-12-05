"""Financial Domain Calculations: Margins, Ratios, YoY Growth, and Summary Chart Points."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import math
from typing import Any, Optional
from tools.market.financials.domain.models import (
    FinancialCellDTO,
    FinancialPeriodDTO,
    FinancialRatioPointDTO,
    FinancialSummaryChartPointDTO,
)

_ZERO = Decimal("0")
_HUNDRED = Decimal("100")
_Q2 = Decimal("0.01")


def _to_dec(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool):
        return None
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _q2(val: Decimal) -> float:
    return float(val.quantize(_Q2, rounding=ROUND_HALF_UP))


def finite_or_none(val: Any) -> Optional[float]:
    """แปลงค่าตัวเลขเป็น float หรือ None หากเป็น NaN / Inf"""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def calc_yoy_growth(current_val: Optional[float], base_val: Optional[float]) -> Optional[float]:
    """คำนวณ YoY Growth % (คืน None เมื่อ base <= 0 หรือค่าติดลบที่ทำให้สับสน)"""
    curr_d = _to_dec(current_val)
    base_d = _to_dec(base_val)
    if curr_d is None or base_d is None:
        return None
    if base_d <= _ZERO or curr_d < _ZERO:
        return None
    try:
        pct = ((curr_d - base_d) / base_d) * _HUNDRED
        if not pct.is_finite():
            return None
        return _q2(pct)
    except (InvalidOperation, ZeroDivisionError):
        return None


def compute_ratios_and_charts(
    inc_periods: list[FinancialPeriodDTO],
    bs_periods: list[FinancialPeriodDTO],
    cf_periods: list[FinancialPeriodDTO],
) -> tuple[list[FinancialSummaryChartPointDTO], list[FinancialRatioPointDTO]]:
    """คำนวณ Summary Chart Points และ Financial Ratios สำหรับงวดต่างๆ"""
    chart_points: list[FinancialSummaryChartPointDTO] = []
    ratios_list: list[FinancialRatioPointDTO] = []

    inc_map = {p.period_key: p for p in inc_periods}
    bs_map = {p.period_key: p for p in bs_periods}
    cf_map = {p.period_key: p for p in cf_periods}

    all_keys = list(set(list(inc_map.keys()) + list(bs_map.keys()) + list(cf_map.keys())))

    def _get_date(k: str) -> str:
        return (
            inc_map.get(k, FinancialPeriodDTO(period_key="", fiscal_year=0, period_end_date="", period_kind="duration", form_type="")).period_end_date
            or bs_map.get(k, FinancialPeriodDTO(period_key="", fiscal_year=0, period_end_date="", period_kind="instant", form_type="")).period_end_date
            or cf_map.get(k, FinancialPeriodDTO(period_key="", fiscal_year=0, period_end_date="", period_kind="duration", form_type="")).period_end_date
            or ""
        )

    all_keys.sort(key=_get_date, reverse=True)

    for k in all_keys:
        p_inc = inc_map.get(k, FinancialPeriodDTO(period_key=k, fiscal_year=0, period_end_date=_get_date(k), period_kind="duration", form_type=""))
        p_bs = bs_map.get(k, FinancialPeriodDTO(period_key=k, fiscal_year=0, period_end_date=_get_date(k), period_kind="instant", form_type=""))
        p_cf = cf_map.get(k, FinancialPeriodDTO(period_key=k, fiscal_year=0, period_end_date=_get_date(k), period_kind="duration", form_type=""))

        p_date = _get_date(k)
        rev = p_inc.items.get("revenue", FinancialCellDTO()).value
        gp = p_inc.items.get("gross_profit", FinancialCellDTO()).value
        op_inc = p_inc.items.get("operating_income", FinancialCellDTO()).value
        net_inc = p_inc.items.get("net_income", FinancialCellDTO()).value
        calc_fcf = p_cf.items.get("calculated_free_cash_flow", FinancialCellDTO()).value or p_cf.items.get("free_cash_flow", FinancialCellDTO()).value
        rep_cell = p_cf.items.get("reported_free_cash_flow", FinancialCellDTO())
        rep_fcf = rep_cell.value if (rep_cell.source_type == "reported" and rep_cell.value is not None and abs(rep_cell.value) >= 1_000_000) else None
        curr_a = p_bs.items.get("current_assets", FinancialCellDTO()).value
        curr_l = p_bs.items.get("current_liabilities", FinancialCellDTO()).value
        tot_debt = p_bs.items.get("total_debt", FinancialCellDTO()).value
        tot_eq = p_bs.items.get("total_equity", FinancialCellDTO()).value
        equity = tot_eq if (tot_eq is not None and tot_eq > 0) else p_bs.items.get("stockholders_equity", FinancialCellDTO()).value

        rev_d = _to_dec(rev)
        gp_d = _to_dec(gp)
        op_inc_d = _to_dec(op_inc)
        net_inc_d = _to_dec(net_inc)
        calc_fcf_d = _to_dec(calc_fcf)
        curr_a_d = _to_dec(curr_a)
        curr_l_d = _to_dec(curr_l)
        tot_debt_d = _to_dec(tot_debt)
        equity_d = _to_dec(equity)

        # Margins (Decimal ROUND_HALF_UP)
        gm_pct = _q2((gp_d / rev_d) * _HUNDRED) if rev_d and gp_d is not None and rev_d > _ZERO else None
        om_pct = _q2((op_inc_d / rev_d) * _HUNDRED) if rev_d and op_inc_d is not None and rev_d > _ZERO else None
        nm_pct = _q2((net_inc_d / rev_d) * _HUNDRED) if rev_d and net_inc_d is not None and rev_d > _ZERO else None
        fcf_m_pct = _q2((calc_fcf_d / rev_d) * _HUNDRED) if rev_d and calc_fcf_d is not None and rev_d > _ZERO else None

        # Balance Sheet Ratios (Decimal ROUND_HALF_UP)
        curr_ratio = _q2(curr_a_d / curr_l_d) if curr_a_d is not None and curr_l_d and curr_l_d > _ZERO else None
        de_ratio = _q2(tot_debt_d / equity_d) if tot_debt_d is not None and equity_d and equity_d > _ZERO else None

        ratios_list.append(
            FinancialRatioPointDTO(
                period_key=k,
                period_end_date=p_date,
                gross_margin_pct=gm_pct,
                operating_margin_pct=om_pct,
                net_margin_pct=nm_pct,
                fcf_margin_pct=fcf_m_pct,
                debt_to_equity=de_ratio,
                current_ratio=curr_ratio,
            )
        )

        chart_points.append(
            FinancialSummaryChartPointDTO(
                period_key=k,
                date=p_date,
                revenue=rev,
                gross_profit=gp,
                operating_income=op_inc,
                net_income=net_inc,
                free_cash_flow=calc_fcf,
                calculated_free_cash_flow=calc_fcf,
                reported_free_cash_flow=rep_fcf,
                operating_margin_pct=om_pct,
                net_margin_pct=nm_pct,
            )
        )

    return chart_points, ratios_list
