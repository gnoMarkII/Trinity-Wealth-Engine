"""Single @tool ที่รวบรวม Equity Quant Signals ทั้งหมดแบบ deterministic — ผูกกับ equity_quant agent
ตัวเดียว มิเรอร์ evaluate_macro_matrix (tools/macro/evaluation.py) ที่เป็น tool เดียวของ macro_quant

ไม่มี field ตัวเลขไหนใน output มาจากการตัดสินใจของ LLM — LLM ที่ผูกกับ tool นี้มีหน้าที่แค่ตีความ
ticker/market จาก instruction แล้วส่งต่อผลลัพธ์ดิบกลับไปเท่านั้น (ดู prompts/skills/equity_quant/SKILL.md)
"""
import math
from decimal import Decimal, InvalidOperation
from datetime import date, datetime, timezone
from typing import Literal, Optional

from langchain_core.tools import tool

from core.logger import get_logger
from schemas.micro_quant_schemas import QuantSignals, ReverseDCFResult
from tools.market.financial_autopsy import calculate_piotroski_f_score, lasting_operating_income
from core.equity_analytics.erp_policy import us_erp_policy
from core.equity_analytics.industry_betas import bottom_up_beta
from tools.market.industry_beta_map import resolve_damodaran_industry
from tools.market.company_data.yearly_margins import cycle_margin
from tools.market.quant_engine import compute_growth_rates, compute_amihud_illiquidity_20d_with_metadata
from tools.market.quant_scoring import (
    compute_value_score,
    compute_quality_score,
    compute_momentum_score,
    compute_price_target_outlook,
    compute_growth_score,
    compute_dividend_score,
    compute_solvency_score,
    compute_trading_liquidity,
    compute_composite_score,
    compute_composite_score_waterfall,
    compute_fcf_quality_score,
    compute_debt_quality_score,
    compute_net_shareholder_yield,
)
from core.equity_analytics.cash_earnings import amortization_addback_pct, fcf_after_sbc, operating_invested_capital
from core.equity_analytics.sector_policy import is_balance_sheet_business, is_managed_care
from core.equity_analytics.dupont_accrual import (
    compute_dupont_3factor,
    compute_sloan_accrual_ratio,
)
from core.equity_analytics.signal_audit import audit_signal_maturity
from tools.market.consensus_engine import compute_horizon_matched_expectation_gap
from tools.market.peer_valuation import compute_peer_relative_score
from tools.market.earnings_momentum import compute_earnings_revision_score
from tools.market.dcf_valuation import (
    capm_erp_pct,
    compute_dcf_valuation,
    derive_dcf_result,
    compute_institutional_reverse_dcf,
    is_dcf_excluded_sector,
)
from tools.market.sector_kpi_engine import compute_sector_kpis
from tools.market.equity_analysis.inputs import fetch_company, fetch_prices, fetch_surroundings
from tools.market.equity_analysis.numbers import to_dec, to_float, two_decimals
from tools.market.equity_analysis.basis import work_out_basis
from tools.market.equity_rules_engine import compute_deterministic_scorecard

log = get_logger(__name__)

# Below this |correlation| a daily regression beta is noise (R^2 < 9 %): use a bottom-up beta.
LOW_BETA_CORRELATION = 0.30


def _newest_quarter_growth(info: dict, from_accounts: Optional[dict]) -> Optional[dict]:
    """Growth of the latest quarters. Yahoo's quarterly accounts can be a quarter behind its own summary, or have
    gaps; then the growth of the one newest quarter comes from the summary."""
    newest, revenue, income = (info.get(k) for k in ("mostRecentQuarter", "revenueGrowth", "earningsQuarterlyGrowth"))
    if not newest or revenue is None:
        return from_accounts
    ended = datetime.fromtimestamp(newest, timezone.utc).date()
    if from_accounts and (ended - date.fromisoformat(from_accounts["period_end"])).days <= 20:
        return from_accounts
    return {
        "revenue_growth_yoy_pct": round(revenue * 100, 2),
        "net_income_growth_yoy_pct": None if income is None else round(income * 100, 2),
        "quarters": 1,
        "period_end": ended.isoformat(),
    }


def _ma_cross_label(ma50: Optional[float], ma200: Optional[float]) -> Optional[str]:
    if ma50 is None or ma200 is None:
        return None
    # A state (MA50 above/below MA200), not the crossing event itself.
    return "ma50_above_ma200" if ma50 > ma200 else "ma50_below_ma200"


@tool
def compute_equity_quant_signals(ticker: str, market: Literal["TH", "US"] = "US") -> str:
    """คำนวณ Quant Signals ของหุ้นรายตัวแบบ deterministic ทั้งหมด — 5 Pillars: Value/Quality/Growth/
    Momentum/Dividend (รวมเป็น Composite Score เดียว) บวก Solvency (Risk Gate แยก) และ Trading Liquidity

    [Usage/When to use]
    ใช้เมื่อต้องการวิเคราะห์เชิงปริมาณของหุ้นรายตัว 1 ตัวแบบสถาบัน — ครอบคลุมการประเมินมูลค่า (Value),
    คุณภาพกิจการ (Quality), การเติบโต (Growth), โมเมนตัมราคา (Momentum), ปันผล (Dividend),
    ความแข็งแรงทางการเงิน (Solvency), สภาพคล่องการซื้อขาย (Trading Liquidity), ความผันผวน
    (Beta/Volatility/MDD) และเป้าหมายราคานักวิเคราะห์ (Upside/Downside) — ทุกค่าคำนวณจาก Python
    ล้วนๆ ไม่มีการประเมินเชิงอัตวิสัย

    [Caution]
    - ค่าที่เป็น None หมายถึงข้อมูลไม่พอ/ไม่มีจริงจาก Yahoo Finance (พบบ่อยกับหุ้นไทยที่ไม่มี
      analyst target price) หรือหุ้นเพิ่ง IPO ที่มีราคาย้อนหลังไม่ถึง 45 วันทำการ — ห้ามเดาแทนค่า None
    - momentum_score วัด 'ความแรงของโมเมนตัมขาขึ้นเชิงเทคนิค' (momentum-chasing) ไม่ใช่คำแนะนำซื้อ
    - dividend_score สูงอาจเป็น 'Value Trap' (ราคาร่วงหนักทำให้ yield ดูสูงลวงตา) ต้องดู payout_ratio ประกอบ
    - solvency_score เป็น Risk Gate แยก ไม่ถูกรวมใน composite_score — ต้องพิจารณาเป็นตัวชี้วัดความเสี่ยง
      leverage แยกต่างหากเสมอ ไม่ใช่ตัวชี้วัดผลตอบแทน
    - adtv_local_currency เป็นสกุลเงินท้องถิ่น (THB สำหรับ TH, USD สำหรับ US) ห้ามเทียบข้าม market ตรงๆ
    - Beta ของหุ้นไทยเทียบกับ ^SET.BK (SET Index; ถ้าไม่มีราคาย้อนหลังใช้ TDEX.BK แทนพร้อม flag) ส่วนหุ้นสหรัฐฯ เทียบกับ ^GSPC (S&P 500)
    - peer_relative_score เทียบ P/E กับ peer ใน sector เดียวกัน (US เท่านั้นตอนนี้) เป็น Contextual
      ไม่รวมใน composite_score — ต้องมี peer ที่ดึงข้อมูลสำเร็จ ≥2 ตัวถึงจะคำนวณได้
    - price_percentile_5y เป็น percentile ของ 'ราคา' ไม่ใช่ Valuation Multiple — Contextual เท่านั้น
    - earnings_momentum_score มาจากการปรับประมาณการกำไรของนักวิเคราะห์ 30 วันล่าสุด — Contextual เท่านั้น
    - คืนค่าเป็น JSON string ของ QuantSignals — ส่งต่อกลับไปตรงๆ ห้ามแก้ไขตัวเลขในนั้น

    Args:
        ticker (str): Ticker symbol เช่น 'AAPL', 'PTT' (ห้ามมี .BK suffix — ระบบจะเติมให้)
        market (Literal["TH","US"]): 'TH' สำหรับหุ้นไทย (SET) หรือ 'US' สำหรับหุ้นอเมริกา (default)

    Returns:
        str: JSON string ของ EquityQuantSignals ที่คำนวณแบบ deterministic หรือข้อความ Error.
    """
    try:
        company = fetch_company(ticker, market)
        prices = fetch_prices(company)
        basis = work_out_basis(company, prices)
        around = fetch_surroundings(company, prices, basis.info, basis.price, basis.judged_pe)

        amihud_meta = compute_amihud_illiquidity_20d_with_metadata(
            prices.year,
            currency="THB" if market == "TH" else "USD",
        )
        amihud_illiquidity_20d = amihud_meta["value"]

        value_score, value_flag = compute_value_score(
            basis.judged_pe, *((basis.pb, basis.ev_ebitda) if basis.may_judge_price else (None, None)),
            # Bank P/E 7-18 and P/B bands do not fit fee-based networks/exchanges: use the general bands.
            sector=None if basis.asset_light else basis.sector, market=market,
        )

        margin_raw = basis.info.get("profitMargins")
        profit_margin_pct = margin_raw * 100 if margin_raw is not None else None
        fcf_debt_ratio = None
        if basis.latest and not basis.is_lender:
            fcf_debt = basis.latest.total_debt if basis.currency_blocked else basis.total_debt
            if basis.latest.free_cash_flow is not None and fcf_debt:
                fcf_debt_ratio = basis.latest.free_cash_flow / fcf_debt
        quality_score, quality_flag = compute_quality_score(basis.roe_pct, profit_margin_pct, fcf_debt_ratio)

        growth_rates, growth_flags = compute_growth_rates(basis.periods)
        # Score on the freshest exact YoY: latest 2-4 quarters vs the same quarters a year earlier
        # when Yahoo has them (it rarely has the 8 quarters a full TTM-vs-TTM needs); else annual.
        recent_growth = _newest_quarter_growth(basis.info, getattr(basis.autopsy, "trailing_quarters_growth", None) if basis.autopsy else None)
        use_recent_growth = False
        if isinstance(recent_growth, dict) and recent_growth.get("revenue_growth_yoy_pct") is not None:
            if (recent_growth.get("quarters") or 0) >= 2:
                use_recent_growth = True
            else:
                # One quarter is noisy: only worth it when the annual figure is over ~6 months stale.
                try:
                    recent_end = datetime.strptime(str(recent_growth.get("period_end"))[:10], "%Y-%m-%d")
                    if basis.periods and basis.periods[0].fiscal_period_end:
                        annual_end = datetime.strptime(str(basis.periods[0].fiscal_period_end)[:10], "%Y-%m-%d")
                        use_recent_growth = (recent_end - annual_end).days > 180
                    else:
                        use_recent_growth = True
                except (TypeError, ValueError):
                    use_recent_growth = False
        if use_recent_growth:
            growth_basis = f"trailing_{recent_growth.get('quarters')}q_yoy"
            growth_score, growth_score_flag = compute_growth_score(
                recent_growth["revenue_growth_yoy_pct"], recent_growth.get("net_income_growth_yoy_pct")
            )
        else:
            growth_basis = "annual_reported"
            growth_score, growth_score_flag = compute_growth_score(
                growth_rates["revenue_growth_yoy_pct"], growth_rates["net_income_growth_yoy_pct"]
            )

        if prices.technicals_quality is not None and not prices.technicals_quality.is_valid:
            rsi_14 = None
            macd_signal = None
            ma_cross = None
        else:
            rsi_14 = prices.technicals.get("rsi_14") if prices.technicals else None
            macd_signal = prices.technicals.get("macd_signal") if prices.technicals else None
            ma_cross = _ma_cross_label(basis.info.get("fiftyDayAverage"), basis.info.get("twoHundredDayAverage"))
        momentum_score, momentum_flag = compute_momentum_score(rsi_14, macd_signal, ma_cross)

        # Payout must cover the same trailing window as the TTM dividend yield; annual only as fallback.
        ttm_payout = basis.autopsy.ttm_period.payout_ratio_pct if (basis.autopsy and getattr(basis.autopsy, "ttm_period", None)) else None
        payout_ratio_pct = ttm_payout if ttm_payout is not None else (
            basis.periods[0].payout_ratio_pct if basis.periods else None
        )
        if payout_ratio_pct is None and (basis.dividend_yield_pct == 0.0 or basis.dividend_yield == 0.0):
            payout_ratio_pct = 0.0
        dividend_score, dividend_flag = compute_dividend_score(basis.dividend_yield_pct, payout_ratio_pct)

        de_ratio_pct = to_float(basis.facts.debt_to_equity_pct)
        current_ratio = basis.info.get("currentRatio")
        solvency_score, solvency_flag = compute_solvency_score(de_ratio_pct, current_ratio)

        upside_pct, downside_pct = compute_price_target_outlook(
            basis.price,
            target_mean=basis.info.get("targetMeanPrice"),
            target_high=basis.info.get("targetHighPrice"),
            target_low=basis.info.get("targetLowPrice"),
        )

        adtv_local_currency, liquidity_flag = compute_trading_liquidity(
            basis.info.get("averageVolume"), basis.info.get("averageVolume10Day"), basis.price, market
        )

        composite_score, composite_flag = compute_composite_score(
            value_score, quality_score, growth_score, momentum_score, dividend_score
        )
        composite_score_waterfall = compute_composite_score_waterfall(
            value_score, quality_score, growth_score, momentum_score, dividend_score
        )

        # Peer/Sector Relative Valuation — Contextual เท่านั้น ไม่รวมใน composite_score
        peer_relative_score, pe_vs_peer_avg_pct, peer_count, peer_flag = compute_peer_relative_score(basis.judged_pe, around.peers)


        # Earnings Momentum & Revisions — Contextual เท่านั้น ไม่รวมใน composite_score
        eps_revision_net_30d, eps_estimate_change_30d_pct, earnings_momentum_score, revision_score_flag = (
            compute_earnings_revision_score(around.revisions)
        )

        # Cash Flow & Capital Quality

        # Prioritize rolling 4-quarter TTM FCF over stale vendor attributes
        fcf_raw = (basis.trailing.free_cash_flow if (basis.trailing and basis.trailing.free_cash_flow is not None) else None) or basis.info.get("freeCashflow") or (basis.latest.free_cash_flow if basis.latest else None)
        fcf_yield_pct = round((fcf_raw / basis.market_cap) * 100.0, 2) if (not basis.currency_blocked and fcf_raw is not None and basis.market_cap is not None and basis.market_cap > 0) else None
        
        # FCF Margin & OCF/NI: Prioritize consistent TTM period from autopsy
        if basis.trailing and basis.trailing.free_cash_flow is not None and basis.trailing.total_revenue and basis.trailing.total_revenue > 0:
            fcf_margin_pct = round((basis.trailing.free_cash_flow / basis.trailing.total_revenue) * 100.0, 2)
            fcf_margin_basis = "ttm"
        else:
            fcf_margin_basis = "annual_reported" if (basis.latest and basis.latest.free_cash_flow is not None) else "provider_mixed"
            # With an unusable currency basis only same-period statement pairs are comparable.
            fcf_period_val = basis.latest.free_cash_flow if (basis.latest and basis.latest.free_cash_flow is not None) else (None if basis.currency_blocked else fcf_raw)
            rev_period_val = basis.latest.total_revenue if (basis.latest and basis.latest.total_revenue is not None) else (None if basis.currency_blocked else basis.info.get("totalRevenue"))
            fcf_margin_pct = round((fcf_period_val / rev_period_val) * 100.0, 2) if (fcf_period_val is not None and rev_period_val is not None and rev_period_val > 0) else None

        # FCF CAGR 3Y
        fcf_cagr_3y = None
        if basis.periods and len(basis.periods) >= 4:
            fcf_latest = basis.periods[0].free_cash_flow
            fcf_3y_ago = basis.periods[3].free_cash_flow
            if fcf_latest is not None and fcf_3y_ago is not None and fcf_latest > 0 and fcf_3y_ago > 0:
                fcf_cagr_3y = round((((fcf_latest / fcf_3y_ago) ** (1.0 / 3.0)) - 1.0) * 100.0, 2)

        ocf_raw = (basis.trailing.operating_cash_flow if (basis.trailing and basis.trailing.operating_cash_flow is not None) else None) or basis.info.get("operatingCashflow") or (basis.latest.operating_cash_flow if basis.latest else None)
        if basis.trailing and basis.trailing.operating_cash_flow is not None and basis.trailing.net_income and basis.trailing.net_income > 0:
            ocf_to_net_income = round(basis.trailing.operating_cash_flow / basis.trailing.net_income, 2)
        else:
            ocf_period_val = basis.latest.operating_cash_flow if (basis.latest and basis.latest.operating_cash_flow is not None) else ocf_raw
            net_inc_period_val = basis.latest.net_income if (basis.latest and basis.latest.net_income is not None) else None
            ocf_to_net_income = round(ocf_period_val / net_inc_period_val, 2) if (ocf_period_val is not None and net_inc_period_val is not None and net_inc_period_val > 0) else None

        net_debt_ebitda = round((basis.total_debt - basis.cash) / basis.ebitda, 2) if (basis.total_debt is not None and basis.cash is not None and basis.ebitda is not None and basis.ebitda > 0) else None

        # GAAP Operating Income (prioritized over vendor EBIT)
        op_income_val = (basis.latest.operating_income if (basis.latest and basis.latest.operating_income is not None) else None) or (basis.latest.ebit if basis.latest else None)
        ebit_val = basis.latest.ebit if basis.latest else None
        tax_exp = basis.latest.tax_expense if basis.latest else None
        pretax_inc = basis.latest.income_before_tax if basis.latest else None

        interest_coverage = round(basis.interest_period_ebit / basis.interest_expense, 2) if (basis.interest_period_ebit is not None and basis.interest_expense is not None and basis.interest_expense > 0) else None

        # Effective Tax Rate Formula (Outlier Guard: normalize one-off distortions outside 5%-35%)
        tax_policy_flag: Optional[str] = None
        statutory_tax = 0.21 if market == "US" else 0.20
        if tax_exp is not None and pretax_inc is not None and pretax_inc > 0:
            raw_eff_tax = tax_exp / pretax_inc
            if 0.05 <= raw_eff_tax <= 0.35:
                tax_rate = raw_eff_tax
            else:
                tax_rate = statutory_tax
                tax_policy_flag = "tax_policy:normalized_statutory"
        else:
            tax_rate = statutory_tax

        # ROIC Formula: NOPAT / Invested Capital using GAAP Operating Income
        roic_pct = None
        roic_operating_pct = None
        tot_eq = (basis.latest.stockholders_equity if basis.latest else None) or basis.info.get("totalStockholderEquity") or basis.info.get("stockholderEquity")
        # ROIC mixes statement income with info debt/cash, so it needs a usable currency basis.
        # Invested capital comes from the same fiscal year-end as the operating income; current
        # provider debt/cash is used only when that balance sheet is incomplete.
        if basis.latest and basis.latest.total_debt is not None and basis.latest.stockholders_equity is not None and basis.latest.cash_and_equivalents is not None:
            roic_debt = basis.latest.total_debt_with_leases if basis.latest.total_debt_with_leases is not None else basis.latest.total_debt
            roic_eq, roic_cash = basis.latest.stockholders_equity, basis.latest.cash_and_equivalents
        else:
            roic_debt, roic_eq, roic_cash = basis.total_debt, tot_eq, basis.cash
        if op_income_val is not None and not basis.currency_blocked:
            nopat = op_income_val * (1.0 - tax_rate)
            if roic_debt is not None and roic_eq is not None and roic_cash is not None:
                inv_cap = roic_debt + roic_eq - roic_cash
                if inv_cap > 0:
                    roic_pct = round((nopat / inv_cap) * 100.0, 2)
                elif basis.latest and basis.latest.total_assets and basis.latest.current_liabilities:
                    # Net Cash Tech Company: Use Operating Invested Capital (Total Assets - Current Liabilities)
                    op_inv_cap = basis.latest.total_assets - basis.latest.current_liabilities
                    if op_inv_cap > 0:
                        roic_pct = round((nopat / op_inv_cap) * 100.0, 2)
            elif tot_eq is not None and tot_eq > 0:
                roic_pct = round((nopat / tot_eq) * 100.0, 2)
            # Organic growth earns on operating capital: goodwill and acquired intangibles are the
            # price of past acquisitions, so ROIC including them understates the return on new
            # capital and g / ROIC eats most of a serial acquirer's NOPAT. Same-year EBITA
            # (operating income + acquired-intangible amortisation) is the matching numerator.
            if basis.latest and (basis.latest.goodwill or basis.latest.other_intangible_assets):
                # When acquired intangibles exceed the remaining book capital (ROP-style roll-ups),
                # excluding them leaves nothing to divide by; fall back to excluding goodwill only.
                op_capital = operating_invested_capital(
                    to_dec(roic_debt), to_dec(roic_eq), to_dec(roic_cash),
                    to_dec(basis.latest.goodwill), to_dec(basis.latest.other_intangible_assets),
                ) or operating_invested_capital(
                    to_dec(roic_debt), to_dec(roic_eq), to_dec(roic_cash), to_dec(basis.latest.goodwill),
                )
                amort_annual = basis.latest.amortization_of_intangibles or 0.0
                if op_capital is not None:
                    ebita_nopat = Decimal(str(op_income_val + amort_annual)) * (Decimal("1") - Decimal(str(tax_rate)))
                    roic_operating_pct = float((ebita_nopat / op_capital * Decimal("100")).quantize(Decimal("0.01")))
        # Reverse DCF reinvestment (g / ROIC) uses ROIC on operating capital when the balance sheet
        # has it; the reported roic_pct stays the all-in figure for quality scoring and display.
        reinvestment_roic_pct = roic_operating_pct if roic_operating_pct is not None else roic_pct
        roic_basis_flag = "roic_operating_capital_reinvestment:dcf" if roic_operating_pct is not None else None
        if is_managed_care(basis.info.get("industry")):
            # Premium growth needs statutory capital: with goodwill removed, operating capital is
            # near zero (ELV ROIC ~680 %) and growth would look free. Price it on ROE instead.
            if basis.roe_pct is not None and basis.roe_pct > 0:
                reinvestment_roic_pct = round(basis.roe_pct, 2)
                roic_basis_flag = "reinvestment_on_regulatory_equity:dcf"
            else:
                roic_basis_flag = "regulatory_equity_roe_unavailable:dcf"

        # Lenders: deposits/loans run through operating cash flow and debt is raw material, so FCF,
        # OCF/NI and ROIC say nothing about a bank or insurer. Drop them instead of scoring noise.
        financials_flags: list[str] = []
        if basis.is_lender:
            fcf_yield_pct = fcf_margin_pct = fcf_cagr_3y = ocf_to_net_income = roic_pct = roic_operating_pct = None
            financials_flags.append("fcf_metrics_not_applicable:financials")
        fcf_quality_score, fcf_q_flag = compute_fcf_quality_score(fcf_yield_pct, ocf_to_net_income)
        if financials_flags:
            fcf_q_flag = None
        debt_quality_score, debt_q_flag = compute_debt_quality_score(interest_coverage, net_debt_ebitda)

        # DCF Valuation Engine
        fcf_per_share = (fcf_raw / basis.shares) if (fcf_raw is not None and basis.shares is not None and basis.shares > 0) else 0.0

        # D&A from the same period as the EBIT below (TTM when TTM EBIT exists).
        ttm_ebit_present = bool(basis.trailing and (basis.trailing.operating_income is not None or basis.trailing.ebit is not None))
        dcf_depreciation = (
            basis.trailing.depreciation if ttm_ebit_present else (basis.latest.depreciation if basis.latest else None)
        )
        ttm_operating_income = lasting_operating_income(basis.autopsy) if basis.autopsy else None
        dcf_ebit = (
            float(ttm_operating_income)
            if (basis.trailing and basis.trailing.operating_income is not None)
            else (
                float(basis.trailing.ebit)
                if (basis.trailing and basis.trailing.ebit is not None)
                else op_income_val
            )
        )

        # Cost-of-equity beta: a regression beta that barely co-moves with the index carries no
        # information, so US names with |correlation| < 0.30 (or no beta) use a bottom-up beta.
        ke_beta_override: Optional[float] = None
        beta_basis_flags: list[str] = []
        beta_basis: dict[str, str] = {"beta_source": "blume_regression", "beta_benchmark": prices.benchmark}
        beta_corr = prices.beta_quality.correlation if prices.beta_quality is not None else None
        if beta_corr is not None:
            beta_basis["beta_correlation"] = str(beta_corr)
        low_corr = beta_corr is not None and abs(beta_corr) < LOW_BETA_CORRELATION
        if low_corr:
            beta_basis_flags.append("beta_low_correlation:beta")
        if market == "US" and (low_corr or prices.beta is None):
            sector_label = basis.info.get("sector")
            dmd_industry, match_level = resolve_damodaran_industry(basis.info.get("industry"), sector_label)
            mcap_for_de = basis.market_cap if (basis.market_cap and basis.market_cap > 0) else None
            if basis.is_lender:
                pass  # lenders: debt is operating raw material, Hamada relevering does not apply
            elif dmd_industry is None or mcap_for_de is None:
                beta_basis_flags.append("industry_beta_unmapped:dcf")
            else:
                de_ratio = Decimal(str(basis.total_debt or 0.0)) / Decimal(str(mcap_for_de))
                bu = bottom_up_beta(dmd_industry, de_ratio, Decimal(str(tax_rate)))
                if bu is not None:
                    ke_beta_override = float(bu.levered_beta)
                    beta_basis_flags.append("bottom_up_beta:dcf")
                    if bu.is_stale:
                        beta_basis_flags.append("industry_beta_stale:dcf")
                    beta_basis.update({
                        "beta_source": f"bottom_up_{match_level}",
                        "beta_industry": dmd_industry,
                        "cost_of_equity_beta": str(bu.levered_beta),
                        "beta_unlevered": str(bu.unlevered_beta),
                        "beta_debt_to_equity": str(de_ratio.quantize(Decimal("0.01"))),
                    })

        # Thai FCFF DCFs are switched off: with a ~2 % THB risk-free rate WACC - g is only ~2.5-3 %,
        # so terminal value dominates and every name reads deeply undervalued. Lenders/REITs keep
        # their P/BV alternative valuation; everyone else falls back to the multiples value score.
        th_dcf_disabled = market == "TH" and not is_dcf_excluded_sector(basis.sector)

        # Net Shareholder Yield (Dividend + Buyback - Dilution)
        latest_sh = (basis.periods[0].shares_outstanding if basis.periods else None) or basis.shares
        prev_sh = (basis.periods[1].shares_outstanding if (basis.autopsy and len(basis.periods) >= 2) else None)
        net_buyback_yield_pct, net_shareholder_yield_pct, dilution_flag = compute_net_shareholder_yield(
            basis.dividend_yield_pct, latest_sh, prev_sh
        )

        # Declarative Sector KPIs
        sector_kpis_summary = compute_sector_kpis(
            "" if basis.asset_light else (basis.sector or ""),
            basis.periods,
            industry=basis.info.get("industry"),
            ttm_period=basis.trailing,
        )
        sector_kpis_dict = sector_kpis_summary.model_dump() if sector_kpis_summary else None

        # DuPont 3-Factor & Sloan Accrual Analysis (period-consistent & non-silent error reporting)
        dupont_dict = None
        sloan_dict = None
        dupont_sloan_flags: list[str] = []
        dupont_basis = "unavailable_missing_inputs"
        sloan_basis = "unavailable_missing_inputs"
        if basis.periods:
            dp_p0 = next(
                (
                    cand
                    for cand in basis.periods
                    if getattr(cand, "net_income", None) is not None
                    and getattr(cand, "total_revenue", None) is not None
                    and getattr(cand, "total_assets", None) is not None
                    and getattr(cand, "stockholders_equity", None) is not None
                ),
                basis.periods[0],
            )
            dp_p0_type = getattr(dp_p0, "period_type", None)
            dp_p0_end = str(getattr(dp_p0, "fiscal_period_end", "") or "")
            ni = getattr(dp_p0, "net_income", None)
            rev = getattr(dp_p0, "total_revenue", None)
            ta0 = getattr(dp_p0, "total_assets", None)
            eq0 = getattr(dp_p0, "stockholders_equity", None)

            if ni is not None and rev is not None and ta0 is not None and eq0 is not None:
                try:
                    dp = compute_dupont_3factor(
                        net_income=Decimal(str(ni)),
                        revenue=Decimal(str(rev)),
                        total_assets=Decimal(str(ta0)),
                        stockholders_equity=Decimal(str(eq0)),
                    )
                    if dp is None:
                        dupont_sloan_flags.append("dupont_unavailable:non_positive_denominator")
                        dupont_basis = "unavailable_non_positive_denominator"
                    else:
                        dupont_dict = {
                            "net_profit_margin_pct": float(dp.net_profit_margin_pct),
                            "asset_turnover": float(dp.asset_turnover),
                            "equity_multiplier": float(dp.equity_multiplier),
                            "roe_pct": float(dp.roe_pct),
                            "closure_error": float(dp.closure_error),
                            "internal_closure_error": float(dp.internal_closure_error),
                            "published_roe_reconstructed_pct": float(dp.published_roe_reconstructed_pct),
                            "is_published_reconciled": dp.is_published_reconciled,
                            "fiscal_period_end": dp_p0_end or None,
                            "period_type": dp_p0_type or None,
                        }
                        dupont_basis = f"{dp_p0_type or 'unknown'}:{dp_p0_end or 'unknown'}"
                        if not dp.is_published_reconciled:
                            dupont_sloan_flags.append("dupont_display_reconciliation_gap:quality")
                except (InvalidOperation, ValueError, TypeError) as exc:
                    log.warning("DuPont calculation failed for %s: %s", company.provider_symbol, exc)
                    dupont_sloan_flags.append("dupont_calculation_failed:quality")
                    dupont_basis = "calculation_failed"

            sl_idx = next(
                (
                    idx
                    for idx, cand in enumerate(basis.periods)
                    if getattr(cand, "net_income", None) is not None
                    and getattr(cand, "operating_cash_flow", None) is not None
                    and getattr(cand, "total_assets", None) is not None
                ),
                0,
            )
            sl_p0 = basis.periods[sl_idx]
            sl_p0_type = getattr(sl_p0, "period_type", None)
            sl_p0_end = str(getattr(sl_p0, "fiscal_period_end", "") or "")
            sl_p1 = None
            for cand in basis.periods[sl_idx + 1 :]:
                c_type = getattr(cand, "period_type", None)
                c_end = str(getattr(cand, "fiscal_period_end", "") or "")
                if (sl_p0_type or c_type) and c_type != sl_p0_type:
                    continue
                if sl_p0_end and c_end and c_end >= sl_p0_end:
                    continue
                if getattr(cand, "total_assets", None) is None:
                    continue
                sl_p1 = cand
                break

            sl_ni = getattr(sl_p0, "net_income", None)
            ocf = getattr(sl_p0, "operating_cash_flow", None)
            sl_ta0 = getattr(sl_p0, "total_assets", None)
            ta1 = getattr(sl_p1, "total_assets", None) if sl_p1 else None

            sloan_not_applicable = is_balance_sheet_business(basis.sector, company.raw_symbol)
            if sloan_not_applicable:
                # Lenders' operating cash flow swings with loan and deposit flows: accruals mean nothing.
                dupont_sloan_flags.append("sloan_not_applicable:financials")
                sloan_basis = "not_applicable_balance_sheet_sector"
            elif sl_ni is not None and ocf is not None and sl_ta0 is not None:
                try:
                    sl = compute_sloan_accrual_ratio(
                        net_income=Decimal(str(sl_ni)),
                        operating_cash_flow=Decimal(str(ocf)),
                        total_assets_current=Decimal(str(sl_ta0)),
                        total_assets_prior=Decimal(str(ta1)) if ta1 is not None else None,
                    )
                    if sl is None:
                        dupont_sloan_flags.append("sloan_unavailable:non_positive_assets")
                        sloan_basis = "unavailable_non_positive_assets"
                    else:
                        sloan_dict = {
                            "sloan_accrual_ratio": float(sl.sloan_accrual_ratio),
                            "raw_sloan_accrual_ratio": (
                                float(sl.raw_sloan_accrual_ratio)
                                if sl.raw_sloan_accrual_ratio is not None
                                else float(sl.sloan_accrual_ratio)
                            ),
                            "earnings_quality_rating": sl.earnings_quality_rating,
                            "assets_basis": sl.assets_basis,
                            "interpretation": sl.interpretation,
                            "fiscal_period_end": sl_p0_end or None,
                            "period_type": sl_p0_type or None,
                            "prior_fiscal_period_end": str(getattr(sl_p1, "fiscal_period_end", "") or "") or None if sl_p1 else None,
                        }
                        sloan_basis = f"{sl.assets_basis}:{sl_p0_type or 'unknown'}:{sl_p0_end or 'unknown'}"
                except (InvalidOperation, ValueError, TypeError) as exc:
                    log.warning("Sloan accrual calculation failed for %s: %s", company.provider_symbol, exc)
                    dupont_sloan_flags.append("sloan_calculation_failed:quality")
                    sloan_basis = "calculation_failed"

        # -------------------------------------------------------------
        # Institutional 4-Pillar Integration
        # -------------------------------------------------------------
        # 1. Piotroski F-Score
        sector_name = basis.sector
        piotroski_breakdown = calculate_piotroski_f_score(basis.periods, sector=sector_name, ticker=company.raw_symbol)

        # 2. Reported EBIT Margin & Base Revenue Extraction (Harmonized to TTM Run-rate)
        margin_flags: List[str] = []

        if basis.trailing and basis.trailing.total_revenue and basis.trailing.total_revenue > 0:
            rev_base = float(basis.trailing.total_revenue)
            base_revenue_period_type = "ttm"
        else:
            ttm_rev = basis.info.get("totalRevenue")
            ann_rev = basis.latest.total_revenue if (basis.latest and basis.latest.total_revenue) else None
            if ttm_rev is not None and ttm_rev > 0:
                rev_base = float(ttm_rev)
                base_revenue_period_type = "ttm"
            elif ann_rev is not None and ann_rev > 0:
                rev_base = float(ann_rev)
                base_revenue_period_type = "annual"
            else:
                rev_base = 0.0
                base_revenue_period_type = "unknown"

        # Prioritize true SEC GAAP Operating Margin from ttm_p (32.44%)
        if basis.trailing and basis.trailing.operating_income is not None and basis.trailing.total_revenue and basis.trailing.total_revenue > 0:
            reported_ebit_margin_pct = round((ttm_operating_income / basis.trailing.total_revenue) * 100.0, 2)
            margin_source_tier = "filing_authoritative"
            margin_period_type = "ttm"
            margin_fiscal_period = "TTM (GAAP 10-Q)"
            if ttm_operating_income != basis.trailing.operating_income:
                margin_fiscal_period = "TTM (GAAP 10-Q ไม่รวมกำไรครั้งเดียว)"
        elif base_revenue_period_type == "ttm" and basis.info.get("operatingMargins") is not None:
            reported_ebit_margin_pct = round(basis.info["operatingMargins"] * 100.0, 2)
            margin_source_tier = "primary_best_effort"
            margin_period_type = "ttm"
            margin_fiscal_period = "TTM"
        elif basis.latest and basis.latest.operating_income is not None and basis.latest.total_revenue and basis.latest.total_revenue > 0:
            reported_ebit_margin_pct = round((basis.latest.operating_income / basis.latest.total_revenue) * 100.0, 2)
            margin_source_tier = basis.latest.source_tier or (basis.autopsy.source_tier if basis.autopsy else None) or "unknown"
            margin_period_type = basis.latest.period_type or "unknown"
            margin_fiscal_period = basis.latest.fiscal_period_end or "FY"
        elif basis.latest and basis.latest.ebit is not None and basis.latest.total_revenue and basis.latest.total_revenue > 0:
            reported_ebit_margin_pct = round((basis.latest.ebit / basis.latest.total_revenue) * 100.0, 2)
            margin_source_tier = basis.latest.source_tier or (basis.autopsy.source_tier if basis.autopsy else None) or "unknown"
            margin_period_type = basis.latest.period_type or "unknown"
            margin_fiscal_period = basis.latest.fiscal_period_end or "FY"
            if margin_source_tier == "unknown":
                margin_flags.append("unknown_financial_source_tier:dcf")
            if margin_period_type == "unknown":
                margin_flags.append("unknown_financial_period_type:dcf")
        elif basis.info.get("operatingMargins") is not None:
            reported_ebit_margin_pct = round(basis.info["operatingMargins"] * 100.0, 2)
            margin_source_tier = "fallback"
            margin_period_type = "ttm"
            margin_fiscal_period = "TTM"
            margin_flags.append("operating_margin_proxy:dcf")
        else:
            reported_ebit_margin_pct = None
            margin_source_tier = None
            margin_period_type = None
            margin_fiscal_period = None
            margin_flags.append("missing_operating_margin:dcf")

        # 3. 5-Year Explicit DCF & True Reverse DCF Solver
        from schemas.micro_quant_schemas import HistoricalFinancialItem
        historical_3y: list[HistoricalFinancialItem] = []
        if basis.periods:
            ann_periods = [p for p in basis.periods if getattr(p, "period_type", "") == "annual"]
            recent_ann = sorted(ann_periods[:3], key=lambda x: str(x.fiscal_period_end or ""))
            for idx, p in enumerate(recent_ann):
                r = float(p.total_revenue or 0.0)
                raw_eb = p.operating_income if p.operating_income is not None else p.ebit
                if raw_eb is None:
                    continue
                eb = float(raw_eb)
                m = round((eb / r * 100.0), 2) if r > 0 else 0.0
                fy = (p.fiscal_period_end[:4] + "A") if p.fiscal_period_end else f"Y-{len(recent_ann)-idx}A"
                gw = None
                if idx > 0 and recent_ann[idx - 1].total_revenue and recent_ann[idx - 1].total_revenue > 0:
                    pr = float(recent_ann[idx - 1].total_revenue)
                    gw = round(((r / pr) - 1.0) * 100.0, 2)
                gp = float(p.gross_profit) if getattr(p, "gross_profit", None) is not None else None
                gp_m = round((gp / r * 100.0), 2) if (gp is not None and r > 0) else None
                rd = float(p.research_and_development) if getattr(p, "research_and_development", None) is not None else None
                rd_m = round((rd / r * 100.0), 2) if (rd is not None and r > 0) else None
                sga = float(p.selling_general_admin) if getattr(p, "selling_general_admin", None) is not None else None
                sga_m = round((sga / r * 100.0), 2) if (sga is not None and r > 0) else None
                deprec = float(p.depreciation) if getattr(p, "depreciation", None) is not None else None
                raw_capex = getattr(p, "capital_expenditure", None) if getattr(p, "capital_expenditure", None) is not None else getattr(p, "capital_expenditures", None)
                capex = float(raw_capex) if raw_capex is not None else None
                capex_ratio = None
                lifecycle_phase = "unavailable"
                if capex is not None and deprec is not None and deprec > 0:
                    capex_ratio = round(abs(capex) / abs(deprec), 2)
                    if capex_ratio >= 1.5:
                        lifecycle_phase = "aggressive_expansion"
                    elif capex_ratio >= 0.85:
                        lifecycle_phase = "sustainable_maintenance"
                    else:
                        lifecycle_phase = "underinvestment_warning"
                historical_3y.append(
                    HistoricalFinancialItem(
                        fiscal_year=fy,
                        revenue=r,
                        revenue_growth_pct=gw,
                        ebit=eb,
                        ebit_margin_pct=m,
                        depreciation=deprec,
                        capex=capex,
                        fcf=float(p.free_cash_flow) if getattr(p, "free_cash_flow", None) is not None else None,
                        gross_profit=gp,
                        gross_margin_pct=gp_m,
                        research_and_development=rd,
                        rd_pct_of_rev=rd_m,
                        selling_general_admin=sga,
                        sga_pct_of_rev=sga_m,
                        capex_to_depreciation_ratio=capex_ratio,
                        reinvestment_lifecycle_phase=lifecycle_phase,
                    )
                )

        yearly_margins = [
            to_dec(p.operating_income) / to_dec(p.total_revenue) * 100
            for p in sorted(basis.periods, key=lambda p: str(p.fiscal_period_end or ""))
            if p.period_type == "annual" and p.operating_income is not None and p.total_revenue and p.total_revenue > 0
        ]

        # Fallback reinvestment rate, used by the reverse DCF only when ROIC is unavailable.
        reinvest_pct = 10.0
        raw_hist_growth = growth_rates.get("revenue_growth_yoy_pct")
        # Street growth = analyst revenue consensus (next FY vs current FY), not trailing quarter YoY.
        street_growth_pct = (around.revisions or {}).get("revenue_growth_next_year_pct")
        if street_growth_pct is not None and not math.isfinite(street_growth_pct):
            street_growth_pct = None
        if street_growth_pct is None:
            margin_flags.append("revenue_consensus_unavailable:growth")

        # Fundamental growth = historical net reinvestment rate x return on capital.
        fundamental_growth_pct = None
        return_on_capital = roic_pct if (roic_pct is not None and roic_pct > 0) else (
            basis.roe_pct if (basis.roe_pct is not None and basis.roe_pct > 0) else None
        )
        latest_hist = historical_3y[-1] if historical_3y else None
        if return_on_capital is not None and latest_hist is not None:
            if (
                latest_hist.capex is not None and latest_hist.depreciation is not None
                and latest_hist.ebit is not None and latest_hist.ebit > 0
            ):
                hist_tax = tax_rate if (tax_rate is not None and 0 <= tax_rate < 1) else 0.21
                hist_nopat = latest_hist.ebit * (1.0 - hist_tax)
                net_reinvest = abs(latest_hist.capex) - abs(latest_hist.depreciation)
                hist_reinvest_rate = max(0.0, min(1.0, net_reinvest / hist_nopat))
                fundamental_growth_pct = round(hist_reinvest_rate * return_on_capital, 2)

        forecast_rev_growth = raw_hist_growth
        if street_growth_pct is not None and raw_hist_growth is not None:
            bounded_street = max(min(street_growth_pct, 45.0), -20.0)
            bounded_hist = max(min(raw_hist_growth, 45.0), -20.0)
            forecast_rev_growth = round(0.5 * bounded_hist + 0.5 * bounded_street, 2)
        elif street_growth_pct is not None:
            forecast_rev_growth = round(max(min(street_growth_pct, 45.0), -20.0), 2)
        elif fundamental_growth_pct is not None and raw_hist_growth is not None:
            forecast_rev_growth = round(0.5 * raw_hist_growth + 0.5 * fundamental_growth_pct, 2)

        cash_earnings_flags: list[str] = []
        if basis.valuation_block:
            reverse_dcf_result = ReverseDCFResult(
                status="unavailable",
                is_eligible=True,
                exclusion_reason=basis.valuation_block,
                # Without this the scorecard would still rate the price on P/E alone.
                is_actionable=basis.no_rating_reason is None,
                actionability_reason=basis.no_rating_reason,
                solver_status="no_solution",
                valuation_verdict="unavailable",
                consensus_target_price=basis.info.get("targetMeanPrice"),
                consensus_target_high=basis.info.get("targetHighPrice"),
                consensus_target_low=basis.info.get("targetLowPrice"),
            )
            rdcf_flags = [f"{basis.valuation_block.split(':')[0]}:reverse_dcf"]
        elif th_dcf_disabled:
            reverse_dcf_result = ReverseDCFResult(
                status="unavailable",
                is_eligible=False,
                exclusion_reason="th_dcf_disabled",
                solver_status="no_solution",
                valuation_verdict="unavailable",
                consensus_target_price=basis.info.get("targetMeanPrice"),
                consensus_target_high=basis.info.get("targetHighPrice"),
                consensus_target_low=basis.info.get("targetLowPrice"),
            )
            rdcf_flags = []
        else:
            # Cash-earnings inputs from one period: TTM when the revenue base is TTM, else the latest year.
            ce_period = basis.trailing if (base_revenue_period_type == "ttm" and basis.trailing is not None) else basis.latest
            ce_addback = None
            ce_fcf_after_sbc = None
            if ce_period is not None and not basis.currency_blocked:
                # Goodwill is a balance-sheet item: TTM periods carry none, so use the latest annual.
                ce_goodwill = ce_period.goodwill if ce_period.goodwill is not None else (basis.latest.goodwill if basis.latest else None)
                addback_dec = amortization_addback_pct(
                    to_dec(ce_period.amortization_of_intangibles), to_dec(ce_period.total_revenue), to_dec(ce_goodwill),
                )
                ce_addback = float(addback_dec) if addback_dec is not None else None
                if addback_dec is None and (ce_period.amortization_of_intangibles or 0) > 0:
                    cash_earnings_flags.append("amortization_addback_rejected_no_goodwill:dcf")
                fcf_sbc_dec = fcf_after_sbc(to_dec(ce_period.free_cash_flow), to_dec(ce_period.stock_based_compensation))
                ce_fcf_after_sbc = float(fcf_sbc_dec) if fcf_sbc_dec is not None else None
                if fcf_sbc_dec is not None and ce_period.stock_based_compensation is None:
                    cash_earnings_flags.append("sbc_unavailable_treated_as_zero:dcf")
            reverse_dcf_result, rdcf_flags = compute_institutional_reverse_dcf(
                ticker=company.symbol,
                market=market,
                current_price=basis.price or 0.0,
                shares_outstanding=basis.shares or 0.0,
                base_revenue=rev_base,
                base_ebit_margin_pct=reported_ebit_margin_pct,
                tax_rate=tax_rate,
                reinvestment_rate_pct=reinvest_pct,
                beta=prices.beta,
                total_debt=basis.total_debt or 0.0,
                minority_interest=basis.minority_interest,
                cash_and_equivalents=basis.cash or 0.0,
                interest_expense=basis.interest_expense,
                interest_period_ebit=basis.interest_period_ebit,
                macro_registry=around.macro_registry,
                sector=sector_name,
                forecast_revenue_growth_pct=forecast_rev_growth,
                expected_dividend_per_share=(basis.dividend_yield or 0.0) * (basis.price or 0.0),
                ebit_margin_fiscal_period=margin_fiscal_period,
                ebit_margin_period_type=margin_period_type,
                ebit_margin_source_tier=margin_source_tier,
                consensus_target_price=basis.info.get("targetMeanPrice"),
                consensus_target_high=basis.info.get("targetHighPrice"),
                consensus_target_low=basis.info.get("targetLowPrice"),
                analyst_count=basis.info.get("numberOfAnalystOpinions"),
                base_revenue_period_type=base_revenue_period_type,
                roe_pct=basis.roe_pct,
                book_value_per_share=to_float(basis.book_value),
                dividend_yield_pct=basis.dividend_yield_pct,
                historical_financials=historical_3y if historical_3y else None,
                cycle_margin_pct=to_float(cycle_margin(
                    company.provider_symbol, yearly_margins, to_dec(reported_ebit_margin_pct), market,
                )) if reported_ebit_margin_pct and not is_dcf_excluded_sector(sector_name) else None,
                base_roic_pct=reinvestment_roic_pct,
                cost_of_equity_beta_override=ke_beta_override,
                acquired_amortization_pct=ce_addback,
                ttm_fcf_after_sbc=ce_fcf_after_sbc,
            )

        if basis.valuation_block:
            # Fundamentals in another currency than the price, an unreliable share count or old figures: no target price.
            dcf_result, dcf_flags = None, [f"{basis.valuation_block.split(':')[0]}:dcf"]
        elif th_dcf_disabled:
            dcf_result, dcf_flags = None, ["th_dcf_disabled:dcf"]
        elif (derived_dcf := derive_dcf_result(reverse_dcf_result)) is not None:
            # One engine: the forward DCF view is the reverse DCF's own bear / base / bull values.
            dcf_result, dcf_flags = derived_dcf, ["dcf_unified_with_reverse:dcf"]
        else:
            # No reverse valuation (e.g. negative EBIT): the FCF-growth model is the only forward view.
            dcf_result, dcf_flags = compute_dcf_valuation(
                sector=basis.sector,
                ticker=company.symbol,
                market=market,
                current_price=basis.price or 0.0,
                beta=prices.beta,
                fcf_per_share=fcf_per_share,
                market_cap=basis.market_cap or 0.0,
                total_debt=basis.total_debt or 0.0,
                minority_interest=basis.minority_interest,
                interest_expense=basis.interest_expense,
                interest_period_ebit=basis.interest_period_ebit,
                tax_rate=tax_rate,
                fcf_cagr_3y=fcf_cagr_3y,
                macro_registry=around.macro_registry,
                forward_eps=basis.forward_eps,
                trailing_eps=basis.trailing_eps,
                cash_and_equivalents=basis.cash or 0.0,
                ebit=dcf_ebit,
                depreciation=dcf_depreciation,
                consensus_revenue_growth_pct=(around.revisions or {}).get("revenue_growth_next_year_pct"),
                cost_of_equity_beta_override=ke_beta_override,
            )
            if dcf_result is not None:
                dcf_flags = [*dcf_flags, "generic_fcf_growth_fallback:dcf"]

        now_iso = datetime.now(timezone.utc).isoformat()
        as_of_date = basis.snapshot.latest_ohlcv_date or now_iso[:10]

        # 5b. Point-in-Time Signal Maturity Guard (embargo buffer check)
        signal_maturity_basis = "not_evaluated"
        signal_maturity_passed: Optional[bool] = None
        signal_audit_flags: list[str] = []
        if basis.periods:
            latest_disclosure = (
                getattr(basis.periods[0], "reported_at", None)
                or getattr(basis.periods[0], "fiscal_period_end", None)
            )
            if latest_disclosure:
                is_mature = audit_signal_maturity(
                    as_of_date=as_of_date,
                    filing_date=str(latest_disclosure),
                    embargo_days=2,
                )
                signal_maturity_passed = is_mature
                signal_maturity_basis = "mature" if is_mature else "immature_disclosure"
                if not is_mature:
                    signal_audit_flags.append("immature_financial_disclosure:signal_audit")

        # 5c. Horizon-Matched Consensus Expectation Gap & Historical PIT Bands
        consensus_payload: Optional[dict] = None
        if around.revisions is not None:
            consensus_payload = dict(around.revisions)
            if "trend_0y" not in consensus_payload:
                consensus_payload["trend_0y"] = {
                    "current_estimate": around.revisions.get("estimate_current"),
                    "estimate_30d_ago": around.revisions.get("estimate_30d_ago"),
                    "change_30d_pct": eps_estimate_change_30d_pct,
                }
        expectation_gap_pct, consensus_eps_momentum, consensus_status, consensus_flags = (
            compute_horizon_matched_expectation_gap(
                consensus_data=consensus_payload,
                market_implied_growth_pct=reverse_dcf_result.market_implied_growth_pct if reverse_dcf_result else None,
            )
        )

        pit_bands_dict: Optional[dict] = None
        pit_bands_status = "unavailable"
        pit_observations_count = 0
        if around.pit_bands is not None:
            pit_bands_status = around.pit_bands.status
            pit_observations_count = around.pit_bands.observations_count
            pit_bands_dict = around.pit_bands.model_dump()

        flags = [
            f for f in [
                *basis.flags, *basis.snapshot_flags, basis.share_count_flag,
                "book_value_from_accounts:market_data" if (basis.book_value_from_accounts and basis.pb is not None) else None,
                value_flag if basis.may_judge_price else None, quality_flag, momentum_flag, *growth_flags, growth_score_flag,
                dividend_flag, solvency_flag, liquidity_flag, composite_flag, peer_flag if basis.may_judge_price else None,
                around.revisions_flag or revision_score_flag, fcf_q_flag, debt_q_flag,
                company.currency.flag, *dcf_flags, *around.smart_money_flags, *rdcf_flags, *around.tactical_flags, *around.insider_flags, *margin_flags, *beta_basis_flags, *prices.beta_benchmark_flags, *financials_flags,
                tax_policy_flag, dilution_flag, *dupont_sloan_flags, *signal_audit_flags, roic_basis_flag, *cash_earnings_flags,
            ] if f
        ]
        for name, q in [
            ("beta", prices.beta_quality), ("volatility", prices.volatility_quality), ("mdd", prices.mdd_quality), ("technical_indicators", prices.technicals_quality),
            ("price_percentile", prices.percentile_quality),
        ]:
            if not q.is_valid:
                flags.append(f"{q.stale_reason}:{name}")
        # Both DCF engines report shared inputs (ERP, beta): keep each flag once, in order.
        flags = list(dict.fromkeys(flags))

        # Metric Basis Attribution (Section 7)
        ebit_basis = "annual_reported" if margin_period_type == "annual" else ("ttm" if margin_period_type == "ttm" else "fallback")
        metric_basis = {
            "de_ratio": "provider_point_in_time",
            "current_ratio": "provider_point_in_time",
            "fcf_margin": fcf_margin_basis,
            "growth_score": growth_basis,
            "fcf_yield": "ttm" if fcf_raw is not None else "fallback",
            "ebit_margin": ebit_basis,
            "amihud_return_price_basis": str(amihud_meta["return_price_basis"]),
            "amihud_sample_window_days": str(amihud_meta["window_days"]),
            "amihud_valid_days": str(amihud_meta["valid_days"]),
            "amihud_quality_status": str(amihud_meta["status"]),
            "amihud_currency": str(amihud_meta["currency"]),
            "dupont_3factor": dupont_basis,
            "sloan_accrual": sloan_basis,
            "signal_maturity": signal_maturity_basis,
            "consensus_expectation": consensus_status,
            "pit_multiple_bands": pit_bands_status,
            "pit_observations_count": str(pit_observations_count),
            **company.currency.metric_basis(),
            **beta_basis,
        }

        signals = QuantSignals(
            ticker=company.symbol,
            market=market,
            company_name=basis.info.get("shortName"),
            value_score=value_score,
            quality_score=quality_score,
            momentum_score=momentum_score,
            beta=prices.beta,
            volatility_pct=prices.volatility_pct,
            mdd_pct=prices.mdd_pct,
            upside_pct=upside_pct,
            downside_pct=downside_pct,
            pe_ratio=two_decimals(basis.pe),
            forward_pe=two_decimals(basis.forward_pe),
            pb_ratio=two_decimals(basis.pb),
            ev_ebitda=basis.ev_ebitda,
            revenue_growth_yoy_pct=growth_rates["revenue_growth_yoy_pct"],
            net_income_growth_yoy_pct=growth_rates["net_income_growth_yoy_pct"],
            recent_revenue_growth_yoy_pct=(recent_growth or {}).get("revenue_growth_yoy_pct"),
            recent_net_income_growth_yoy_pct=(recent_growth or {}).get("net_income_growth_yoy_pct"),
            growth_score=growth_score,
            dividend_yield_pct=two_decimals(basis.dividend_yield_pct),
            payout_ratio_pct=payout_ratio_pct,
            dividend_score=dividend_score,
            de_ratio_pct=de_ratio_pct,
            current_ratio=current_ratio,
            solvency_score=solvency_score,
            fcf_yield_pct=fcf_yield_pct,
            fcf_margin_pct=fcf_margin_pct,
            fcf_cagr_3y=fcf_cagr_3y,
            interest_coverage=interest_coverage,
            net_debt_ebitda=net_debt_ebitda,
            roic_pct=roic_pct,
            ocf_to_net_income=ocf_to_net_income,
            fcf_quality_score=fcf_quality_score,
            debt_quality_score=debt_quality_score,
            adtv_local_currency=adtv_local_currency,
            amihud_illiquidity_20d=amihud_illiquidity_20d,
            composite_score=composite_score,
            peer_sector=basis.sector,
            peer_count=peer_count,
            pe_vs_peer_avg_pct=pe_vs_peer_avg_pct,
            peer_relative_score=peer_relative_score,
            price_percentile_5y=prices.percentile_5y,
            price_zscore_5y=prices.zscore_5y,
            eps_revision_net_30d=eps_revision_net_30d,
            eps_estimate_change_30d_pct=eps_estimate_change_30d_pct,
            earnings_momentum_score=earnings_momentum_score,
            dcf_result=dcf_result,
            smart_money_flags=around.smart_money,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            data_quality_flags=flags,
            piotroski_breakdown=piotroski_breakdown,
            reverse_dcf_result=reverse_dcf_result,
            tactical_setup=around.tactical,
            insider_conviction=around.insiders,
            atomic_market_snapshot=basis.snapshot,
            raw_analysis_price=basis.snapshot.latest_ohlcv_close,
            raw_analysis_price_str=basis.snapshot.raw_analysis_price_str,
            metric_basis=metric_basis,
            sector_kpis=sector_kpis_dict,
            net_buyback_yield_pct=net_buyback_yield_pct,
            net_shareholder_yield_pct=net_shareholder_yield_pct,
            dupont_breakdown=dupont_dict,
            sloan_accrual=sloan_dict,
            composite_score_waterfall=composite_score_waterfall,
        )

        # 6. Guidance Extraction & Verification (Phase 1 & v3.1)
        for gf in around.guidance_flags:
            if gf not in flags:
                flags.append(gf)
        signals.earnings_guidance_context = around.guidance

        # 3-Tier Margin Metrics & Provenance (P1.6)
        # 4-Tier Margin Metrics & Provenance
        from schemas.micro_quant_schemas import MarginMetricItem
        gaap_margin_item = None
        if basis.trailing and basis.trailing.operating_income is not None and basis.trailing.total_revenue and basis.trailing.total_revenue > 0:
            gaap_margin_item = MarginMetricItem(
                value_pct=round((basis.trailing.operating_income / basis.trailing.total_revenue) * 100.0, 2),
                period_end=basis.trailing.fiscal_period_end,
                period_type="ttm",
                definition=(
                    "Standardized Rolling 4-Quarter TTM GAAP Operating Margin" if basis.trailing.operating_income_is_filed
                    else "Rolling 4-Quarter Operating Margin, special items may be left out"
                ),
                source_provenance=(
                    "SEC, as filed" if basis.trailing.source == "sec"
                    else "Yahoo Finance, as filed" if basis.trailing.operating_income_is_filed else "Yahoo Finance"
                ),
            )
        elif basis.latest and basis.latest.operating_income is not None and basis.latest.total_revenue and basis.latest.total_revenue > 0:
            gaap_margin_item = MarginMetricItem(
                value_pct=round((basis.latest.operating_income / basis.latest.total_revenue) * 100.0, 2),
                period_end=basis.latest.fiscal_period_end,
                period_type=basis.latest.period_type or "annual",
                definition=(
                    "Standardized Annual GAAP Operating Margin" if basis.latest.operating_income_is_filed
                    else "Annual Operating Margin, special items may be left out"
                ),
                source_provenance="Yahoo Finance, as filed" if basis.latest.operating_income_is_filed else "Yahoo Finance",
            )
        without_gain_item = None
        if gaap_margin_item and gaap_margin_item.period_type == "ttm" and ttm_operating_income != basis.trailing.operating_income:
            gain = basis.autopsy.one_off_gain
            without_gain_item = MarginMetricItem(
                value_pct=round((ttm_operating_income / basis.trailing.total_revenue) * 100.0, 2),
                period_end=basis.trailing.fiscal_period_end,
                period_type="ttm",
                definition=(
                    f"Operating margin used in the valuation: {gain.taken_out / 1e6:,.0f} million of a one-off gain of "
                    f"{gain.reported / 1e6:,.0f} million in the period to {gain.period_end} is left out"
                ),
                source_provenance=f"SEC {gain.report}, filed {gain.filed_on}",
            )
        before_special_item = None
        margin_p = basis.trailing if (gaap_margin_item and gaap_margin_item.period_type == "ttm") else basis.latest
        if gaap_margin_item and margin_p.operating_income_before_special_items is not None:
            before_special_pct = round((margin_p.operating_income_before_special_items / margin_p.total_revenue) * 100.0, 2)
            if abs(before_special_pct - gaap_margin_item.value_pct) >= 0.1:
                before_special_item = MarginMetricItem(
                    value_pct=before_special_pct,
                    period_end=gaap_margin_item.period_end,
                    period_type=gaap_margin_item.period_type,
                    definition="Operating margin without special items such as lawsuits and restructuring; not used in the valuation",
                    source_provenance="Yahoo Finance",
                )
        non_gaap_margin_item = None
        if around.guidance and around.guidance.verified_claims:
            for claim in around.guidance.verified_claims:
                if claim.metric_name in ("non_gaap_operating_margin_midpoint_pct", "non_gaap_operating_margin_pct"):
                    non_gaap_margin_item = MarginMetricItem(
                        value_pct=claim.numeric_value,
                        period_end=around.guidance.fiscal_quarter,
                        period_type="guidance_forward",
                        definition="Non-GAAP Operating Margin Guidance",
                        source_provenance=f"Earnings Call ({around.guidance.source_note_path})",
                    )
                    break
        historical_gaap_item = None
        if basis.periods and len(basis.periods) >= 2:
            fy_p = next((p for p in basis.periods if p.period_type == "annual"), basis.periods[-1])
            if fy_p and fy_p.operating_income and fy_p.total_revenue and fy_p.total_revenue > 0:
                historical_gaap_item = MarginMetricItem(
                    value_pct=round((fy_p.operating_income / fy_p.total_revenue) * 100.0, 2),
                    period_end=fy_p.fiscal_period_end,
                    period_type="annual",
                    definition="Historical Annual Operating Margin",
                    source_provenance="Yahoo Finance, as filed" if fy_p.operating_income_is_filed else "Yahoo Finance",
                )
        provider_ebit_item = None
        if basis.info.get("operatingMargins") is not None:
            provider_ebit_item = MarginMetricItem(
                value_pct=round(basis.info["operatingMargins"] * 100.0, 2),
                period_end=as_of_date,
                period_type="ttm",
                definition="Vendor Reported EBIT/Operating Margin Proxy",
                source_provenance="Vendor Market Data",
            )

        signals.gaap_operating_margin = gaap_margin_item
        signals.operating_margin_before_special_items = before_special_item
        signals.operating_margin_without_one_off_gain = without_gain_item
        signals.non_gaap_operating_margin = non_gaap_margin_item
        signals.historical_gaap_operating_margin = historical_gaap_item
        signals.provider_ebit_margin = provider_ebit_item
        signals.valuation_margin_source_used = "TTM GAAP Operating Margin without a one-off gain" if without_gain_item else "Standardized TTM GAAP Operating Margin" if gaap_margin_item else ("Non-GAAP Guidance Margin" if non_gaap_margin_item else "Vendor EBIT Proxy")

        # Assemble Evidence Snapshot Manifest (Modularized Builder)
        from tools.market.evidence_manifest_builder import build_analysis_evidence_snapshot
        raw_payloads_dict = {
            "financials": {
                **(basis.autopsy.model_dump() if basis.autopsy else {}),
                "raw_inputs": {
                    "freeCashflow": fcf_raw,
                    "operatingCashflow": ocf_raw,
                    "market_cap": basis.market_cap,
                    "whole_company_shares": basis.shares,
                    "forward_eps": basis.forward_eps,
                    "trailing_eps": basis.trailing_eps,
                    "total_debt": basis.total_debt,
                    "total_cash": basis.cash,
                    "currentPrice": basis.price,
                    "fiscal_period_end": basis.latest.fiscal_period_end if basis.latest else None,
                },
            } if (basis.autopsy or fcf_raw is not None) else None,
            "market_data": basis.snapshot.model_dump(),
            "technical_ohlcv": {
                "ticker": ticker,
                "market": market,
                "provider_symbol": company.provider_symbol,
                "price_basis": "unadjusted_close",
                "interval": "1d",
                "timezone": "Asia/Bangkok" if market == "TH" else "America/New_York",
                "count": len(prices.year) if prices.year is not None else 0,
                "source_as_of": as_of_date,
                "retrieved_at": now_iso,
                "bars": prices.year.reset_index().to_dict(orient="records") if (prices.year is not None and not prices.year.empty) else [],
            } if (prices.year is not None and not prices.year.empty) else None,
            "technical_ohlcv_1y": {
                "provider_symbol": company.provider_symbol,
                "price_basis": "unadjusted_close",
                "interval": "1d",
                "timezone": "America/New_York",
                "bars_count": len(prices.year) if prices.year is not None else 0,
                "source_as_of": as_of_date,
                "retrieved_at": now_iso,
                "bars": prices.year.reset_index().to_dict(orient="records") if (prices.year is not None and not prices.year.empty) else [],
            } if (prices.year is not None and not prices.year.empty) else None,
            "price_context_5y": {
                "price_percentile_5y": prices.percentile_5y,
                "price_zscore_5y": prices.zscore_5y,
                "is_valid": prices.percentile_quality.is_valid if prices.percentile_quality else False,
            } if prices.percentile_5y is not None else None,
            "mdd_3y": {
                "mdd_pct": prices.mdd_pct,
                "is_valid": prices.mdd_quality.is_valid if prices.mdd_quality else False,
            } if prices.mdd_pct is not None else None,
            "beta_2y_stock": {
                "beta": prices.beta,
                "volatility_pct": prices.volatility_pct,
                "is_valid": prices.beta_quality.is_valid if prices.beta_quality else False,
            } if prices.beta is not None else None,
            "beta_2y_benchmark": {
                "benchmark": prices.benchmark,
                "is_valid": prices.beta_quality.is_valid if prices.beta_quality else False,
            } if prices.beta is not None else None,
            "analyst_targets": {
                "targetMeanPrice": basis.info.get("targetMeanPrice"),
                "targetHighPrice": basis.info.get("targetHighPrice"),
                "targetLowPrice": basis.info.get("targetLowPrice"),
                "upside_pct": upside_pct,
                "downside_pct": downside_pct,
            } if (upside_pct is not None or basis.info.get("targetMeanPrice") is not None) else None,
            "peer_group": around.peers if around.peers and len(around.peers) >= 2 else None,
            "consensus": around.revisions if around.revisions else None,
            "ownership": {
                "heldPercentInstitutions": basis.info.get("heldPercentInstitutions"),
                "heldPercentInsiders": basis.info.get("heldPercentInsiders"),
                "shortPercentOfFloat": basis.info.get("shortPercentOfFloat"),
                "sharesShort": basis.info.get("sharesShort"),
                "shortRatio": basis.info.get("shortRatio"),
                "insider_transactions": around.insiders.model_dump() if around.insiders else None,
            },
            "macro_valuation": {
                "risk_free_rate_pct": (dcf_result.risk_free_rate_pct if (dcf_result and dcf_result.risk_free_rate_pct is not None) else (2.75 if market == "TH" else 4.25)),
                "erp_pct": (dcf_result.erp_pct if (dcf_result and dcf_result.erp_pct is not None) else float(us_erp_policy().erp_pct)),
                # Mature-market premium before country risk, so a TH replay does not add the CRP twice.
                "capm_erp_pct": capm_erp_pct(around.macro_registry),
                "observable_refs": (dcf_result.observable_refs if dcf_result else []),
                "source_uri": "macro:///registry",
            },
            "valuation_parameters": {
                "methodology_version": "2.1.0",
                "base_revenue": None if basis.currency_blocked else rev_base,
                "currency_basis": company.currency.basis.status,
                "dcf_disabled": th_dcf_disabled,
                "valuation_currency": company.currency.basis.trading_currency,
                "base_ebit_margin_pct": reported_ebit_margin_pct or 0.0,
                "shares_outstanding": basis.shares,
                "total_cash": basis.cash or 0.0,
                "total_debt": basis.total_debt or 0.0,
                "minority_interest": basis.minority_interest,
                "beta": prices.beta or 1.0,
                "cost_of_equity_beta": ke_beta_override,
                "base_roic_pct": reinvestment_roic_pct,
                "reinvestment_rate_pct": 10.0,
                "terminal_growth_cap_pct": 2.5,
                "terminal_growth_effective_pct": round(min(0.025, (dcf_result.risk_free_rate_pct if (dcf_result and dcf_result.risk_free_rate_pct is not None) else 4.25) / 100.0) * 100.0, 2),
                "valuation_thresholds": {
                    "undervalued_upside_min": 15.0,
                    "overvalued_upside_max": -15.0,
                },
            },
            "guidance": around.guidance.model_dump() if around.guidance else None,
        }

        evidence_snapshot = build_analysis_evidence_snapshot(
            ticker=company.symbol,
            market=market,
            as_of_date=as_of_date,
            raw_payloads=raw_payloads_dict,
            corporate_actions_info={"ticker": ticker, "market": market},
            derived_features={
                "atr_14": around.tactical.atr_14 if around.tactical else None,
                "price_stage": around.tactical.price_stage if around.tactical else None,
                "piotroski_f_score": piotroski_breakdown.f_score if piotroski_breakdown else None,
                "reverse_dcf_implied_growth": reverse_dcf_result.market_implied_growth_pct if reverse_dcf_result else None,
                "signal_maturity_passed": signal_maturity_passed,
                "consensus_expectation": {
                    "expectation_gap_pct": expectation_gap_pct,
                    "eps_momentum_score": consensus_eps_momentum,
                    "status": consensus_status,
                    "flags": consensus_flags,
                },
                "pit_multiple_bands": pit_bands_dict,
                "company_data": company.data_ids,
            },
            data_quality_flags=flags,
        )
        signals.evidence_snapshot = evidence_snapshot

        # 6. Deterministic Scorecard & Falsifiers
        scorecard, falsifiers, sc_flags = compute_deterministic_scorecard(
            ticker=company.symbol,
            market=market,
            quant_signals=signals,
            piotroski=piotroski_breakdown,
            dcf=reverse_dcf_result,
            guidance=around.guidance,
            tactical=around.tactical,
            insider=around.insiders,
            macro_context=around.macro_context,
            management_credibility=around.credibility,
        )
        signals.deterministic_scorecard = scorecard
        signals.thesis_falsifiers = falsifiers
        for sc_flag in sc_flags:
            if sc_flag not in signals.data_quality_flags:
                signals.data_quality_flags.append(sc_flag)

        return signals.model_dump_json()
    except Exception as e:
        log.warning("compute_equity_quant_signals failed for %s (%s): %s", ticker, market, e)
        from schemas.micro_quant_schemas import QuantSignalsFailureResult
        failure_dto = QuantSignalsFailureResult(
            run_status="error",
            ticker=ticker,
            market=market,
            error_code="QUANT_EXECUTION_ERROR",
            error_message=str(e),
            data_quality_flags=["execution_exception"],
            evaluated_at=datetime.now(timezone.utc).isoformat(),
        )
        return failure_dto.model_dump_json()
