"""Single @tool ที่รวบรวม Equity Quant Signals ทั้งหมดแบบ deterministic — ผูกกับ equity_quant agent
ตัวเดียว มิเรอร์ evaluate_macro_matrix (tools/macro/evaluation.py) ที่เป็น tool เดียวของ macro_quant

ไม่มี field ตัวเลขไหนใน output มาจากการตัดสินใจของ LLM — LLM ที่ผูกกับ tool นี้มีหน้าที่แค่ตีความ
ticker/market จาก instruction แล้วส่งต่อผลลัพธ์ดิบกลับไปเท่านั้น (ดู prompts/skills/equity_quant/SKILL.md)
"""
from datetime import datetime, timezone
from typing import Literal, Optional

from langchain_core.tools import tool

from core.logger import get_logger
from schemas.micro_quant_schemas import QuantSignals
from core.equity_analytics.erp_policy import us_erp_policy
from tools.market.company_data.yearly_margins import cycle_margin
from core.equity_analytics.signal_audit import audit_signal_maturity
from tools.market.consensus_engine import compute_horizon_matched_expectation_gap
from tools.market.dcf_valuation import capm_erp_pct
from tools.market.equity_analysis.inputs import fetch_company, fetch_prices, fetch_surroundings
from tools.market.equity_analysis.numbers import two_decimals
from tools.market.equity_analysis.basis import work_out_basis
from tools.market.equity_analysis.quality import judge_quality
from tools.market.equity_analysis.scores import score
from tools.market.equity_analysis.earning_power import find_earning_power
from tools.market.equity_analysis.valuation import work_out_value
from tools.market.equity_rules_engine import compute_deterministic_scorecard

log = get_logger(__name__)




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
        scores = score(market, basis, prices, around)
        quality = judge_quality(company, basis)
        power = find_earning_power(basis, scores, quality, around)
        value = work_out_value(company, basis, prices, around, quality, power, cycle_margin)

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
                    "change_30d_pct": scores.eps_estimate_change_30d_pct,
                }
        expectation_gap_pct, consensus_eps_momentum, consensus_status, consensus_flags = (
            compute_horizon_matched_expectation_gap(
                consensus_data=consensus_payload,
                market_implied_growth_pct=value.reverse.market_implied_growth_pct if value.reverse else None,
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
                scores.value_flag if basis.may_judge_price else None, scores.quality_flag, scores.momentum_flag, *scores.growth.rates_flags, scores.growth.flag,
                scores.dividend_flag, scores.solvency_flag, scores.liquidity_flag, scores.composite_flag, scores.peer_flag if basis.may_judge_price else None,
                around.revisions_flag or scores.revision_flag, quality.cash_flag, quality.debt_flag,
                company.currency.flag, *value.forward_flags, *around.smart_money_flags, *value.reverse_flags, *around.tactical_flags, *around.insider_flags, *power.flags, *value.beta.flags, *prices.beta_benchmark_flags, *quality.lender_flags,
                quality.tax_flag, quality.dilution_flag, *quality.dupont.flags, *quality.sloan.flags, *signal_audit_flags, quality.roic_flag, *value.cash_earnings_flags,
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
        ebit_basis = "annual_reported" if power.margin.period_type == "annual" else ("ttm" if power.margin.period_type == "ttm" else "fallback")
        metric_basis = {
            "de_ratio": "provider_point_in_time",
            "current_ratio": "provider_point_in_time",
            "fcf_margin": quality.cash_flow.margin_basis,
            "growth_score": scores.growth.basis,
            "fcf_yield": "ttm" if quality.cash_flow.free is not None else "fallback",
            "ebit_margin": ebit_basis,
            "amihud_return_price_basis": str(scores.illiquidity["return_price_basis"]),
            "amihud_sample_window_days": str(scores.illiquidity["window_days"]),
            "amihud_valid_days": str(scores.illiquidity["valid_days"]),
            "amihud_quality_status": str(scores.illiquidity["status"]),
            "amihud_currency": str(scores.illiquidity["currency"]),
            "dupont_3factor": quality.dupont.basis,
            "sloan_accrual": quality.sloan.basis,
            "signal_maturity": signal_maturity_basis,
            "consensus_expectation": consensus_status,
            "pit_multiple_bands": pit_bands_status,
            "pit_observations_count": str(pit_observations_count),
            **company.currency.metric_basis(),
            **value.beta.basis,
        }

        signals = QuantSignals(
            ticker=company.symbol,
            market=market,
            company_name=basis.info.get("shortName"),
            value_score=scores.value,
            quality_score=scores.quality,
            momentum_score=scores.momentum,
            beta=prices.beta,
            volatility_pct=prices.volatility_pct,
            mdd_pct=prices.mdd_pct,
            upside_pct=scores.upside_pct,
            downside_pct=scores.downside_pct,
            pe_ratio=two_decimals(basis.pe),
            forward_pe=two_decimals(basis.forward_pe),
            pb_ratio=two_decimals(basis.pb),
            ev_ebitda=basis.ev_ebitda,
            revenue_growth_yoy_pct=scores.growth.rates["revenue_growth_yoy_pct"],
            net_income_growth_yoy_pct=scores.growth.rates["net_income_growth_yoy_pct"],
            recent_revenue_growth_yoy_pct=(scores.growth.recent or {}).get("revenue_growth_yoy_pct"),
            recent_net_income_growth_yoy_pct=(scores.growth.recent or {}).get("net_income_growth_yoy_pct"),
            growth_score=scores.growth.score,
            dividend_yield_pct=two_decimals(basis.dividend_yield_pct),
            payout_ratio_pct=scores.payout_ratio_pct,
            dividend_score=scores.dividend,
            de_ratio_pct=scores.de_ratio_pct,
            current_ratio=scores.current_ratio,
            solvency_score=scores.solvency,
            fcf_yield_pct=quality.cash_flow.yield_pct,
            fcf_margin_pct=quality.cash_flow.margin_pct,
            fcf_cagr_3y=quality.cash_flow.cagr_3y,
            interest_coverage=quality.interest_coverage,
            net_debt_ebitda=quality.net_debt_ebitda,
            roic_pct=quality.roic_pct,
            ocf_to_net_income=quality.cash_flow.operating_to_net_income,
            fcf_quality_score=quality.cash_score,
            debt_quality_score=quality.debt_score,
            adtv_local_currency=scores.adtv,
            amihud_illiquidity_20d=scores.illiquidity["value"],
            composite_score=scores.composite,
            peer_sector=basis.sector,
            peer_count=scores.peer_count,
            pe_vs_peer_avg_pct=scores.pe_vs_peer_avg_pct,
            peer_relative_score=scores.peer_relative,
            price_percentile_5y=prices.percentile_5y,
            price_zscore_5y=prices.zscore_5y,
            eps_revision_net_30d=scores.eps_revision_net_30d,
            eps_estimate_change_30d_pct=scores.eps_estimate_change_30d_pct,
            earnings_momentum_score=scores.earnings_momentum,
            dcf_result=value.forward,
            smart_money_flags=around.smart_money,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            data_quality_flags=flags,
            piotroski_breakdown=quality.piotroski,
            reverse_dcf_result=value.reverse,
            tactical_setup=around.tactical,
            insider_conviction=around.insiders,
            atomic_market_snapshot=basis.snapshot,
            raw_analysis_price=basis.snapshot.latest_ohlcv_close,
            raw_analysis_price_str=basis.snapshot.raw_analysis_price_str,
            metric_basis=metric_basis,
            sector_kpis=quality.sector_kpis,
            net_buyback_yield_pct=quality.net_buyback_yield_pct,
            net_shareholder_yield_pct=quality.net_shareholder_yield_pct,
            dupont_breakdown=quality.dupont.figures,
            sloan_accrual=quality.sloan.figures,
            composite_score_waterfall=scores.composite_waterfall,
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
        if gaap_margin_item and gaap_margin_item.period_type == "ttm" and power.trailing_operating_income != basis.trailing.operating_income:
            gain = basis.autopsy.one_off_gain
            without_gain_item = MarginMetricItem(
                value_pct=round((power.trailing_operating_income / basis.trailing.total_revenue) * 100.0, 2),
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
                    "freeCashflow": quality.cash_flow.free,
                    "operatingCashflow": quality.cash_flow.operating,
                    "market_cap": basis.market_cap,
                    "whole_company_shares": basis.shares,
                    "forward_eps": basis.forward_eps,
                    "trailing_eps": basis.trailing_eps,
                    "total_debt": basis.total_debt,
                    "total_cash": basis.cash,
                    "currentPrice": basis.price,
                    "fiscal_period_end": basis.latest.fiscal_period_end if basis.latest else None,
                },
            } if (basis.autopsy or quality.cash_flow.free is not None) else None,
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
                "upside_pct": scores.upside_pct,
                "downside_pct": scores.downside_pct,
            } if (scores.upside_pct is not None or basis.info.get("targetMeanPrice") is not None) else None,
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
                "risk_free_rate_pct": (value.forward.risk_free_rate_pct if (value.forward and value.forward.risk_free_rate_pct is not None) else (2.75 if market == "TH" else 4.25)),
                "erp_pct": (value.forward.erp_pct if (value.forward and value.forward.erp_pct is not None) else float(us_erp_policy().erp_pct)),
                # Mature-market premium before country risk, so a TH replay does not add the CRP twice.
                "capm_erp_pct": capm_erp_pct(around.macro_registry),
                "observable_refs": (value.forward.observable_refs if value.forward else []),
                "source_uri": "macro:///registry",
            },
            "valuation_parameters": {
                "methodology_version": "2.1.0",
                "base_revenue": None if basis.currency_blocked else power.base_revenue,
                "currency_basis": company.currency.basis.status,
                "dcf_disabled": value.th_dcf_disabled,
                "valuation_currency": company.currency.basis.trading_currency,
                "base_ebit_margin_pct": power.margin.pct or 0.0,
                "shares_outstanding": basis.shares,
                "total_cash": basis.cash or 0.0,
                "total_debt": basis.total_debt or 0.0,
                "minority_interest": basis.minority_interest,
                "beta": prices.beta or 1.0,
                "cost_of_equity_beta": value.beta.override,
                "base_roic_pct": quality.reinvestment_roic_pct,
                "reinvestment_rate_pct": 10.0,
                "terminal_growth_cap_pct": 2.5,
                "terminal_growth_effective_pct": round(min(0.025, (value.forward.risk_free_rate_pct if (value.forward and value.forward.risk_free_rate_pct is not None) else 4.25) / 100.0) * 100.0, 2),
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
                "piotroski_f_score": quality.piotroski.f_score if quality.piotroski else None,
                "reverse_dcf_implied_growth": value.reverse.market_implied_growth_pct if value.reverse else None,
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
            piotroski=quality.piotroski,
            dcf=value.reverse,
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
