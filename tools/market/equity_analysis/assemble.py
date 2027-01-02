"""The result of all parts: its figures, its notes, its evidence and the scorecard made from them."""
from __future__ import annotations

from typing import Any, Dict, List

from schemas.micro_quant_schemas import QuantSignals
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.earning_power import EarningPower
from tools.market.equity_analysis.evidence_payloads import derived_features, evidence_payloads
from tools.market.equity_analysis.inputs import Company, Prices, Surroundings
from tools.market.equity_analysis.margin_items import margin_items
from tools.market.equity_analysis.numbers import two_decimals
from tools.market.equity_analysis.outlook import Outlook
from tools.market.equity_analysis.possible import take_out_impossible
from tools.market.equity_analysis.quality import Quality
from tools.market.equity_analysis.scores import Scores
from tools.market.equity_analysis.valuation import Value
from tools.market.equity_rules_engine import compute_deterministic_scorecard
from tools.market.evidence_manifest_builder import build_analysis_evidence_snapshot


def assemble(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, scores: Scores, quality: Quality,
    power: EarningPower, value: Value, outlook: Outlook,
) -> QuantSignals:
    flags = _flags(company, basis, prices, around, scores, quality, power, value, outlook)
    signals = QuantSignals(
        ticker=company.symbol,
        market=company.market,
        company_name=basis.info.get("shortName"),
        evaluated_at=outlook.worked_out_at,
        data_quality_flags=flags,
        metric_basis=_metric_basis(company, scores, quality, power, value, outlook),
        **_price_fields(basis, prices, around),
        **_score_fields(scores),
        **_quality_fields(quality),
        dcf_result=value.forward,
        reverse_dcf_result=value.reverse,
        earnings_guidance_context=around.guidance,
        **margin_items(basis, around.guidance, power, outlook.as_of_date),
    )
    signals.evidence_snapshot = build_analysis_evidence_snapshot(
        ticker=company.symbol,
        market=company.market,
        as_of_date=outlook.as_of_date,
        raw_payloads=evidence_payloads(company, basis, prices, around, scores, quality, power, value, outlook),
        corporate_actions_info={"ticker": company.ticker, "market": company.market},
        derived_features=derived_features(company, around, quality, value, outlook),
        data_quality_flags=flags,
    )
    impossible = take_out_impossible(signals)  # before the scorecard, which reads them
    signals.deterministic_scorecard, signals.thesis_falsifiers, scorecard_flags = compute_deterministic_scorecard(
        ticker=company.symbol,
        market=company.market,
        quant_signals=signals,
        piotroski=signals.piotroski_breakdown,
        dcf=signals.reverse_dcf_result,
        guidance=signals.earnings_guidance_context,
        tactical=signals.tactical_setup,
        insider=signals.insider_conviction,
        macro_context=around.macro_context,
        management_credibility=around.credibility,
    )
    impossible += take_out_impossible(signals)  # those of the scorecard
    signals.data_quality_flags = list(dict.fromkeys([*signals.data_quality_flags, *scorecard_flags, *impossible]))
    return signals


def _flags(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, scores: Scores, quality: Quality,
    power: EarningPower, value: Value, outlook: Outlook,
) -> List[str]:
    flags = [
        *basis.flags, *basis.snapshot_flags, basis.share_count_flag,
        basis.book_value_flag if basis.pb is not None else None,
        basis.roe_flag,
        scores.value_flag if basis.may_judge_price else None, scores.quality_flag, scores.momentum_flag,
        *scores.growth.rates_flags, scores.growth.flag, scores.dividend_flag, scores.solvency_flag, scores.liquidity_flag,
        scores.composite_flag, scores.peer_flag if basis.may_judge_price else None,
        around.revisions_flag or scores.revision_flag, quality.cash_flag, quality.debt_flag,
        company.currency.flag, *value.forward_flags, *around.smart_money_flags, *value.reverse_flags,
        *around.tactical_flags, *around.insider_flags, *power.flags, *value.beta.flags, *prices.beta_benchmark_flags,
        *quality.lender_flags, quality.tax_flag, quality.dilution_flag, *quality.dupont.flags, *quality.sloan.flags,
        *outlook.maturity.flags, quality.roic_flag, *value.cash_earnings_flags, *around.guidance_flags,
    ]
    for name, checked in (
        ("beta", prices.beta_quality), ("volatility", prices.volatility_quality), ("mdd", prices.mdd_quality),
        ("technical_indicators", prices.technicals_quality), ("price_percentile", prices.percentile_quality),
    ):
        if not checked.is_valid:
            flags.append(f"{checked.stale_reason}:{name}")
    # Both DCF engines report shared inputs (ERP, beta): keep each flag once, in order.
    return list(dict.fromkeys(f for f in flags if f))


def _metric_basis(
    company: Company, scores: Scores, quality: Quality, power: EarningPower, value: Value, outlook: Outlook,
) -> Dict[str, str]:
    illiquidity = scores.illiquidity
    return {
        "de_ratio": "provider_point_in_time",
        "current_ratio": "provider_point_in_time",
        "fcf_margin": quality.cash_flow.margin_basis,
        "growth_score": scores.growth.basis,
        "fcf_yield": "ttm" if quality.cash_flow.free is not None else "fallback",
        "ebit_margin": {"annual": "annual_reported", "ttm": "ttm"}.get(power.margin.period_type or "", "fallback"),
        "amihud_return_price_basis": str(illiquidity["return_price_basis"]),
        "amihud_sample_window_days": str(illiquidity["window_days"]),
        "amihud_valid_days": str(illiquidity["valid_days"]),
        "amihud_quality_status": str(illiquidity["status"]),
        "amihud_currency": str(illiquidity["currency"]),
        "dupont_3factor": quality.dupont.basis,
        "sloan_accrual": quality.sloan.basis,
        "signal_maturity": outlook.maturity.basis,
        "consensus_expectation": outlook.consensus_status,
        "pit_multiple_bands": outlook.pit_bands_status,
        "pit_observations_count": str(outlook.pit_observations),
        **company.currency.metric_basis(),
        **value.beta.basis,
    }


def _price_fields(basis: Basis, prices: Prices, around: Surroundings) -> Dict[str, Any]:
    return dict(
        beta=prices.beta,
        volatility_pct=prices.volatility_pct,
        mdd_pct=prices.mdd_pct,
        price_percentile_5y=prices.percentile_5y,
        price_zscore_5y=prices.zscore_5y,
        pe_ratio=two_decimals(basis.pe),
        forward_pe=two_decimals(basis.forward_pe),
        pb_ratio=two_decimals(basis.pb),
        ev_ebitda=basis.ev_ebitda,
        dividend_yield_pct=two_decimals(basis.dividend_yield_pct),
        peer_sector=basis.sector,
        atomic_market_snapshot=basis.snapshot,
        raw_analysis_price=basis.snapshot.latest_ohlcv_close,
        raw_analysis_price_str=basis.snapshot.raw_analysis_price_str,
        smart_money_flags=around.smart_money,
        tactical_setup=around.tactical,
        insider_conviction=around.insiders,
    )


def _score_fields(scores: Scores) -> Dict[str, Any]:
    recent = scores.growth.recent or {}
    return dict(
        value_score=scores.value,
        quality_score=scores.quality,
        growth_score=scores.growth.score,
        momentum_score=scores.momentum,
        dividend_score=scores.dividend,
        solvency_score=scores.solvency,
        composite_score=scores.composite,
        composite_score_waterfall=scores.composite_waterfall,
        revenue_growth_yoy_pct=scores.growth.rates["revenue_growth_yoy_pct"],
        net_income_growth_yoy_pct=scores.growth.rates["net_income_growth_yoy_pct"],
        recent_revenue_growth_yoy_pct=recent.get("revenue_growth_yoy_pct"),
        recent_net_income_growth_yoy_pct=recent.get("net_income_growth_yoy_pct"),
        payout_ratio_pct=scores.payout_ratio_pct,
        de_ratio_pct=scores.de_ratio_pct,
        current_ratio=scores.current_ratio,
        upside_pct=scores.upside_pct,
        downside_pct=scores.downside_pct,
        adtv_local_currency=scores.adtv,
        amihud_illiquidity_20d=scores.illiquidity["value"],
        peer_count=scores.peer_count,
        pe_vs_peer_avg_pct=scores.pe_vs_peer_avg_pct,
        peer_relative_score=scores.peer_relative,
        eps_revision_net_30d=scores.eps_revision_net_30d,
        eps_estimate_change_30d_pct=scores.eps_estimate_change_30d_pct,
        earnings_momentum_score=scores.earnings_momentum,
    )


def _quality_fields(quality: Quality) -> Dict[str, Any]:
    cash_flow = quality.cash_flow
    return dict(
        fcf_yield_pct=cash_flow.yield_pct,
        fcf_margin_pct=cash_flow.margin_pct,
        fcf_cagr_3y=cash_flow.cagr_3y,
        ocf_to_net_income=cash_flow.operating_to_net_income,
        interest_coverage=quality.interest_coverage,
        net_debt_ebitda=quality.net_debt_ebitda,
        roic_pct=quality.roic_pct,
        fcf_quality_score=quality.cash_score,
        debt_quality_score=quality.debt_score,
        net_buyback_yield_pct=quality.net_buyback_yield_pct,
        net_shareholder_yield_pct=quality.net_shareholder_yield_pct,
        sector_kpis=quality.sector_kpis,
        piotroski_breakdown=quality.piotroski,
        dupont_breakdown=quality.dupont.figures,
        sloan_accrual=quality.sloan.figures,
    )
