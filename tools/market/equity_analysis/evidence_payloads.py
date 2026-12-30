"""What the figures were made from, kept so that a result can be checked later."""
from __future__ import annotations

from typing import Any, Dict, Optional

from core.equity_analytics.erp_policy import us_erp_policy
from tools.market.dcf_valuation import capm_erp_pct
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.earning_power import EarningPower
from tools.market.equity_analysis.inputs import Company, Prices, Surroundings
from tools.market.equity_analysis.outlook import Outlook
from tools.market.equity_analysis.quality import Quality
from tools.market.equity_analysis.scores import Scores
from tools.market.equity_analysis.valuation import FALLBACK_REINVESTMENT_PCT, Value


def evidence_payloads(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, scores: Scores, quality: Quality,
    power: EarningPower, value: Value, outlook: Outlook,
) -> Dict[str, Any]:
    info = basis.info
    return {
        "financials": _financials(basis, quality),
        "market_data": basis.snapshot.model_dump(),
        **_price_history(company, prices, outlook),
        **_price_figures(prices),
        "analyst_targets": {
            "targetMeanPrice": info.get("targetMeanPrice"),
            "targetHighPrice": info.get("targetHighPrice"),
            "targetLowPrice": info.get("targetLowPrice"),
            "upside_pct": scores.upside_pct,
            "downside_pct": scores.downside_pct,
        } if (scores.upside_pct is not None or info.get("targetMeanPrice") is not None) else None,
        "peer_group": around.peers if around.peers and len(around.peers) >= 2 else None,
        "consensus": around.revisions if around.revisions else None,
        "ownership": {
            **{k: info.get(k) for k in (
                "heldPercentInstitutions", "heldPercentInsiders", "shortPercentOfFloat", "sharesShort", "shortRatio",
            )},
            "insider_transactions": around.insiders.model_dump() if around.insiders else None,
        },
        **_valuation(company, basis, prices, around, quality, power, value),
        "guidance": around.guidance.model_dump() if around.guidance else None,
    }


def derived_features(
    company: Company, around: Surroundings, quality: Quality, value: Value, outlook: Outlook,
) -> Dict[str, Any]:
    return {
        "atr_14": around.tactical.atr_14 if around.tactical else None,
        "price_stage": around.tactical.price_stage if around.tactical else None,
        "piotroski_f_score": quality.piotroski.f_score if quality.piotroski else None,
        "reverse_dcf_implied_growth": value.reverse.market_implied_growth_pct,
        "signal_maturity_passed": outlook.maturity.passed,
        "consensus_expectation": {
            "expectation_gap_pct": outlook.expectation_gap_pct,
            "eps_momentum_score": outlook.eps_momentum,
            "status": outlook.consensus_status,
            "flags": outlook.consensus_flags,
        },
        "pit_multiple_bands": outlook.pit_bands,
        "company_data": company.data_ids,
    }


def _financials(basis: Basis, quality: Quality) -> Optional[Dict[str, Any]]:
    if not basis.autopsy and quality.cash_flow.free is None:
        return None
    return {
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
    }


def _price_history(company: Company, prices: Prices, outlook: Outlook) -> Dict[str, Any]:
    if prices.year is None or prices.year.empty:
        return {"technical_ohlcv": None, "technical_ohlcv_1y": None}
    same = {
        "provider_symbol": company.provider_symbol,
        "price_basis": "unadjusted_close",
        "interval": "1d",
        "source_as_of": outlook.as_of_date,
        "retrieved_at": outlook.worked_out_at,
        "bars": prices.year.reset_index().to_dict(orient="records"),
    }
    return {
        "technical_ohlcv": {
            "ticker": company.ticker,
            "market": company.market,
            "timezone": "Asia/Bangkok" if company.market == "TH" else "America/New_York",
            "count": len(prices.year),
            **same,
        },
        "technical_ohlcv_1y": {"timezone": "America/New_York", "bars_count": len(prices.year), **same},
    }


def _price_figures(prices: Prices) -> Dict[str, Any]:
    has_beta = prices.beta is not None
    return {
        "price_context_5y": {
            "price_percentile_5y": prices.percentile_5y,
            "price_zscore_5y": prices.zscore_5y,
            "is_valid": prices.percentile_quality.is_valid,
        } if prices.percentile_5y is not None else None,
        "mdd_3y": {
            "mdd_pct": prices.mdd_pct, "is_valid": prices.mdd_quality.is_valid,
        } if prices.mdd_pct is not None else None,
        "beta_2y_stock": {
            "beta": prices.beta, "volatility_pct": prices.volatility_pct, "is_valid": prices.beta_quality.is_valid,
        } if has_beta else None,
        "beta_2y_benchmark": {
            "benchmark": prices.benchmark, "is_valid": prices.beta_quality.is_valid,
        } if has_beta else None,
    }


def _valuation(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, quality: Quality, power: EarningPower, value: Value,
) -> Dict[str, Any]:
    forward = value.forward
    risk_free = forward.risk_free_rate_pct if forward else None
    return {
        "macro_valuation": {
            "risk_free_rate_pct": risk_free if risk_free is not None else (2.75 if company.market == "TH" else 4.25),
            "erp_pct": forward.erp_pct if (forward and forward.erp_pct is not None) else float(us_erp_policy().erp_pct),
            # Mature-market premium before country risk, so a TH replay does not add the CRP twice.
            "capm_erp_pct": capm_erp_pct(around.macro_registry),
            "observable_refs": forward.observable_refs if forward else [],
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
            "reinvestment_rate_pct": FALLBACK_REINVESTMENT_PCT,
            "terminal_growth_cap_pct": 2.5,
            "terminal_growth_effective_pct": round(
                min(0.025, (risk_free if risk_free is not None else 4.25) / 100.0) * 100.0, 2,
            ),
            "valuation_thresholds": {"undervalued_upside_min": 15.0, "overvalued_upside_max": -15.0},
        },
    }
