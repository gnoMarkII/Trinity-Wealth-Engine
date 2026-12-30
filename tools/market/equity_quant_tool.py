"""Single @tool ที่รวบรวม Equity Quant Signals ทั้งหมดแบบ deterministic — ผูกกับ equity_quant agent
ตัวเดียว มิเรอร์ evaluate_macro_matrix (tools/macro/evaluation.py) ที่เป็น tool เดียวของ macro_quant

ไม่มี field ตัวเลขไหนใน output มาจากการตัดสินใจของ LLM — LLM ที่ผูกกับ tool นี้มีหน้าที่แค่ตีความ
ticker/market จาก instruction แล้วส่งต่อผลลัพธ์ดิบกลับไปเท่านั้น (ดู prompts/skills/equity_quant/SKILL.md)
"""
import math
import os
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from datetime import date, datetime, timezone
from typing import Literal, Optional

from langchain_core.tools import tool

from core.data_health import check
from core.logger import get_logger
from schemas.micro_quant_schemas import QuantSignals, ReverseDCFResult
from tools.market.asset_resolver import resolve_asset
from tools.market.financial_autopsy import (
    calculate_piotroski_f_score, get_financial_autopsy, interest_and_profit, lasting_operating_income,
)
from core.equity_analytics.erp_policy import us_erp_policy
from core.equity_analytics.industry_betas import bottom_up_beta
from tools.market.industry_beta_map import BOTTOM_UP_EXCLUDED_SECTORS, resolve_damodaran_industry
from core.company_data.models import Part
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_data.yearly_margins import cycle_margin
from tools.market.company_facts_source import read_company_facts
from tools.market.latest_price import get_latest_price
from tools.market.fundamentals_currency import normalize_fundamentals
from tools.market.quant_engine import (
    compute_beta,
    compute_volatility,
    compute_mdd,
    compute_technical_indicators,
    compute_growth_rates,
    compute_price_percentile,
    create_atomic_market_snapshot,
    _get_price_history,
    compute_amihud_illiquidity_20d_with_metadata,
)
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
from core.equity_analytics.company_facts import check_share_count, checked_book_value, ev_to_ebitda
from core.equity_analytics.cash_earnings import amortization_addback_pct, fcf_after_sbc, operating_invested_capital
from core.equity_analytics.management_credibility import CredibilityAssessment, assess_management_credibility
from core.equity_analytics.sector_policy import (
    LENDER_SECTOR, is_asset_light_financial, is_balance_sheet_business, is_balance_sheet_sector, is_managed_care,
    lends_like_a_bank,
)
from core.equity_analytics.dupont_accrual import (
    compute_dupont_3factor,
    compute_sloan_accrual_ratio,
)
from core.equity_analytics.signal_audit import audit_signal_maturity
from tools.market.consensus_engine import compute_horizon_matched_expectation_gap
from tools.market.pit_fundamentals_ledger import compute_pit_multiple_bands
from tools.market.peer_valuation import fetch_peer_metrics, compute_peer_relative_score
from tools.market.earnings_momentum import fetch_earnings_revision_data, compute_earnings_revision_score
from tools.macro.evaluation import load_latest_macro_observables
from tools.macro.valuation import _find_dgs10_in_observables
from schemas.macro_schemas import MarketObservable
from tools.market.dcf_valuation import (
    capm_erp_pct,
    compute_dcf_valuation,
    derive_dcf_result,
    compute_institutional_reverse_dcf,
    is_dcf_excluded_sector,
)
from tools.market.ownership import compute_smart_money_flags, compute_canonical_insider_conviction
from tools.market.technical import compute_tactical_setup
from tools.market.sector_kpi_engine import compute_sector_kpis
from tools.market.equity_rules_engine import compute_deterministic_scorecard, load_latest_macro_regime_context

log = get_logger(__name__)

# Below this |correlation| a daily regression beta is noise (R^2 < 9 %): use a bottom-up beta.
LOW_BETA_CORRELATION = 0.30
# ThaiDEX SET50 ETF: daily history exists on Yahoo while ^SET.BK returns a single bar.
TH_BETA_PROXY_BENCHMARK = "TDEX.BK"

SHARE_COUNT_CONFLICT_REASON = "จำนวนหุ้นจาก Yahoo ไม่ตรงทั้งกับงบดุลและกับกำไรต่อหุ้น จึงประเมินมูลค่าต่อหุ้นไม่ได้"
COMPANY_DATA_TOO_OLD_REASON = "ดึงข้อมูลบริษัทใหม่จาก Yahoo ไม่ได้ และของเดิมเก่าเกินกว่าจะบอกว่าหุ้นถูกหรือแพง"
SHARE_COUNT_FLAGS = {
    "conflict": "share_count_conflict:market_data",
    "partly_confirmed": "share_count_partly_confirmed:market_data",
    "unchecked": "share_count_unchecked:market_data",
}


def _management_credibility_assessment(ticker: str) -> Optional[CredibilityAssessment]:
    """Promise-ledger credibility for the scorecard (penalty only); None when no ledger is cached."""
    from core.promise_check.scoring import compute_promise_scores
    from tools.market.adapters.transcript_vault_adapter import read_promise_ledger_if_present

    ledger = read_promise_ledger_if_present(ticker)
    if not ledger:
        return None
    try:
        scores = compute_promise_scores(ledger)
    except Exception as exc:  # a malformed ledger must not break the analysis
        log.warning("[CREDIBILITY] | ledger scoring failed | %s: %s", ticker, exc)
        return None
    call_dates = []
    for call in ledger.get("calls") or []:
        if call.get("retired") or call.get("status") != "ok":
            continue
        try:
            call_dates.append(datetime.strptime(str(call.get("date"))[:10], "%Y-%m-%d").date())
        except ValueError:
            continue
    return assess_management_credibility(
        scores.get("credibility"), scores.get("confidence"),
        max(call_dates) if call_dates else None, datetime.now(timezone.utc).date(),
    )


def _to_float(value: Optional[Decimal]) -> Optional[float]:
    return float(value) if value is not None else None


def _to_dec(value: Optional[float]) -> Optional[Decimal]:
    """Statement value as Decimal; None for missing or non-finite numbers."""
    if value is None:
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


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


def _two_decimals(value: Optional[float]) -> Optional[float]:
    """Only for what is shown: scores are worked out from the figure as it came."""
    amount = _to_dec(value)
    return None if amount is None else float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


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
        resolved = resolve_asset(ticker, market_hint=market)
        provider_symbol = resolved.provider_symbol or ticker.strip().upper()

        autopsy_result = get_financial_autopsy(resolved)
        autopsy = autopsy_result.snapshot

        data_ids = dict(autopsy.data_ids) if autopsy else {}
        old_parts = dict(autopsy.old_parts) if autopsy else {}
        may_judge_price = autopsy.may_judge_price if autopsy else True
        company_flags: list[str] = []
        try:
            profile = get_company_data().get(provider_symbol, Part.PROFILE)
            info = profile.content
            data_ids[Part.PROFILE.value] = profile.id
            if profile.is_old:
                old_parts[Part.PROFILE.value] = profile.day
                may_judge_price = may_judge_price and profile.may_judge_price(datetime.now(timezone.utc))
            elif not profile.is_whole:
                company_flags.append("company_data_half:profile")
        except Exception as e:
            log.warning("compute_equity_quant_signals: no company data for %s: %s", provider_symbol, e)
            info = {}

        company_flags += [f"company_data_old:{part}:{day}" for part, day in sorted(old_parts.items())]
        if autopsy and autopsy.ttm_period and autopsy.filed_on:
            company_flags.append(f"accounts_from_sec:{autopsy.ttm_period.fiscal_period_end[:10]}:{autopsy.filed_on}")
        if autopsy and autopsy.one_off_gain:
            gain = autopsy.one_off_gain
            sizes = [gain.reported] if gain.taken_out is None else [gain.reported, gain.taken_out]
            company_flags.append(":".join((
                "one_off_gain_unclear" if gain.taken_out is None else "one_off_gain_left_out", gain.period_end,
                *(f"{size / 1e6:.0f}" for size in sizes),
            )))
        if not may_judge_price:
            company_flags.append("company_data_too_old:valuation")

        # Reporting-currency basis: every money figure must be in the trading
        # currency before it meets price/market cap (ADRs, USD-reporting SET names).
        fundamentals_ccy = normalize_fundamentals(
            info, autopsy, market_currency="THB" if market == "TH" else "USD"
        )
        info = fundamentals_ccy.info
        autopsy = fundamentals_ccy.autopsy
        currency_blocked = not fundamentals_ccy.basis.is_usable
        facts = read_company_facts(info)

        # 0. Atomic Market Snapshot — Single Source of Truth for Price & Market Cap
        df_1y = None
        try:
            df_1y = _get_price_history(provider_symbol, "1y")
        except Exception as e:
            log.warning("compute_equity_quant_signals: _get_price_history failed for %s: %s", provider_symbol, e)

        atomic_snapshot, snapshot_flags = create_atomic_market_snapshot(
            provider_symbol=provider_symbol,
            df_1y=df_1y,
            info=info,
            market=market,
            quote_price=get_latest_price(provider_symbol) if df_1y is None or df_1y.empty else None,
        )
        analysis_price = atomic_snapshot.analysis_price
        share_check = check_share_count(
            facts.whole_company_shares,
            _to_dec(autopsy.periods[0].shares_outstanding) if (autopsy and autopsy.periods) else None,
            None if currency_blocked else facts.trailing_net_income,
            facts.trailing_eps,
        )
        share_count_flag = SHARE_COUNT_FLAGS.get(share_check.status)
        if share_check.status == "conflict":
            # Company value is price times this count, so neither is shown nor used.
            atomic_snapshot = atomic_snapshot.model_copy(update={
                "shares_outstanding": None, "market_cap": None, "market_cap_str": None, "market_cap_cents": None,
            })
            log.warning(
                "[SHARE COUNT] | %s | balance sheet x%.2f, earnings x%.2f | valuation withheld",
                provider_symbol, share_check.balance_sheet_ratio, share_check.earnings_ratio,
            )
        valuation_block = (
            f"currency_basis_unusable:{fundamentals_ccy.basis.status}" if currency_blocked
            else "share_count_conflict" if share_check.status == "conflict"
            else "company_data_too_old" if not may_judge_price
            else None
        )
        # Withheld for a figure that is wrong, not for one that is missing: the price may not be rated on P/E either.
        no_rating_reason = {
            "share_count_conflict": SHARE_COUNT_CONFLICT_REASON, "company_data_too_old": COMPANY_DATA_TOO_OLD_REASON,
        }.get(valuation_block)
        analysis_mcap = atomic_snapshot.market_cap
        shares_out = atomic_snapshot.shares_outstanding
        # Lender = financial-sector name with a loan book; card networks/exchanges are valued like industrials.
        asset_light_financial = is_asset_light_financial(resolved.raw_symbol)
        latest_p = autopsy.periods[0] if (autopsy and autopsy.periods) else None
        total_debt_raw = _to_float(facts.total_debt) or (latest_p.total_debt if (latest_p and not currency_blocked) else None)
        interest_exp, interest_period_ebit = interest_and_profit(autopsy) if latest_p else (info.get("interestExpense"), None)
        if latest_p and not currency_blocked and not asset_light_financial and not is_balance_sheet_sector(info.get("sector")) and lends_like_a_bank(
            *map(_to_dec, (interest_exp, interest_period_ebit, total_debt_raw, latest_p.current_assets, latest_p.total_revenue))
        ):
            # From here on every rule for lenders applies: no free cash flow value, no EV, financial peers.
            info = {**info, "sector": LENDER_SECTOR}
            company_flags.append(f"lends_like_a_bank:{abs(interest_exp) / 1e6:.0f}:{(total_debt_raw or 0.0) / 1e6:.0f}")
        is_lender = info.get("sector") in BOTTOM_UP_EXCLUDED_SECTORS and not asset_light_financial

        benchmark = "^SET.BK" if market == "TH" else "^GSPC"
        beta, beta_q = compute_beta(provider_symbol, benchmark=benchmark)
        beta_benchmark_flags: list[str] = []
        if market == "TH" and beta is None:
            # Yahoo serves only the latest bar for ^SET.BK; the SET50 tracker ETF stands in, flagged.
            proxy_beta, proxy_q = compute_beta(provider_symbol, benchmark=TH_BETA_PROXY_BENCHMARK)
            if proxy_beta is not None:
                beta, beta_q, benchmark = proxy_beta, proxy_q, TH_BETA_PROXY_BENCHMARK
                beta_benchmark_flags.append("beta_benchmark_proxy:beta")
        volatility_pct, vol_q = compute_volatility(provider_symbol)
        mdd_pct, mdd_q = compute_mdd(provider_symbol)
        tech, tech_q = compute_technical_indicators(provider_symbol)
        amihud_meta = compute_amihud_illiquidity_20d_with_metadata(
            df_1y,
            currency="THB" if market == "TH" else "USD",
        )
        amihud_illiquidity_20d = amihud_meta["value"]

        company_name = info.get("shortName")
        peer_sector = info.get("sector")

        ebitda_raw, cash_raw = _to_float(facts.ebitda), _to_float(facts.cash)
        # Book non-controlling interest from the latest balance sheet (already in trading currency).
        minority_interest_raw = (
            float(latest_p.minority_interest)
            if (latest_p and latest_p.minority_interest and latest_p.minority_interest > 0 and not currency_blocked)
            else 0.0
        )

        pe, forward_pe, trailing_eps, forward_eps = map(
            _to_float, (facts.trailing_pe, facts.forward_pe, facts.trailing_eps, facts.forward_eps)
        )
        book_value, book_value_from_accounts = checked_book_value(
            facts.book_value_per_share, facts.whole_company_shares,
            _to_dec(latest_p.stockholders_equity) if (latest_p and not currency_blocked) else None,
        )
        pb = _to_float(facts.price_to_book)
        if book_value_from_accounts:
            pb = round(analysis_price / float(book_value), 2) if analysis_price else None
        if share_check.status == "conflict" or (pb is not None and pb <= 0):
            pb = None
        # A lender's or insurer's cash belongs to its customers, so it cannot be taken off the price.
        ev_ratio = None if (currency_blocked or is_lender) else ev_to_ebitda(
            _to_dec(analysis_mcap), _to_dec(total_debt_raw), facts.cash, _to_dec(minority_interest_raw), facts.ebitda,
        )
        ev_ebitda = round(float(ev_ratio), 2) if ev_ratio is not None else None
        judged_pe = pe if may_judge_price else None
        value_score, value_flag = compute_value_score(
            judged_pe, *((pb, ev_ebitda) if may_judge_price else (None, None)),
            # Bank P/E 7-18 and P/B bands do not fit fee-based networks/exchanges: use the general bands.
            sector=None if asset_light_financial else peer_sector, market=market,
        )

        roe_raw = info.get("returnOnEquity")
        roe_pct = roe_raw * 100 if roe_raw is not None else None
        margin_raw = info.get("profitMargins")
        profit_margin_pct = margin_raw * 100 if margin_raw is not None else None
        fcf_debt_ratio = None
        if latest_p and not is_lender:
            fcf_debt = latest_p.total_debt if currency_blocked else total_debt_raw
            if latest_p.free_cash_flow is not None and fcf_debt:
                fcf_debt_ratio = latest_p.free_cash_flow / fcf_debt
        quality_score, quality_flag = compute_quality_score(roe_pct, profit_margin_pct, fcf_debt_ratio)

        growth_rates, growth_flags = compute_growth_rates(autopsy.periods if autopsy else [])
        # Score on the freshest exact YoY: latest 2-4 quarters vs the same quarters a year earlier
        # when Yahoo has them (it rarely has the 8 quarters a full TTM-vs-TTM needs); else annual.
        recent_growth = _newest_quarter_growth(info, getattr(autopsy, "trailing_quarters_growth", None) if autopsy else None)
        use_recent_growth = False
        if isinstance(recent_growth, dict) and recent_growth.get("revenue_growth_yoy_pct") is not None:
            if (recent_growth.get("quarters") or 0) >= 2:
                use_recent_growth = True
            else:
                # One quarter is noisy: only worth it when the annual figure is over ~6 months stale.
                try:
                    recent_end = datetime.strptime(str(recent_growth.get("period_end"))[:10], "%Y-%m-%d")
                    if autopsy and autopsy.periods and autopsy.periods[0].fiscal_period_end:
                        annual_end = datetime.strptime(str(autopsy.periods[0].fiscal_period_end)[:10], "%Y-%m-%d")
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

        if tech_q is not None and not tech_q.is_valid:
            rsi_14 = None
            macd_signal = None
            ma_cross = None
        else:
            rsi_14 = tech.get("rsi_14") if tech else None
            macd_signal = tech.get("macd_signal") if tech else None
            ma_cross = _ma_cross_label(info.get("fiftyDayAverage"), info.get("twoHundredDayAverage"))
        momentum_score, momentum_flag = compute_momentum_score(rsi_14, macd_signal, ma_cross)

        dividend_yield_raw = _to_float(facts.dividend_yield_at(_to_dec(analysis_price)))
        dividend_yield_pct = dividend_yield_raw * 100 if dividend_yield_raw is not None else None
        # Payout must cover the same trailing window as the TTM dividend yield; annual only as fallback.
        ttm_payout = autopsy.ttm_period.payout_ratio_pct if (autopsy and getattr(autopsy, "ttm_period", None)) else None
        payout_ratio_pct = ttm_payout if ttm_payout is not None else (
            autopsy.periods[0].payout_ratio_pct if (autopsy and autopsy.periods) else None
        )
        if payout_ratio_pct is None and (dividend_yield_pct == 0.0 or dividend_yield_raw == 0.0):
            payout_ratio_pct = 0.0
        dividend_score, dividend_flag = compute_dividend_score(dividend_yield_pct, payout_ratio_pct)

        de_ratio_pct = _to_float(facts.debt_to_equity_pct)
        current_ratio = info.get("currentRatio")
        solvency_score, solvency_flag = compute_solvency_score(de_ratio_pct, current_ratio)

        upside_pct, downside_pct = compute_price_target_outlook(
            analysis_price,
            target_mean=info.get("targetMeanPrice"),
            target_high=info.get("targetHighPrice"),
            target_low=info.get("targetLowPrice"),
        )

        adtv_local_currency, liquidity_flag = compute_trading_liquidity(
            info.get("averageVolume"), info.get("averageVolume10Day"), analysis_price, market
        )

        composite_score, composite_flag = compute_composite_score(
            value_score, quality_score, growth_score, momentum_score, dividend_score
        )
        composite_score_waterfall = compute_composite_score_waterfall(
            value_score, quality_score, growth_score, momentum_score, dividend_score
        )

        # Peer/Sector Relative Valuation — Contextual เท่านั้น ไม่รวมใน composite_score
        peer_metrics = fetch_peer_metrics(peer_sector, exclude_ticker=resolved.raw_symbol, market=market)
        peer_relative_score, pe_vs_peer_avg_pct, peer_count, peer_flag = compute_peer_relative_score(judged_pe, peer_metrics)

        # Historical Price Context — Contextual เท่านั้น ไม่รวมใน composite_score (ดู docstring
        # compute_price_percentile: เป็น percentile ของราคา ไม่ใช่ Valuation Multiple)
        price_percentile_5y, price_zscore_5y, price_pctile_q = compute_price_percentile(provider_symbol)

        # Earnings Momentum & Revisions — Contextual เท่านั้น ไม่รวมใน composite_score
        revision_data, revision_fetch_flag = fetch_earnings_revision_data(provider_symbol)
        eps_revision_net_30d, eps_estimate_change_30d_pct, earnings_momentum_score, revision_score_flag = (
            compute_earnings_revision_score(revision_data)
        )

        # Cash Flow & Capital Quality
        ttm_p = autopsy.ttm_period if (autopsy and hasattr(autopsy, "ttm_period") and autopsy.ttm_period) else None

        # Prioritize rolling 4-quarter TTM FCF over stale vendor attributes
        fcf_raw = (ttm_p.free_cash_flow if (ttm_p and ttm_p.free_cash_flow is not None) else None) or info.get("freeCashflow") or (latest_p.free_cash_flow if latest_p else None)
        fcf_yield_pct = round((fcf_raw / analysis_mcap) * 100.0, 2) if (not currency_blocked and fcf_raw is not None and analysis_mcap is not None and analysis_mcap > 0) else None
        
        # FCF Margin & OCF/NI: Prioritize consistent TTM period from autopsy
        if ttm_p and ttm_p.free_cash_flow is not None and ttm_p.total_revenue and ttm_p.total_revenue > 0:
            fcf_margin_pct = round((ttm_p.free_cash_flow / ttm_p.total_revenue) * 100.0, 2)
            fcf_margin_basis = "ttm"
        else:
            fcf_margin_basis = "annual_reported" if (latest_p and latest_p.free_cash_flow is not None) else "provider_mixed"
            # With an unusable currency basis only same-period statement pairs are comparable.
            fcf_period_val = latest_p.free_cash_flow if (latest_p and latest_p.free_cash_flow is not None) else (None if currency_blocked else fcf_raw)
            rev_period_val = latest_p.total_revenue if (latest_p and latest_p.total_revenue is not None) else (None if currency_blocked else info.get("totalRevenue"))
            fcf_margin_pct = round((fcf_period_val / rev_period_val) * 100.0, 2) if (fcf_period_val is not None and rev_period_val is not None and rev_period_val > 0) else None

        # FCF CAGR 3Y
        fcf_cagr_3y = None
        if autopsy and autopsy.periods and len(autopsy.periods) >= 4:
            fcf_latest = autopsy.periods[0].free_cash_flow
            fcf_3y_ago = autopsy.periods[3].free_cash_flow
            if fcf_latest is not None and fcf_3y_ago is not None and fcf_latest > 0 and fcf_3y_ago > 0:
                fcf_cagr_3y = round((((fcf_latest / fcf_3y_ago) ** (1.0 / 3.0)) - 1.0) * 100.0, 2)

        ocf_raw = (ttm_p.operating_cash_flow if (ttm_p and ttm_p.operating_cash_flow is not None) else None) or info.get("operatingCashflow") or (latest_p.operating_cash_flow if latest_p else None)
        if ttm_p and ttm_p.operating_cash_flow is not None and ttm_p.net_income and ttm_p.net_income > 0:
            ocf_to_net_income = round(ttm_p.operating_cash_flow / ttm_p.net_income, 2)
        else:
            ocf_period_val = latest_p.operating_cash_flow if (latest_p and latest_p.operating_cash_flow is not None) else ocf_raw
            net_inc_period_val = latest_p.net_income if (latest_p and latest_p.net_income is not None) else None
            ocf_to_net_income = round(ocf_period_val / net_inc_period_val, 2) if (ocf_period_val is not None and net_inc_period_val is not None and net_inc_period_val > 0) else None

        net_debt_ebitda = round((total_debt_raw - cash_raw) / ebitda_raw, 2) if (total_debt_raw is not None and cash_raw is not None and ebitda_raw is not None and ebitda_raw > 0) else None

        # GAAP Operating Income (prioritized over vendor EBIT)
        op_income_val = (latest_p.operating_income if (latest_p and latest_p.operating_income is not None) else None) or (latest_p.ebit if latest_p else None)
        ebit_val = latest_p.ebit if latest_p else None
        tax_exp = latest_p.tax_expense if latest_p else None
        pretax_inc = latest_p.income_before_tax if latest_p else None

        interest_coverage = round(interest_period_ebit / interest_exp, 2) if (interest_period_ebit is not None and interest_exp is not None and interest_exp > 0) else None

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
        tot_eq = (latest_p.stockholders_equity if latest_p else None) or info.get("totalStockholderEquity") or info.get("stockholderEquity")
        # ROIC mixes statement income with info debt/cash, so it needs a usable currency basis.
        # Invested capital comes from the same fiscal year-end as the operating income; current
        # provider debt/cash is used only when that balance sheet is incomplete.
        if latest_p and latest_p.total_debt is not None and latest_p.stockholders_equity is not None and latest_p.cash_and_equivalents is not None:
            roic_debt = latest_p.total_debt_with_leases if latest_p.total_debt_with_leases is not None else latest_p.total_debt
            roic_eq, roic_cash = latest_p.stockholders_equity, latest_p.cash_and_equivalents
        else:
            roic_debt, roic_eq, roic_cash = total_debt_raw, tot_eq, cash_raw
        if op_income_val is not None and not currency_blocked:
            nopat = op_income_val * (1.0 - tax_rate)
            if roic_debt is not None and roic_eq is not None and roic_cash is not None:
                inv_cap = roic_debt + roic_eq - roic_cash
                if inv_cap > 0:
                    roic_pct = round((nopat / inv_cap) * 100.0, 2)
                elif latest_p and latest_p.total_assets and latest_p.current_liabilities:
                    # Net Cash Tech Company: Use Operating Invested Capital (Total Assets - Current Liabilities)
                    op_inv_cap = latest_p.total_assets - latest_p.current_liabilities
                    if op_inv_cap > 0:
                        roic_pct = round((nopat / op_inv_cap) * 100.0, 2)
            elif tot_eq is not None and tot_eq > 0:
                roic_pct = round((nopat / tot_eq) * 100.0, 2)
            # Organic growth earns on operating capital: goodwill and acquired intangibles are the
            # price of past acquisitions, so ROIC including them understates the return on new
            # capital and g / ROIC eats most of a serial acquirer's NOPAT. Same-year EBITA
            # (operating income + acquired-intangible amortisation) is the matching numerator.
            if latest_p and (latest_p.goodwill or latest_p.other_intangible_assets):
                # When acquired intangibles exceed the remaining book capital (ROP-style roll-ups),
                # excluding them leaves nothing to divide by; fall back to excluding goodwill only.
                op_capital = operating_invested_capital(
                    _to_dec(roic_debt), _to_dec(roic_eq), _to_dec(roic_cash),
                    _to_dec(latest_p.goodwill), _to_dec(latest_p.other_intangible_assets),
                ) or operating_invested_capital(
                    _to_dec(roic_debt), _to_dec(roic_eq), _to_dec(roic_cash), _to_dec(latest_p.goodwill),
                )
                amort_annual = latest_p.amortization_of_intangibles or 0.0
                if op_capital is not None:
                    ebita_nopat = Decimal(str(op_income_val + amort_annual)) * (Decimal("1") - Decimal(str(tax_rate)))
                    roic_operating_pct = float((ebita_nopat / op_capital * Decimal("100")).quantize(Decimal("0.01")))
        # Reverse DCF reinvestment (g / ROIC) uses ROIC on operating capital when the balance sheet
        # has it; the reported roic_pct stays the all-in figure for quality scoring and display.
        reinvestment_roic_pct = roic_operating_pct if roic_operating_pct is not None else roic_pct
        roic_basis_flag = "roic_operating_capital_reinvestment:dcf" if roic_operating_pct is not None else None
        if is_managed_care(info.get("industry")):
            # Premium growth needs statutory capital: with goodwill removed, operating capital is
            # near zero (ELV ROIC ~680 %) and growth would look free. Price it on ROE instead.
            if roe_pct is not None and roe_pct > 0:
                reinvestment_roic_pct = round(roe_pct, 2)
                roic_basis_flag = "reinvestment_on_regulatory_equity:dcf"
            else:
                roic_basis_flag = "regulatory_equity_roe_unavailable:dcf"

        # Lenders: deposits/loans run through operating cash flow and debt is raw material, so FCF,
        # OCF/NI and ROIC say nothing about a bank or insurer. Drop them instead of scoring noise.
        financials_flags: list[str] = []
        if is_lender:
            fcf_yield_pct = fcf_margin_pct = fcf_cagr_3y = ocf_to_net_income = roic_pct = roic_operating_pct = None
            financials_flags.append("fcf_metrics_not_applicable:financials")
        fcf_quality_score, fcf_q_flag = compute_fcf_quality_score(fcf_yield_pct, ocf_to_net_income)
        if financials_flags:
            fcf_q_flag = None
        debt_quality_score, debt_q_flag = compute_debt_quality_score(interest_coverage, net_debt_ebitda)

        # DCF Valuation Engine
        fcf_per_share = (fcf_raw / shares_out) if (fcf_raw is not None and shares_out is not None and shares_out > 0) else 0.0
        macro_registry = load_latest_macro_observables()

        # Ensure fresh 10Y yield for US equities if vault snapshot is stale (non-mock, non-test environment)
        if market == "US" and "PYTEST_CURRENT_TEST" not in os.environ and isinstance(macro_registry, dict) and "MagicMock" not in type(macro_registry).__name__ and macro_registry:
            now_dt = datetime.now(timezone.utc)
            dgs10_val, dgs10_id = _find_dgs10_in_observables(list(macro_registry.values()))
            obs_item = macro_registry.get(dgs10_id) if dgs10_id else None
            obs_date_str = getattr(obs_item, "observed_at", None) if obs_item else None
            is_dgs10_stale = True
            if obs_date_str and isinstance(obs_date_str, str):
                try:
                    obs_d = datetime.strptime(obs_date_str[:10], "%Y-%m-%d").date()
                    if (now_dt.date() - obs_d).days <= 7:
                        is_dgs10_stale = False
                except Exception:
                    pass
            if is_dgs10_stale and obs_item and getattr(obs_item, "source_file", "") != "mock" and "MagicMock" not in type(obs_item).__name__:
                try:
                    import yfinance as yf
                    with check("macro.markets", "^TNX") as answer:
                        tnx_ticker = yf.Ticker("^TNX")
                        live_tnx = answer.got(tnx_ticker.fast_info.get("lastPrice"))
                    if live_tnx and float(live_tnx) > 0:
                        today_str = now_dt.strftime("%Y-%m-%d")
                        macro_registry["obs_dgs10_live"] = MarketObservable(
                            observable_id="obs_dgs10_live",
                            asset_bucket="fixed_income",
                            region="US",
                            indicator="10-Year Treasury Constant Maturity Rate",
                            value=f"{float(live_tnx):.2f}",
                            unit="%",
                            observed_at=today_str,
                            source_file="live_market",
                            provider="Yahoo Finance (^TNX)",
                            confidence="high",
                            is_valid=True,
                            observable_type="economic_indicator",
                        )
                except Exception as tnx_err:
                    log.warning("Could not fetch live ^TNX for fresh DCF: %s", tnx_err)

        # D&A from the same period as the EBIT below (TTM when TTM EBIT exists).
        ttm_ebit_present = bool(ttm_p and (ttm_p.operating_income is not None or ttm_p.ebit is not None))
        dcf_depreciation = (
            ttm_p.depreciation if ttm_ebit_present else (latest_p.depreciation if latest_p else None)
        )
        ttm_operating_income = lasting_operating_income(autopsy) if autopsy else None
        dcf_ebit = (
            float(ttm_operating_income)
            if (ttm_p and ttm_p.operating_income is not None)
            else (
                float(ttm_p.ebit)
                if (ttm_p and ttm_p.ebit is not None)
                else op_income_val
            )
        )

        # Cost-of-equity beta: a regression beta that barely co-moves with the index carries no
        # information, so US names with |correlation| < 0.30 (or no beta) use a bottom-up beta.
        ke_beta_override: Optional[float] = None
        beta_basis_flags: list[str] = []
        beta_basis: dict[str, str] = {"beta_source": "blume_regression", "beta_benchmark": benchmark}
        beta_corr = beta_q.correlation if beta_q is not None else None
        if beta_corr is not None:
            beta_basis["beta_correlation"] = str(beta_corr)
        low_corr = beta_corr is not None and abs(beta_corr) < LOW_BETA_CORRELATION
        if low_corr:
            beta_basis_flags.append("beta_low_correlation:beta")
        if market == "US" and (low_corr or beta is None):
            sector_label = info.get("sector")
            dmd_industry, match_level = resolve_damodaran_industry(info.get("industry"), sector_label)
            mcap_for_de = analysis_mcap if (analysis_mcap and analysis_mcap > 0) else None
            if is_lender:
                pass  # lenders: debt is operating raw material, Hamada relevering does not apply
            elif dmd_industry is None or mcap_for_de is None:
                beta_basis_flags.append("industry_beta_unmapped:dcf")
            else:
                de_ratio = Decimal(str(total_debt_raw or 0.0)) / Decimal(str(mcap_for_de))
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
        th_dcf_disabled = market == "TH" and not is_dcf_excluded_sector(peer_sector or info.get("sector"))
        # Canonical SEC Form 4 Insider Conviction & Smart Money Integration
        insider_conviction, ins_flags = compute_canonical_insider_conviction(provider_symbol, market=market)
        has_filtered_form4 = bool(
            insider_conviction
            and insider_conviction.status not in ("unavailable", "not_applicable")
            and insider_conviction.data_status == "available"
        )
        if has_filtered_form4:
            smart_money_flags, ownership_flags = compute_smart_money_flags(
                provider_symbol,
                info,
                has_10b51_filtered_data=True,
                discretionary_buy_count=insider_conviction.open_market_p_count_90d,
                discretionary_sell_count=insider_conviction.unflagged_s_count_90d,
            )
        else:
            smart_money_flags, ownership_flags = compute_smart_money_flags(provider_symbol, info)

        # Net Shareholder Yield (Dividend + Buyback - Dilution)
        latest_sh = (autopsy.periods[0].shares_outstanding if (autopsy and autopsy.periods) else None) or shares_out
        prev_sh = (autopsy.periods[1].shares_outstanding if (autopsy and len(autopsy.periods) >= 2) else None)
        net_buyback_yield_pct, net_shareholder_yield_pct, dilution_flag = compute_net_shareholder_yield(
            dividend_yield_pct, latest_sh, prev_sh
        )

        # Declarative Sector KPIs
        sector_kpis_summary = compute_sector_kpis(
            "" if asset_light_financial else (peer_sector or ""),
            autopsy.periods if autopsy else [],
            industry=info.get("industry"),
            ttm_period=ttm_p,
        )
        sector_kpis_dict = sector_kpis_summary.model_dump() if sector_kpis_summary else None

        # DuPont 3-Factor & Sloan Accrual Analysis (period-consistent & non-silent error reporting)
        dupont_dict = None
        sloan_dict = None
        dupont_sloan_flags: list[str] = []
        dupont_basis = "unavailable_missing_inputs"
        sloan_basis = "unavailable_missing_inputs"
        if autopsy and autopsy.periods:
            dp_p0 = next(
                (
                    cand
                    for cand in autopsy.periods
                    if getattr(cand, "net_income", None) is not None
                    and getattr(cand, "total_revenue", None) is not None
                    and getattr(cand, "total_assets", None) is not None
                    and getattr(cand, "stockholders_equity", None) is not None
                ),
                autopsy.periods[0],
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
                    log.warning("DuPont calculation failed for %s: %s", provider_symbol, exc)
                    dupont_sloan_flags.append("dupont_calculation_failed:quality")
                    dupont_basis = "calculation_failed"

            sl_idx = next(
                (
                    idx
                    for idx, cand in enumerate(autopsy.periods)
                    if getattr(cand, "net_income", None) is not None
                    and getattr(cand, "operating_cash_flow", None) is not None
                    and getattr(cand, "total_assets", None) is not None
                ),
                0,
            )
            sl_p0 = autopsy.periods[sl_idx]
            sl_p0_type = getattr(sl_p0, "period_type", None)
            sl_p0_end = str(getattr(sl_p0, "fiscal_period_end", "") or "")
            sl_p1 = None
            for cand in autopsy.periods[sl_idx + 1 :]:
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

            sloan_not_applicable = is_balance_sheet_business(peer_sector or info.get("sector"), resolved.raw_symbol)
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
                    log.warning("Sloan accrual calculation failed for %s: %s", provider_symbol, exc)
                    dupont_sloan_flags.append("sloan_calculation_failed:quality")
                    sloan_basis = "calculation_failed"

        # -------------------------------------------------------------
        # Institutional 4-Pillar Integration
        # -------------------------------------------------------------
        # 1. Piotroski F-Score
        sector_name = peer_sector or info.get("sector")
        piotroski_breakdown = calculate_piotroski_f_score(autopsy.periods if autopsy else [], sector=sector_name, ticker=resolved.raw_symbol)

        # 2. Reported EBIT Margin & Base Revenue Extraction (Harmonized to TTM Run-rate)
        margin_flags: List[str] = []

        if ttm_p and ttm_p.total_revenue and ttm_p.total_revenue > 0:
            rev_base = float(ttm_p.total_revenue)
            base_revenue_period_type = "ttm"
        else:
            ttm_rev = info.get("totalRevenue")
            ann_rev = latest_p.total_revenue if (latest_p and latest_p.total_revenue) else None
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
        if ttm_p and ttm_p.operating_income is not None and ttm_p.total_revenue and ttm_p.total_revenue > 0:
            reported_ebit_margin_pct = round((ttm_operating_income / ttm_p.total_revenue) * 100.0, 2)
            margin_source_tier = "filing_authoritative"
            margin_period_type = "ttm"
            margin_fiscal_period = "TTM (GAAP 10-Q)"
            if ttm_operating_income != ttm_p.operating_income:
                margin_fiscal_period = "TTM (GAAP 10-Q ไม่รวมกำไรครั้งเดียว)"
        elif base_revenue_period_type == "ttm" and info.get("operatingMargins") is not None:
            reported_ebit_margin_pct = round(info["operatingMargins"] * 100.0, 2)
            margin_source_tier = "primary_best_effort"
            margin_period_type = "ttm"
            margin_fiscal_period = "TTM"
        elif latest_p and latest_p.operating_income is not None and latest_p.total_revenue and latest_p.total_revenue > 0:
            reported_ebit_margin_pct = round((latest_p.operating_income / latest_p.total_revenue) * 100.0, 2)
            margin_source_tier = latest_p.source_tier or (autopsy.source_tier if autopsy else None) or "unknown"
            margin_period_type = latest_p.period_type or "unknown"
            margin_fiscal_period = latest_p.fiscal_period_end or "FY"
        elif latest_p and latest_p.ebit is not None and latest_p.total_revenue and latest_p.total_revenue > 0:
            reported_ebit_margin_pct = round((latest_p.ebit / latest_p.total_revenue) * 100.0, 2)
            margin_source_tier = latest_p.source_tier or (autopsy.source_tier if autopsy else None) or "unknown"
            margin_period_type = latest_p.period_type or "unknown"
            margin_fiscal_period = latest_p.fiscal_period_end or "FY"
            if margin_source_tier == "unknown":
                margin_flags.append("unknown_financial_source_tier:dcf")
            if margin_period_type == "unknown":
                margin_flags.append("unknown_financial_period_type:dcf")
        elif info.get("operatingMargins") is not None:
            reported_ebit_margin_pct = round(info["operatingMargins"] * 100.0, 2)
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
        if autopsy and autopsy.periods:
            ann_periods = [p for p in autopsy.periods if getattr(p, "period_type", "") == "annual"]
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
            _to_dec(p.operating_income) / _to_dec(p.total_revenue) * 100
            for p in sorted(autopsy.periods if autopsy else [], key=lambda p: str(p.fiscal_period_end or ""))
            if p.period_type == "annual" and p.operating_income is not None and p.total_revenue and p.total_revenue > 0
        ]

        # Fallback reinvestment rate, used by the reverse DCF only when ROIC is unavailable.
        reinvest_pct = 10.0
        raw_hist_growth = growth_rates.get("revenue_growth_yoy_pct")
        # Street growth = analyst revenue consensus (next FY vs current FY), not trailing quarter YoY.
        street_growth_pct = (revision_data or {}).get("revenue_growth_next_year_pct")
        if street_growth_pct is not None and not math.isfinite(street_growth_pct):
            street_growth_pct = None
        if street_growth_pct is None:
            margin_flags.append("revenue_consensus_unavailable:growth")

        # Fundamental growth = historical net reinvestment rate x return on capital.
        fundamental_growth_pct = None
        return_on_capital = roic_pct if (roic_pct is not None and roic_pct > 0) else (
            roe_pct if (roe_pct is not None and roe_pct > 0) else None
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
        if valuation_block:
            reverse_dcf_result = ReverseDCFResult(
                status="unavailable",
                is_eligible=True,
                exclusion_reason=valuation_block,
                # Without this the scorecard would still rate the price on P/E alone.
                is_actionable=no_rating_reason is None,
                actionability_reason=no_rating_reason,
                solver_status="no_solution",
                valuation_verdict="unavailable",
                consensus_target_price=info.get("targetMeanPrice"),
                consensus_target_high=info.get("targetHighPrice"),
                consensus_target_low=info.get("targetLowPrice"),
            )
            rdcf_flags = [f"{valuation_block.split(':')[0]}:reverse_dcf"]
        elif th_dcf_disabled:
            reverse_dcf_result = ReverseDCFResult(
                status="unavailable",
                is_eligible=False,
                exclusion_reason="th_dcf_disabled",
                solver_status="no_solution",
                valuation_verdict="unavailable",
                consensus_target_price=info.get("targetMeanPrice"),
                consensus_target_high=info.get("targetHighPrice"),
                consensus_target_low=info.get("targetLowPrice"),
            )
            rdcf_flags = []
        else:
            # Cash-earnings inputs from one period: TTM when the revenue base is TTM, else the latest year.
            ce_period = ttm_p if (base_revenue_period_type == "ttm" and ttm_p is not None) else latest_p
            ce_addback = None
            ce_fcf_after_sbc = None
            if ce_period is not None and not currency_blocked:
                # Goodwill is a balance-sheet item: TTM periods carry none, so use the latest annual.
                ce_goodwill = ce_period.goodwill if ce_period.goodwill is not None else (latest_p.goodwill if latest_p else None)
                addback_dec = amortization_addback_pct(
                    _to_dec(ce_period.amortization_of_intangibles), _to_dec(ce_period.total_revenue), _to_dec(ce_goodwill),
                )
                ce_addback = float(addback_dec) if addback_dec is not None else None
                if addback_dec is None and (ce_period.amortization_of_intangibles or 0) > 0:
                    cash_earnings_flags.append("amortization_addback_rejected_no_goodwill:dcf")
                fcf_sbc_dec = fcf_after_sbc(_to_dec(ce_period.free_cash_flow), _to_dec(ce_period.stock_based_compensation))
                ce_fcf_after_sbc = float(fcf_sbc_dec) if fcf_sbc_dec is not None else None
                if fcf_sbc_dec is not None and ce_period.stock_based_compensation is None:
                    cash_earnings_flags.append("sbc_unavailable_treated_as_zero:dcf")
            reverse_dcf_result, rdcf_flags = compute_institutional_reverse_dcf(
                ticker=resolved.raw_symbol.strip().upper(),
                market=market,
                current_price=analysis_price or 0.0,
                shares_outstanding=shares_out or 0.0,
                base_revenue=rev_base,
                base_ebit_margin_pct=reported_ebit_margin_pct,
                tax_rate=tax_rate,
                reinvestment_rate_pct=reinvest_pct,
                beta=beta,
                total_debt=total_debt_raw or 0.0,
                minority_interest=minority_interest_raw,
                cash_and_equivalents=cash_raw or 0.0,
                interest_expense=interest_exp,
                interest_period_ebit=interest_period_ebit,
                macro_registry=macro_registry,
                sector=sector_name,
                forecast_revenue_growth_pct=forecast_rev_growth,
                expected_dividend_per_share=(dividend_yield_raw or 0.0) * (analysis_price or 0.0),
                ebit_margin_fiscal_period=margin_fiscal_period,
                ebit_margin_period_type=margin_period_type,
                ebit_margin_source_tier=margin_source_tier,
                consensus_target_price=info.get("targetMeanPrice"),
                consensus_target_high=info.get("targetHighPrice"),
                consensus_target_low=info.get("targetLowPrice"),
                analyst_count=info.get("numberOfAnalystOpinions"),
                base_revenue_period_type=base_revenue_period_type,
                roe_pct=roe_pct,
                book_value_per_share=_to_float(book_value),
                dividend_yield_pct=dividend_yield_pct,
                historical_financials=historical_3y if historical_3y else None,
                cycle_margin_pct=_to_float(cycle_margin(
                    provider_symbol, yearly_margins, _to_dec(reported_ebit_margin_pct), market,
                )) if reported_ebit_margin_pct and not is_dcf_excluded_sector(sector_name) else None,
                base_roic_pct=reinvestment_roic_pct,
                cost_of_equity_beta_override=ke_beta_override,
                acquired_amortization_pct=ce_addback,
                ttm_fcf_after_sbc=ce_fcf_after_sbc,
            )

        if valuation_block:
            # Fundamentals in another currency than the price, an unreliable share count or old figures: no target price.
            dcf_result, dcf_flags = None, [f"{valuation_block.split(':')[0]}:dcf"]
        elif th_dcf_disabled:
            dcf_result, dcf_flags = None, ["th_dcf_disabled:dcf"]
        elif (derived_dcf := derive_dcf_result(reverse_dcf_result)) is not None:
            # One engine: the forward DCF view is the reverse DCF's own bear / base / bull values.
            dcf_result, dcf_flags = derived_dcf, ["dcf_unified_with_reverse:dcf"]
        else:
            # No reverse valuation (e.g. negative EBIT): the FCF-growth model is the only forward view.
            dcf_result, dcf_flags = compute_dcf_valuation(
                sector=peer_sector or info.get("sector"),
                ticker=resolved.raw_symbol.strip().upper(),
                market=market,
                current_price=analysis_price or 0.0,
                beta=beta,
                fcf_per_share=fcf_per_share,
                market_cap=analysis_mcap or 0.0,
                total_debt=total_debt_raw or 0.0,
                minority_interest=minority_interest_raw,
                interest_expense=interest_exp,
                interest_period_ebit=interest_period_ebit,
                tax_rate=tax_rate,
                fcf_cagr_3y=fcf_cagr_3y,
                macro_registry=macro_registry,
                forward_eps=forward_eps,
                trailing_eps=trailing_eps,
                cash_and_equivalents=cash_raw or 0.0,
                ebit=dcf_ebit,
                depreciation=dcf_depreciation,
                consensus_revenue_growth_pct=(revision_data or {}).get("revenue_growth_next_year_pct"),
                cost_of_equity_beta_override=ke_beta_override,
            )
            if dcf_result is not None:
                dcf_flags = [*dcf_flags, "generic_fcf_growth_fallback:dcf"]

        # 4. Tactical Setup (S/R, ATR, Stage, Tactical R:R) with shared price history
        tactical_setup, tac_flags = compute_tactical_setup(
            provider_symbol, market=market, current_price=analysis_price, price_history_df=df_1y
        )

        # 5. Canonical SEC Form 4 Insider Conviction (computed above with Smart Money)
        now_iso = datetime.now(timezone.utc).isoformat()
        as_of_date = atomic_snapshot.latest_ohlcv_date or now_iso[:10]

        # 5b. Point-in-Time Signal Maturity Guard (embargo buffer check)
        signal_maturity_basis = "not_evaluated"
        signal_maturity_passed: Optional[bool] = None
        signal_audit_flags: list[str] = []
        if autopsy and autopsy.periods:
            latest_disclosure = (
                getattr(autopsy.periods[0], "reported_at", None)
                or getattr(autopsy.periods[0], "fiscal_period_end", None)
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
        if revision_data is not None:
            consensus_payload = dict(revision_data)
            if "trend_0y" not in consensus_payload:
                consensus_payload["trend_0y"] = {
                    "current_estimate": revision_data.get("estimate_current"),
                    "estimate_30d_ago": revision_data.get("estimate_30d_ago"),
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
        try:
            pit_bands = compute_pit_multiple_bands(
                resolved.raw_symbol.strip().upper(),
                current_pe=judged_pe,
            )
            pit_bands_status = pit_bands.status
            pit_observations_count = pit_bands.observations_count
            pit_bands_dict = pit_bands.model_dump()
        except Exception as pit_err:
            log.debug("compute_pit_multiple_bands skipped for %s: %s", provider_symbol, pit_err)

        flags = [
            f for f in [
                *company_flags, *snapshot_flags, share_count_flag,
                "book_value_from_accounts:market_data" if (book_value_from_accounts and pb is not None) else None,
                value_flag if may_judge_price else None, quality_flag, momentum_flag, *growth_flags, growth_score_flag,
                dividend_flag, solvency_flag, liquidity_flag, composite_flag, peer_flag if may_judge_price else None,
                revision_fetch_flag or revision_score_flag, fcf_q_flag, debt_q_flag,
                fundamentals_ccy.flag, *dcf_flags, *ownership_flags, *rdcf_flags, *tac_flags, *ins_flags, *margin_flags, *beta_basis_flags, *beta_benchmark_flags, *financials_flags,
                tax_policy_flag, dilution_flag, *dupont_sloan_flags, *signal_audit_flags, roic_basis_flag, *cash_earnings_flags,
            ] if f
        ]
        for name, q in [
            ("beta", beta_q), ("volatility", vol_q), ("mdd", mdd_q), ("technical_indicators", tech_q),
            ("price_percentile", price_pctile_q),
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
            **fundamentals_ccy.metric_basis(),
            **beta_basis,
        }

        signals = QuantSignals(
            ticker=resolved.raw_symbol.strip().upper(),
            market=market,
            company_name=company_name,
            value_score=value_score,
            quality_score=quality_score,
            momentum_score=momentum_score,
            beta=beta,
            volatility_pct=volatility_pct,
            mdd_pct=mdd_pct,
            upside_pct=upside_pct,
            downside_pct=downside_pct,
            pe_ratio=_two_decimals(pe),
            forward_pe=_two_decimals(forward_pe),
            pb_ratio=_two_decimals(pb),
            ev_ebitda=ev_ebitda,
            revenue_growth_yoy_pct=growth_rates["revenue_growth_yoy_pct"],
            net_income_growth_yoy_pct=growth_rates["net_income_growth_yoy_pct"],
            recent_revenue_growth_yoy_pct=(recent_growth or {}).get("revenue_growth_yoy_pct"),
            recent_net_income_growth_yoy_pct=(recent_growth or {}).get("net_income_growth_yoy_pct"),
            growth_score=growth_score,
            dividend_yield_pct=_two_decimals(dividend_yield_pct),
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
            peer_sector=peer_sector,
            peer_count=peer_count,
            pe_vs_peer_avg_pct=pe_vs_peer_avg_pct,
            peer_relative_score=peer_relative_score,
            price_percentile_5y=price_percentile_5y,
            price_zscore_5y=price_zscore_5y,
            eps_revision_net_30d=eps_revision_net_30d,
            eps_estimate_change_30d_pct=eps_estimate_change_30d_pct,
            earnings_momentum_score=earnings_momentum_score,
            dcf_result=dcf_result,
            smart_money_flags=smart_money_flags,
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            data_quality_flags=flags,
            piotroski_breakdown=piotroski_breakdown,
            reverse_dcf_result=reverse_dcf_result,
            tactical_setup=tactical_setup,
            insider_conviction=insider_conviction,
            atomic_market_snapshot=atomic_snapshot,
            raw_analysis_price=atomic_snapshot.latest_ohlcv_close,
            raw_analysis_price_str=atomic_snapshot.raw_analysis_price_str,
            metric_basis=metric_basis,
            sector_kpis=sector_kpis_dict,
            net_buyback_yield_pct=net_buyback_yield_pct,
            net_shareholder_yield_pct=net_shareholder_yield_pct,
            dupont_breakdown=dupont_dict,
            sloan_accrual=sloan_dict,
            composite_score_waterfall=composite_score_waterfall,
        )

        # 6. Guidance Extraction & Verification (Phase 1 & v3.1)
        autopsy_periods = autopsy.periods if autopsy and autopsy.periods else []

        from tools.market.guidance_engine import extract_verified_earnings_guidance
        guidance_context, guidance_flags = extract_verified_earnings_guidance(
            ticker=resolved.raw_symbol.strip().upper(),
            target_fiscal_period=autopsy_periods[0].fiscal_period_end if autopsy_periods else None,
        )
        for gf in guidance_flags:
            if gf not in flags:
                flags.append(gf)
        signals.earnings_guidance_context = guidance_context

        # 3-Tier Margin Metrics & Provenance (P1.6)
        # 4-Tier Margin Metrics & Provenance
        from schemas.micro_quant_schemas import MarginMetricItem
        gaap_margin_item = None
        if ttm_p and ttm_p.operating_income is not None and ttm_p.total_revenue and ttm_p.total_revenue > 0:
            gaap_margin_item = MarginMetricItem(
                value_pct=round((ttm_p.operating_income / ttm_p.total_revenue) * 100.0, 2),
                period_end=ttm_p.fiscal_period_end,
                period_type="ttm",
                definition=(
                    "Standardized Rolling 4-Quarter TTM GAAP Operating Margin" if ttm_p.operating_income_is_filed
                    else "Rolling 4-Quarter Operating Margin, special items may be left out"
                ),
                source_provenance=(
                    "SEC, as filed" if ttm_p.source == "sec"
                    else "Yahoo Finance, as filed" if ttm_p.operating_income_is_filed else "Yahoo Finance"
                ),
            )
        elif latest_p and latest_p.operating_income is not None and latest_p.total_revenue and latest_p.total_revenue > 0:
            gaap_margin_item = MarginMetricItem(
                value_pct=round((latest_p.operating_income / latest_p.total_revenue) * 100.0, 2),
                period_end=latest_p.fiscal_period_end,
                period_type=latest_p.period_type or "annual",
                definition=(
                    "Standardized Annual GAAP Operating Margin" if latest_p.operating_income_is_filed
                    else "Annual Operating Margin, special items may be left out"
                ),
                source_provenance="Yahoo Finance, as filed" if latest_p.operating_income_is_filed else "Yahoo Finance",
            )
        without_gain_item = None
        if gaap_margin_item and gaap_margin_item.period_type == "ttm" and ttm_operating_income != ttm_p.operating_income:
            gain = autopsy.one_off_gain
            without_gain_item = MarginMetricItem(
                value_pct=round((ttm_operating_income / ttm_p.total_revenue) * 100.0, 2),
                period_end=ttm_p.fiscal_period_end,
                period_type="ttm",
                definition=(
                    f"Operating margin used in the valuation: {gain.taken_out / 1e6:,.0f} million of a one-off gain of "
                    f"{gain.reported / 1e6:,.0f} million in the period to {gain.period_end} is left out"
                ),
                source_provenance=f"SEC {gain.report}, filed {gain.filed_on}",
            )
        before_special_item = None
        margin_p = ttm_p if (gaap_margin_item and gaap_margin_item.period_type == "ttm") else latest_p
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
        if guidance_context and guidance_context.verified_claims:
            for claim in guidance_context.verified_claims:
                if claim.metric_name in ("non_gaap_operating_margin_midpoint_pct", "non_gaap_operating_margin_pct"):
                    non_gaap_margin_item = MarginMetricItem(
                        value_pct=claim.numeric_value,
                        period_end=guidance_context.fiscal_quarter,
                        period_type="guidance_forward",
                        definition="Non-GAAP Operating Margin Guidance",
                        source_provenance=f"Earnings Call ({guidance_context.source_note_path})",
                    )
                    break
        historical_gaap_item = None
        if autopsy and autopsy.periods and len(autopsy.periods) >= 2:
            fy_p = next((p for p in autopsy.periods if p.period_type == "annual"), autopsy.periods[-1])
            if fy_p and fy_p.operating_income and fy_p.total_revenue and fy_p.total_revenue > 0:
                historical_gaap_item = MarginMetricItem(
                    value_pct=round((fy_p.operating_income / fy_p.total_revenue) * 100.0, 2),
                    period_end=fy_p.fiscal_period_end,
                    period_type="annual",
                    definition="Historical Annual Operating Margin",
                    source_provenance="Yahoo Finance, as filed" if fy_p.operating_income_is_filed else "Yahoo Finance",
                )
        provider_ebit_item = None
        if info.get("operatingMargins") is not None:
            provider_ebit_item = MarginMetricItem(
                value_pct=round(info["operatingMargins"] * 100.0, 2),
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
                **(autopsy.model_dump() if autopsy else {}),
                "raw_inputs": {
                    "freeCashflow": fcf_raw,
                    "operatingCashflow": ocf_raw,
                    "market_cap": analysis_mcap,
                    "whole_company_shares": shares_out,
                    "forward_eps": forward_eps,
                    "trailing_eps": trailing_eps,
                    "total_debt": total_debt_raw,
                    "total_cash": cash_raw,
                    "currentPrice": analysis_price,
                    "fiscal_period_end": latest_p.fiscal_period_end if latest_p else None,
                },
            } if (autopsy or fcf_raw is not None) else None,
            "market_data": atomic_snapshot.model_dump(),
            "technical_ohlcv": {
                "ticker": ticker,
                "market": market,
                "provider_symbol": provider_symbol,
                "price_basis": "unadjusted_close",
                "interval": "1d",
                "timezone": "Asia/Bangkok" if market == "TH" else "America/New_York",
                "count": len(df_1y) if df_1y is not None else 0,
                "source_as_of": as_of_date,
                "retrieved_at": now_iso,
                "bars": df_1y.reset_index().to_dict(orient="records") if (df_1y is not None and not df_1y.empty) else [],
            } if (df_1y is not None and not df_1y.empty) else None,
            "technical_ohlcv_1y": {
                "provider_symbol": provider_symbol,
                "price_basis": "unadjusted_close",
                "interval": "1d",
                "timezone": "America/New_York",
                "bars_count": len(df_1y) if df_1y is not None else 0,
                "source_as_of": as_of_date,
                "retrieved_at": now_iso,
                "bars": df_1y.reset_index().to_dict(orient="records") if (df_1y is not None and not df_1y.empty) else [],
            } if (df_1y is not None and not df_1y.empty) else None,
            "price_context_5y": {
                "price_percentile_5y": price_percentile_5y,
                "price_zscore_5y": price_zscore_5y,
                "is_valid": price_pctile_q.is_valid if price_pctile_q else False,
            } if price_percentile_5y is not None else None,
            "mdd_3y": {
                "mdd_pct": mdd_pct,
                "is_valid": mdd_q.is_valid if mdd_q else False,
            } if mdd_pct is not None else None,
            "beta_2y_stock": {
                "beta": beta,
                "volatility_pct": volatility_pct,
                "is_valid": beta_q.is_valid if beta_q else False,
            } if beta is not None else None,
            "beta_2y_benchmark": {
                "benchmark": benchmark,
                "is_valid": beta_q.is_valid if beta_q else False,
            } if beta is not None else None,
            "analyst_targets": {
                "targetMeanPrice": info.get("targetMeanPrice"),
                "targetHighPrice": info.get("targetHighPrice"),
                "targetLowPrice": info.get("targetLowPrice"),
                "upside_pct": upside_pct,
                "downside_pct": downside_pct,
            } if (upside_pct is not None or info.get("targetMeanPrice") is not None) else None,
            "peer_group": peer_metrics if peer_metrics and len(peer_metrics) >= 2 else None,
            "consensus": revision_data if revision_data else None,
            "ownership": {
                "heldPercentInstitutions": info.get("heldPercentInstitutions"),
                "heldPercentInsiders": info.get("heldPercentInsiders"),
                "shortPercentOfFloat": info.get("shortPercentOfFloat"),
                "sharesShort": info.get("sharesShort"),
                "shortRatio": info.get("shortRatio"),
                "insider_transactions": insider_conviction.model_dump() if insider_conviction else None,
            },
            "macro_valuation": {
                "risk_free_rate_pct": (dcf_result.risk_free_rate_pct if (dcf_result and dcf_result.risk_free_rate_pct is not None) else (2.75 if market == "TH" else 4.25)),
                "erp_pct": (dcf_result.erp_pct if (dcf_result and dcf_result.erp_pct is not None) else float(us_erp_policy().erp_pct)),
                # Mature-market premium before country risk, so a TH replay does not add the CRP twice.
                "capm_erp_pct": capm_erp_pct(macro_registry),
                "observable_refs": (dcf_result.observable_refs if dcf_result else []),
                "source_uri": "macro:///registry",
            },
            "valuation_parameters": {
                "methodology_version": "2.1.0",
                "base_revenue": None if currency_blocked else rev_base,
                "currency_basis": fundamentals_ccy.basis.status,
                "dcf_disabled": th_dcf_disabled,
                "valuation_currency": fundamentals_ccy.basis.trading_currency,
                "base_ebit_margin_pct": reported_ebit_margin_pct or 0.0,
                "shares_outstanding": shares_out,
                "total_cash": cash_raw or 0.0,
                "total_debt": total_debt_raw or 0.0,
                "minority_interest": minority_interest_raw,
                "beta": beta or 1.0,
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
            "guidance": guidance_context.model_dump() if guidance_context else None,
        }

        evidence_snapshot = build_analysis_evidence_snapshot(
            ticker=resolved.raw_symbol.strip().upper(),
            market=market,
            as_of_date=as_of_date,
            raw_payloads=raw_payloads_dict,
            corporate_actions_info={"ticker": ticker, "market": market},
            derived_features={
                "atr_14": tactical_setup.atr_14 if tactical_setup else None,
                "price_stage": tactical_setup.price_stage if tactical_setup else None,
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
                "company_data": data_ids,
            },
            data_quality_flags=flags,
        )
        signals.evidence_snapshot = evidence_snapshot

        # 6. Deterministic Scorecard & Falsifiers
        macro_context = load_latest_macro_regime_context()
        management_credibility = _management_credibility_assessment(resolved.raw_symbol.strip().upper())
        scorecard, falsifiers, sc_flags = compute_deterministic_scorecard(
            ticker=resolved.raw_symbol.strip().upper(),
            market=market,
            quant_signals=signals,
            piotroski=piotroski_breakdown,
            dcf=reverse_dcf_result,
            guidance=guidance_context,
            tactical=tactical_setup,
            insider=insider_conviction,
            macro_context=macro_context,
            management_credibility=management_credibility,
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
