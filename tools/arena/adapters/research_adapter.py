"""Full data of single stocks and the state of the economy, from the tools the app already has.

Only the fields named here pass on. The signals also hold summaries from the user's own notes and scores made
with them; a few companies would have an advantage, and private notes have no place in the league.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from decimal import Decimal
import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from application.arena.packet_builder import macro_view
from application.arena.ports import Report, ResearchUnavailableError
from core.arena.stock_card import OF_PAST_YEARS, Research, filled, shown
from core.arena.headlines import worth_reading
from core.equity_analytics.analysis_view import view_of
from core.equity_analytics.bank_value_text import VALUES_DISAGREE
from core.equity_analytics.canary_guard import scan_untrusted_text
from core.equity_analytics.cyclical_text import ABOVE_USUAL, cyclical_text
from core.market_calendar import BANGKOK_TZ
from schemas.micro_quant_schemas import (
    DCFResult, HistoricalFinancialItem, InsiderConviction, QuantSignals, ReverseDCFResult, SmartMoneyFlags,
)
from tools.market.adapters.company_profile_adapter import business_of
from tools.market.earnings import fetch_earnings_dates
from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag
from tools.market.company_facts_source import get_company_info
from tools.market.equity_quant_tool import compute_equity_quant_signals

log = logging.getLogger(__name__)

AT_ONCE = 4  # Yahoo refuses more
HEADLINES = 5
HEADLINE_AGE = timedelta(days=5)
CARD_HEADLINES = 3
CARD_HEADLINE_AGE = timedelta(days=30)  # since about the last choice
MILLION = Decimal(1_000_000)
BUSINESS_LENGTH = 900  # characters; what comes later is mostly history and addresses
PAST_YEARS = 3
# Values that need the cash flow or the debt of an ordinary company
NOT_FOR_LENDERS = frozenset({
    "roic_pct", "fcf_yield_pct", "fcf_margin_pct", "cash_flow_to_net_income", "interest_coverage", "net_debt_to_ebitda",
    "solvency_score", "growth_in_price_pct", "current_ratio", "accruals_ratio", "f_score",
}) | OF_PAST_YEARS
PLAIN = {
    "value_score": "value_score", "quality_score": "quality_score", "growth_score": "growth_score",
    "momentum_score": "momentum_score", "dividend_score": "dividend_score", "solvency_score": "solvency_score",
    "revenue_growth_pct": "revenue_growth_yoy_pct", "net_income_growth_pct": "net_income_growth_yoy_pct",
    "recent_revenue_growth_pct": "recent_revenue_growth_yoy_pct", "recent_net_income_growth_pct": "recent_net_income_growth_yoy_pct",
    "roic_pct": "roic_pct", "fcf_yield_pct": "fcf_yield_pct", "fcf_margin_pct": "fcf_margin_pct",
    "cash_flow_to_net_income": "ocf_to_net_income", "interest_coverage": "interest_coverage",
    "net_debt_to_ebitda": "net_debt_ebitda", "current_ratio": "current_ratio", "payout_ratio_pct": "payout_ratio_pct",
    "analyst_upside_pct": "upside_pct", "pe_vs_peers_pct": "pe_vs_peer_avg_pct", "beta": "beta",
    "eps_estimate_change_30d_pct": "eps_estimate_change_30d_pct",
}


def _num(value: Any, divide_by: Decimal = Decimal(1)) -> Optional[Decimal]:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return Decimal(str(value)) / divide_by
    except ArithmeticError:
        return None


def _change_pct(new: Optional[Decimal], old: Optional[Decimal]) -> Optional[Decimal]:
    return None if new is None or not old else (new / old - 1) * 100


def _about_the_value(fair: ReverseDCFResult) -> List[str]:
    """What the page of a lender says next to its value."""
    basis = fair.bank_value_basis
    if fair.alternative_withheld_reason:
        same_profit = " P/E และคะแนน Value มาจากกำไรก้อนเดียวกัน อย่าใช้เป็นเหตุผลหลัก" if basis else ""
        return [f"ระบบไม่ประเมินมูลค่าหุ้นนี้: {fair.alternative_withheld_reason}{same_profit}"]
    return [VALUES_DISAGREE] if basis and basis.values_disagree else []


def to_research(signals: QuantSignals) -> Research:
    view = view_of(signals)
    fair, market = signals.reverse_dcf_result or ReverseDCFResult(), signals.atomic_market_snapshot
    insiders, owners = signals.insider_conviction or InsiderConviction(data_status="unavailable"), signals.smart_money_flags or SmartMoneyFlags()
    is_lender, lender = fair.status == "not_applicable", fair.bank_value_basis
    values = {ours: _num(getattr(signals, theirs)) for ours, theirs in PLAIN.items()}

    bought, sold = _num(insiders.open_market_p_value_usd, MILLION), _num(insiders.open_market_s_value_usd, MILLION)
    has_insiders = insiders.data_status == "available" and bought is not None and sold is not None
    ebit = signals.provider_ebit_margin
    margin = view.operating_margin_pct if not is_lender else _num(ebit.value_pct) if ebit else None
    years = fair.historical_financials_3y
    margins = [_num(y.ebit_margin_pct) for y in years]
    past = [m for m in margins[-PAST_YEARS:] if m is not None]
    has_past = len(past) == PAST_YEARS
    gross = [_num(y.gross_margin_pct) for y in years[-PAST_YEARS:]]
    solved = fair.solver_status == "converged"
    setup, accruals, score = signals.tactical_setup, signals.sloan_accrual or {}, signals.piotroski_breakdown
    audit = fair.valuation_sanity_audit
    values.update(
        price_usd=view.price,
        operating_margin_pct=margin,
        # That of a lender is the one its value rests on
        roe_pct=_num(lender.reported_roe_pct if lender else (signals.dupont_breakdown or {}).get("roe_pct")),
        fair_value_upside_pct=view.upside_12m_pct,
        growth_in_price_pct=_num(fair.market_implied_growth_pct) if solved else None,
        insider_net_buying_usd_m=bought - sold if has_insiders and bought is not None and sold is not None else None,
        price_vs_200d_avg_pct=_change_pct(view.price, _num(setup.sma_200) if setup else None),
        accruals_ratio=_num(accruals.get("sloan_accrual_ratio")),
        f_score=_num(score.f_score) if score else None,
        short_interest_pct=_num(owners.short_interest_pct),
        terminal_value_pct=_num(audit.terminal_value_pct_of_ev) if audit else None,
        operating_margin_change_pts=(
            margins[-1] - margins[-2] if len(margins) > 1 and margins[-1] is not None and margins[-2] is not None else None
        ),
        operating_margin_low_3y_pct=min(past) if has_past else None,
        operating_margin_spread_3y_pts=max(past) - min(past) if has_past else None,
        gross_margin_change_3y_pts=(
            gross[-1] - gross[0] if len(gross) == PAST_YEARS and gross[-1] is not None and gross[0] is not None else None
        ),
    )
    evidence = signals.evidence_snapshot
    return Research(
        values=values,
        not_used=NOT_FOR_LENDERS if is_lender else frozenset(),
        topics=_topics(signals, fair, insiders, owners, years),
        warnings=[
            *(f"ข้อมูลมีปัญหา: {f}" for f in view.data_quality_flags if categorize_equity_flag(f) is EquityFlagCategory.ISSUE),
            *_about_the_value(fair),
        ],
        as_of=str(market.analysis_price_as_of or "") if market else "",
        data_ids=sorted((evidence.derived_features.get("company_data") or {}).values()) if evidence else [],
    )


def _topics(
    signals: QuantSignals, fair: ReverseDCFResult, insiders: InsiderConviction, owners: SmartMoneyFlags,
    years: List[HistoricalFinancialItem],
) -> Dict[str, Dict[str, Optional[Decimal]]]:
    model = signals.dcf_result or DCFResult()
    targets = {case: _num(found.target_price) for case, found in model.scenarios.items()}
    audit, lender = fair.valuation_sanity_audit, fair.bank_value_basis
    statements: Dict[str, Optional[Decimal]] = {}
    for y in years:
        year = str(y.fiscal_year).rstrip("AE")
        statements.update({
            f"revenue_usd_m_{year}": _num(y.revenue, MILLION),
            f"revenue_growth_pct_{year}": _num(y.revenue_growth_pct),
            f"gross_margin_pct_{year}": _num(y.gross_margin_pct),
            f"operating_margin_pct_{year}": _num(y.ebit_margin_pct),
            f"free_cash_flow_usd_m_{year}": _num(y.fcf, MILLION),
            f"capex_usd_m_{year}": _num(y.capex, MILLION),
        })
    peers = {
        "peer_count": _num(signals.peer_count),
        "pe_vs_peers_pct": _num(signals.pe_vs_peer_avg_pct),
        "peer_score": _num(signals.peer_relative_score),
    }
    for kpi in (signals.sector_kpis or {}).get("kpis") or []:
        if kpi.get("status") == "available":
            peers[f"{kpi['name']} [{kpi.get('unit')}]"] = _num(kpi.get("value"))
    return {
        "valuation": {
            **{f"{case}_target_usd": targets.get(case) for case in ("bear", "base", "bull")},
            "book_value_model_target_usd": _num(fair.alternative_target_price_12m),
            "book_value_model_today_usd": _num(fair.alternative_intrinsic_value),
            "book_value_model_today_low_usd": _num(lender.value_low) if lender else None,
            "book_value_model_today_high_usd": _num(lender.value_high) if lender else None,
            "book_value_model_on_average_profit_usd": _num(lender.value_on_average_roe) if lender else None,
            "cost_of_capital_pct": _num(lender.cost_of_equity_pct if lender else model.wacc_pct),
            "far_future_share_pct": _num(audit.terminal_value_pct_of_ev) if audit else None,
            "exit_multiple_target_usd": _num(fair.target_price_exit_multiple_12m),
        },
        "statements": statements,
        "estimates": {
            "analysts": _num(fair.analyst_count),
            "target_low_usd": _num(fair.consensus_target_low),
            "target_mean_usd": _num(fair.consensus_target_price),
            "target_high_usd": _num(fair.consensus_target_high),
            "eps_raised_minus_cut_30d": _num(signals.eps_revision_net_30d),
            "eps_estimate_change_30d_pct": _num(signals.eps_estimate_change_30d_pct),
        },
        "insiders": {
            "bought_usd_m_90d": _num(insiders.open_market_p_value_usd, MILLION),
            "sold_usd_m_90d": _num(insiders.open_market_s_value_usd, MILLION),
            "sold_by_plan_usd_m_90d": _num(insiders.rule_10b5_1_s_value_usd, MILLION),
            "purchases_90d": _num(insiders.open_market_p_count_90d),
            "sales_90d": _num(insiders.open_market_s_count_90d),
            "insiders_own_pct": _num(owners.insider_ownership_pct),
            "short_interest_pct": _num(owners.short_interest_pct),
        } if insiders.data_status == "available" else {},
        "peers": peers,
    }


def _reactions(study: Any) -> Dict[str, Decimal]:
    """What the stock did in the five sessions after earlier results, from the study the app already has."""
    stats = study.horizon_stats.get(5) if study is not None else None
    if stats is None or not stats.sample_size:
        return {}
    return {
        "earlier_reports": Decimal(stats.sample_size),
        "rose_after_pct": shown(Decimal(str(stats.hit_rate_pct))),
        "median_after_5_sessions_pct": shown(Decimal(str(stats.median_return_pct))),
        "worst_after_5_sessions_pct": shown(Decimal(str(stats.worst_return_pct or 0))),
    }


class ArenaResearch:
    """The readers of the economy come from outside, because this module may not know the web server."""

    def __init__(
        self,
        report: Callable[[], Optional[Mapping[str, Any]]],
        rotation: Callable[[], Optional[Mapping[str, Any]]],
        calendar: Callable[[], Optional[Mapping[str, Any]]],
        refresh: Callable[[Callable[[], None]], None] = lambda still_here: None,
        headlines: Callable[[str], Sequence[Any]] = lambda symbol: (),
        after_reports: Callable[[str], Any] = lambda symbol: None,
        talked_about: Callable[[], Sequence[Mapping[str, Any]]] = lambda: (),
        results: Callable[[str], Any] = lambda symbol: fetch_earnings_dates(symbol.replace(".", "-"), "America/New_York"),
        revenue: Callable[[Sequence[str]], Mapping[str, Tuple[Mapping[str, Decimal], str]]] = lambda symbols: {},
        cyclical: Callable[[str], Optional[Mapping[str, Any]]] = lambda symbol: None,
        profile: Callable[[str], Mapping[str, Any]] = lambda symbol: get_company_info(symbol.replace(".", "-")),
        signals: Callable[[str], str] = lambda symbol: compute_equity_quant_signals.func(symbol, "US"),  # type: ignore[attr-defined]
    ) -> None:
        self._readers = {"report": report, "rotation": rotation, "calendar": calendar}
        self._refresh = refresh
        self._headlines = headlines
        self._after_reports = after_reports
        self._talked_about = talked_about
        self._results = results
        self._revenue = revenue
        self._cyclical = cyclical
        self._profile = profile
        self._signals = signals

    def fetch(self, symbols: Sequence[str]) -> Dict[str, Research]:
        # The parts of the revenue come from another source, so they do not count among the requests to Yahoo
        with ThreadPoolExecutor(AT_ONCE, thread_name_prefix="arena-research") as pool, ThreadPoolExecutor(1) as other:
            revenue = other.submit(self._revenue, symbols)
            answers = list(pool.map(self._one, symbols))
            found = {symbol: r for symbol, r in zip(symbols, answers) if r is not None}
            # Yahoo turns down single requests now and then, each time others. Asked once more, the gaps mostly close.
            again = [symbol for symbol in symbols if symbol not in found or found[symbol].is_sparse]
            for symbol, second in zip(again, list(pool.map(self._one, again))):
                if second is not None:
                    found[symbol] = filled(found[symbol], second) if symbol in found else second
        if symbols and not found:
            raise ResearchUnavailableError("ดึงข้อมูลเชิงลึกของหุ้นไม่สำเร็จ")
        try:
            parts = revenue.result()
        except Exception as exc:
            log.warning("[ARENA RESEARCH] | revenue parts | not available: %s", type(exc).__name__)
            parts = {}
        # Last, because it reads the profile that is kept by now
        with ThreadPoolExecutor(AT_ONCE, thread_name_prefix="arena-cycles") as pool:
            for symbol, warning in zip(list(found), list(pool.map(self._looks_too_cheap, found))):
                if warning:
                    found[symbol] = replace(found[symbol], warnings=[*found[symbol].warnings, warning])
        return {
            s: replace(r, revenue_parts=parts[s][0], revenue_year=parts[s][1]) if s in parts else r for s, r in found.items()
        }

    def _looks_too_cheap(self, symbol: str) -> Optional[str]:
        """Only where the profit is above its usual one. Below it the P/E is high, which tempts nobody."""
        facts = self._cyclical(symbol)
        return cyclical_text(facts) if facts and facts.get("profit_now") == ABOVE_USUAL else None

    def _one(self, symbol: str) -> Optional[Research]:
        try:
            # The tool reports a failure as text that is not JSON.
            found = to_research(QuantSignals.model_validate_json(self._signals(symbol)))
        except Exception as exc:
            log.warning("[ARENA RESEARCH] | %s | no data: %s", symbol, type(exc).__name__)
            return None
        if found.values.get("price_usd") is None:
            return None
        try:
            industry, business = business_of(self._profile(symbol), BUSINESS_LENGTH)
            found = replace(found, industry=industry, business=business)
        except Exception as exc:
            log.warning("[ARENA RESEARCH] | %s | no profile: %s", symbol, type(exc).__name__)
        try:
            return replace(found, headlines=self._titles(symbol, CARD_HEADLINE_AGE, CARD_HEADLINES))
        except Exception as exc:
            log.warning("[ARENA RESEARCH] | %s | no headlines: %s", symbol, type(exc).__name__)
            return found

    def economy_written_on(self) -> Optional[date]:
        try:
            written = datetime.fromisoformat(str((self._readers["report"]() or {}).get("evaluated_at")).replace("Z", "+00:00"))
        except Exception as exc:
            log.warning("[ARENA RESEARCH] | report | not available: %s", type(exc).__name__)
            return None
        # Without a zone it is the time of this computer
        return (written if written.tzinfo else written.replace(tzinfo=BANGKOK_TZ)).astimezone(BANGKOK_TZ).date()

    def refresh_economy(self, still_here: Callable[[], None]) -> None:
        self._refresh(still_here)

    def reports(self, symbols: Sequence[str], since: date) -> Dict[str, List[Report]]:
        with ThreadPoolExecutor(AT_ONCE, thread_name_prefix="arena-reports") as pool:
            answers = list(pool.map(self._results, symbols))
        if symbols and all(a.status == "failed" for a in answers):
            raise ResearchUnavailableError("ดึงวันประกาศงบไม่สำเร็จ")
        found = {}
        for symbol, answer in zip(symbols, answers):
            # A date alone may only be planned; the results are out when the source has the figure.
            out = [
                Report(date.fromisoformat(row["date_str"]), eps, _num(row["eps_estimate"]))
                for row in answer.rows
                if (eps := _num(row["eps_actual"])) is not None and date.fromisoformat(row["date_str"]) >= since
            ]
            if out:
                found[symbol] = sorted(out, key=lambda r: r.day)
        return found

    def background(self, symbol: str, has_report: bool) -> Dict[str, Any]:
        parts: Dict[str, Callable[[], Any]] = {"headlines": lambda: self._titles(symbol, HEADLINE_AGE, HEADLINES), "talked_about": lambda: self._mentions(symbol)}
        if has_report:
            parts["after_earlier_reports"] = lambda: _reactions(self._after_reports(symbol))
        found = {}
        for name, read in parts.items():
            try:
                if (value := read()):
                    found[name] = value
            except Exception as exc:
                log.warning("[ARENA RESEARCH] | %s %s | not available: %s", symbol, name, type(exc).__name__)
        return found

    def _titles(self, symbol: str, oldest: timedelta, most: int) -> List[Dict[str, str]]:
        now = datetime.now(timezone.utc)
        found = []
        for item in self._headlines(symbol):
            try:
                published = parsedate_to_datetime(item.published_at)
            except (TypeError, ValueError):
                continue
            published = published if published.tzinfo else published.replace(tzinfo=timezone.utc)
            if now - oldest <= published <= now and scan_untrusted_text(item.headline).is_safe:
                found.append((published.date(), item.headline[:200]))
        return [{"date": day.isoformat(), "title": title} for day, title in worth_reading(found, symbol, self._name(symbol), most)]

    def _name(self, symbol: str) -> str:
        try:
            profile = self._profile(symbol)
        except Exception:
            return ""
        return str(profile.get("longName") or profile.get("shortName") or "")

    def _mentions(self, symbol: str) -> Dict[str, Any]:
        row = next((r for r in self._talked_about() if r.get("symbol") == symbol), None)
        return {} if row is None else {"rank": row["rank"], "mentions": row["mentions"]}

    def macro(self, today: date, max_age: int) -> Dict[str, Any]:
        parts: Dict[str, Optional[Mapping[str, Any]]] = {}
        for name, read in self._readers.items():
            try:
                parts[name] = read()
            except Exception as exc:
                log.warning("[ARENA RESEARCH] | %s | not available: %s", name, type(exc).__name__)
                parts[name] = None
        return macro_view(parts["report"], parts["rotation"], parts["calendar"], today, max_age)
