"""Application Service for Position Review & Decision Framework.

Coordinates between market historical data, portfolio holding context,
and core analytics engines (Price Move Decomposition, Then vs Now, and Portfolio Triggers).

Architecture Rule (Layer 2 - Application):
Depends only on Ports and Domain. Never imports infrastructure (yfinance, sqlite, etc.).
"""
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import logging
from typing import Any, Dict, List, Optional, Protocol
from zoneinfo import ZoneInfo

from core.equity_analytics.decomposition_engine import PriceMoveDecompositionEngine
from core.equity_analytics.models import (
    PortfolioAwareTrigger,
    PositionReviewReport,
    PriceMoveDecomposition,
    ThenVsNowSnapshot,
)
from core.equity_analytics.portfolio_triggers import PortfolioTriggerResolver
from core.equity_analytics.thesis_reconstruction import ThenVsNowReconstructionEngine
from core.portfolio.security_identity import resolve_market, same_security, with_thai_suffix

log = logging.getLogger(__name__)

_Q1 = Decimal("0.1")
_Q2 = Decimal("0.01")
_ZERO = Decimal("0")
_HUNDRED = Decimal("100")


def _parse_dec(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


class OhlcvDataServicePort(Protocol):
    """Port interface for querying OHLCV candles."""

    def get_ohlcv(self, ticker: str, range_str: str, interval_str: str) -> Any:
        ...


class FundamentalsDataProviderPort(Protocol):
    """Port interface for querying stock fundamentals and upcoming events."""

    def get_stock_profile(self, ticker: str) -> Dict[str, Any]:
        ...


class PositionReviewApplicationService:
    """Orchestrates comprehensive position review analytics for a single stock."""

    def __init__(
        self,
        ohlcv_service: OhlcvDataServicePort,
        fundamentals_provider: Optional[FundamentalsDataProviderPort] = None,
        portfolio_reader: Optional[Any] = None,
        thesis_provider: Optional[Any] = None,
    ):
        self._ohlcv_service = ohlcv_service
        self._fundamentals_provider = fundamentals_provider
        self._portfolio_reader = portfolio_reader
        self._thesis_provider = thesis_provider

    def run_position_review(
        self,
        ticker: str,
        market: str = "US",
        portfolio_id: Optional[str] = "default",
    ) -> PositionReviewReport:
        """Executes position review pipeline for the given ticker."""
        clean_ticker = ticker.strip().upper()
        now_date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # 1. Fetch 5y historical candles
        candles = []
        try:
            ohlcv_res = self._ohlcv_service.get_ohlcv(clean_ticker, range_str="5y", interval_str="1d")
            if ohlcv_res and hasattr(ohlcv_res, "candles") and ohlcv_res.candles:
                candles = ohlcv_res.candles
        except Exception as exc:
            log.warning("Failed to fetch OHLCV for %s: %s", clean_ticker, exc)

        current_price_d: Optional[Decimal] = None
        p_1y_d: Optional[Decimal] = None
        p_3y_d: Optional[Decimal] = None
        date_today = now_date_str
        date_1y = "1Y Ago"
        date_3y = "3Y Ago"

        if candles:
            latest = candles[-1]
            current_price_d = _parse_dec(latest.close)
            local_tz = ZoneInfo("Asia/Bangkok") if resolve_market(clean_ticker, market) == "TH" else timezone.utc
            dt_latest = datetime.fromtimestamp(latest.timestamp / 1000.0, tz=local_tz)
            date_today = dt_latest.strftime("%Y-%m-%d")

            # Approx 252 trading days for 1Y
            idx_1y = max(0, len(candles) - 253)
            bar_1y = candles[idx_1y]
            p_1y_d = _parse_dec(bar_1y.close)
            dt_1y = datetime.fromtimestamp(bar_1y.timestamp / 1000.0, tz=local_tz)
            date_1y = dt_1y.strftime("%Y-%m-%d")

            # Approx 756 trading days for 3Y
            idx_3y = max(0, len(candles) - 757)
            bar_3y = candles[idx_3y]
            p_3y_d = _parse_dec(bar_3y.close)
            dt_3y = datetime.fromtimestamp(bar_3y.timestamp / 1000.0, tz=local_tz)
            date_3y = dt_3y.strftime("%Y-%m-%d")

        # 2. Query fundamentals via Port (Strictly zero yfinance in application layer)
        curr_eps_d: Optional[Decimal] = None
        curr_pe_d: Optional[Decimal] = None
        pe_5y_high_d: Optional[Decimal] = None
        uses_forward_pe = False
        rev_growth_d: Optional[Decimal] = None
        then_growth_d: Optional[Decimal] = None
        upcoming_earnings = None
        company_name = clean_ticker
        eps_1y_d: Optional[Decimal] = None
        eps_3y_d: Optional[Decimal] = None

        if self._fundamentals_provider:
            is_thai = resolve_market(clean_ticker, market) == "TH"
            provider_symbol = with_thai_suffix(clean_ticker) if is_thai else clean_ticker
            try:
                prof = self._fundamentals_provider.get_stock_profile(provider_symbol) or {}
                curr_eps_d = _parse_dec(prof.get("trailing_eps"))
                curr_pe_d = _parse_dec(prof.get("trailing_pe"))
                if not curr_pe_d:
                    curr_pe_d = _parse_dec(prof.get("forward_pe"))
                    uses_forward_pe = curr_pe_d is not None
                rev_growth_d = _parse_dec(prof.get("revenue_growth_pct"))
                then_growth_d = _parse_dec(prof.get("then_growth_pct"))
                upcoming_earnings = prof.get("upcoming_earnings_date")
                pe_5y_high_d = _parse_dec(prof.get("pe_5y_high"))
                company_name = prof.get("company_name") or company_name
                eps_1y_d = _parse_dec(prof.get("eps_1y"))
                eps_3y_d = _parse_dec(prof.get("eps_3y"))
            except Exception as e:
                log.warning("Fundamentals provider failed for %s: %s", clean_ticker, e)

        honest_gaps = [
            "Historical 3Y exact quarterly backlog is inferred from annual filings.",
            "Tax liability and capital gains tax on realized profits depend on your individual residency.",
            "Consensus sell-side dispersion reflects currently available public research desks.",
        ]

        if current_price_d is None:
            honest_gaps.append(
                "Historical OHLCV market price data is unavailable; price move decomposition and Then-vs-Now comparison are omitted."
            )

        if curr_pe_d is None:
            honest_gaps.append("Current P/E is unavailable from fundamentals provider.")
        elif uses_forward_pe:
            honest_gaps.append("Trailing P/E is unavailable; the current P/E shown is a forward estimate.")
        if rev_growth_d is None:
            honest_gaps.append("Revenue growth is unavailable from fundamentals provider.")
        if pe_5y_high_d is None:
            honest_gaps.append("Historical 5-year P/E high is unavailable; the valuation ceiling check is omitted.")

        # Estimate historical EPS based on typical trajectory only when current trailing EPS is known
        if curr_eps_d is None:
            honest_gaps.append(
                "Trailing EPS data is unavailable from fundamentals provider; EPS vs. multiple decomposition is omitted."
            )
        else:
            if eps_1y_d is None:
                eps_1y_d = (curr_eps_d * Decimal("0.90")).quantize(_Q2, rounding=ROUND_HALF_UP)
                honest_gaps.append(
                    "Historical 1Y EPS is estimated due to unavailability of historical point-in-time filing data."
                )
            if eps_3y_d is None:
                eps_3y_d = (curr_eps_d * Decimal("0.75")).quantize(_Q2, rounding=ROUND_HALF_UP)
                honest_gaps.append(
                    "Historical 3Y EPS is estimated due to unavailability of historical point-in-time filing data."
                )

        # 3. Load portfolio holding context
        holding_summary = {
            "is_held": False,
            "units": 0.0,
            "avg_cost": None,
            "unrealized_pnl_pct": None,
            "current_weight_pct": 0.0,
            "bucket_id": None,
            "entry_date": None,
            "added_direction": None,
        }

        if portfolio_id and self._portfolio_reader:
            try:
                p_state = None
                if callable(self._portfolio_reader):
                    try:
                        p_state = self._portfolio_reader(portfolio_id=portfolio_id, refresh_prices=False)
                    except TypeError:
                        p_state = self._portfolio_reader(portfolio_id=portfolio_id)
                elif hasattr(self._portfolio_reader, "get_state"):
                    p_state = self._portfolio_reader.get_state(portfolio_id)
                elif hasattr(self._portfolio_reader, "get_structured_portfolio_state"):
                    p_state = self._portfolio_reader.get_structured_portfolio_state(portfolio_id=portfolio_id, refresh_prices=False)

                if p_state and getattr(p_state, "holdings", None):
                    for h in p_state.holdings:
                        if same_security(getattr(h, "symbol", ""), clean_ticker):
                            units_d = _parse_dec(getattr(h, "units", None)) or _ZERO
                            cost = getattr(h, "avg_cost_usd", None) or getattr(h, "avg_cost_thb", None) or getattr(h, "avg_cost", None)
                            cost_d = _parse_dec(cost)
                            pnl = getattr(h, "unrealized_pnl_percent", None)
                            if pnl is None:
                                pnl = getattr(h, "unrealized_pnl_pct", None)
                            pnl_d = _parse_dec(pnl)
                            tot_val_d = _parse_dec(getattr(p_state.summary, "total_value_thb", None)) or _ZERO
                            h_val_d = _parse_dec(getattr(h, "market_value_thb", None)) or _ZERO
                            weight_d = (
                                ((h_val_d / tot_val_d) * _HUNDRED).quantize(_Q2, rounding=ROUND_HALF_UP)
                                if tot_val_d > _ZERO
                                else _ZERO
                            )
                            holding_summary.update({
                                "is_held": True,
                                "units": float(units_d),
                                "avg_cost": float(cost_d) if cost_d is not None else None,
                                "unrealized_pnl_pct": float(pnl_d) if pnl_d is not None else None,
                                "current_weight_pct": float(weight_d),
                                "bucket_id": getattr(h, "bucket_id", None),
                            })
                            break
            except Exception as p_err:
                log.debug("Failed to read portfolio holding in position review: %s", p_err)

        # 4. Price Move Decompositions (1Y and 3Y) — omitted if real price or EPS is unavailable
        decompositions: List[PriceMoveDecomposition] = []
        decomp_1y: Optional[PriceMoveDecomposition] = None
        if current_price_d is not None and curr_eps_d is not None:
            if p_1y_d is not None and eps_1y_d is not None:
                decomp_1y = PriceMoveDecompositionEngine.evaluate(
                    horizon_label="1Y",
                    start_date=date_1y,
                    end_date=date_today,
                    start_price=p_1y_d,
                    end_price=current_price_d,
                    start_eps=eps_1y_d,
                    end_eps=curr_eps_d,
                )
                decompositions.append(decomp_1y)
            if p_3y_d is not None and eps_3y_d is not None:
                decomp_3y = PriceMoveDecompositionEngine.evaluate(
                    horizon_label="3Y",
                    start_date=date_3y,
                    end_date=date_today,
                    start_price=p_3y_d,
                    end_price=current_price_d,
                    start_eps=eps_3y_d,
                    end_eps=curr_eps_d,
                )
                decompositions.append(decomp_3y)

        # 5. Then vs Now Reconstruction — omitted if current market price is unavailable
        is_held = holding_summary["is_held"]
        entry_price = holding_summary.get("avg_cost")
        entry_date = holding_summary.get("entry_date") or date_1y

        then_now_snap: Optional[ThenVsNowSnapshot] = None
        if current_price_d is not None and (entry_price is not None or p_1y_d is not None):
            then_pe_est: Optional[float] = None
            if p_1y_d is not None and eps_1y_d is not None and eps_1y_d > _ZERO:
                then_pe_est = float((p_1y_d / eps_1y_d).quantize(_Q1, rounding=ROUND_HALF_UP))
            then_now_snap = ThenVsNowReconstructionEngine.evaluate(
                is_held=is_held,
                entry_date=entry_date if is_held else None,
                entry_price=entry_price if is_held else (float(p_1y_d) if p_1y_d is not None else None),
                current_price=float(current_price_d),
                then_pe=then_pe_est,
                now_pe=float(curr_pe_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if curr_pe_d is not None else None,
                then_growth_pct=float(then_growth_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if then_growth_d is not None else None,
                now_growth_pct=float(rev_growth_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if rev_growth_d is not None else None,
            )

        # 6. Portfolio-Aware Decision Triggers (Dynamic Institutional Theses)
        resolved_falsifiers = []
        if self._thesis_provider:
            try:
                claim = (
                    self._thesis_provider.get_active_thesis(clean_ticker)
                    if hasattr(self._thesis_provider, "get_active_thesis")
                    else self._thesis_provider(clean_ticker)
                )
                if claim and getattr(claim, "falsifiers", None):
                    for f in claim.falsifiers:
                        resolved_falsifiers.append({
                            "falsifier_id": getattr(f, "falsifier_id", "FALSIFIER"),
                            "metric_name": getattr(f, "metric_name", "Metric"),
                            "condition": getattr(f, "operator", "<"),
                            "threshold_value": float(getattr(f, "threshold_value", 0.0)),
                            "narrative_explanation": getattr(f, "narrative_explanation", ""),
                        })
            except Exception as f_err:
                log.debug("Could not resolve dynamic falsifiers for %s: %s", clean_ticker, f_err)

        if not resolved_falsifiers:
            resolved_falsifiers = [
                {
                    "falsifier_id": "MARGIN_FLOOR",
                    "metric_name": "Operating Margin Floor",
                    "condition": "<",
                    "threshold_value": 15.0,
                    "narrative_explanation": "Break below 15% signals structural cost pressure.",
                },
                {
                    "falsifier_id": "ROIC_COST_SPREAD",
                    "metric_name": "ROIC vs WACC Spread",
                    "condition": "<",
                    "threshold_value": 0.0,
                    "narrative_explanation": "Value destruction if ROIC falls below cost of capital.",
                },
            ]

        triggers = PortfolioTriggerResolver.resolve_triggers(
            falsifiers=resolved_falsifiers,
            holding_context=holding_summary,
            technical_stage=(2 if decomp_1y.total_return_pct >= 0 else 4) if decomp_1y is not None else None,
            upcoming_earnings_date=upcoming_earnings,
            current_pe=float(curr_pe_d) if curr_pe_d is not None else None,
            pe_5y_high=float(pe_5y_high_d) if pe_5y_high_d is not None else None,
        )

        return PositionReviewReport(
            ticker=clean_ticker,
            company_name=company_name,
            as_of_date=now_date_str,
            holding_summary=holding_summary,
            decompositions=decompositions,
            then_vs_now=then_now_snap,
            triggers=triggers,
            honest_gaps=honest_gaps,
        )
