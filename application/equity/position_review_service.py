"""Application Service for Position Review & Decision Framework.

Coordinates between market historical data, portfolio holding context,
and core analytics engines (Price Move Decomposition, Then vs Now, and Portfolio Triggers).

Architecture Rule (Layer 2 - Application):
Depends only on Ports and Domain. Never imports infrastructure (yfinance, sqlite, etc.).
"""
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import logging
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple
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
from core.equity_analytics.trailing_pe import ReportedEpsHistory
from core.portfolio.open_position import OpenPurchase, open_purchases
from core.portfolio.security_identity import classify_asset_type, resolve_market, same_security, with_thai_suffix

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


def _honest_gaps(
    current_price_d: Optional[Decimal], curr_pe_d: Optional[Decimal], pe_5y_high_d: Optional[Decimal],
    uses_forward_pe: bool, rev_growth_d: Optional[Decimal], fundamentals_from: Any, eps_now_d: Optional[Decimal],
    eps_3y_d: Optional[Decimal], eps_1y_d: Optional[Decimal],
) -> List[str]:
    """What the review could not know."""
    honest_gaps = [
        "Historical 3Y exact quarterly backlog is inferred from annual filings.",
        "Tax liability and capital gains tax on realized profits depend on your individual residency.",
        "Consensus sell-side dispersion reflects currently available public research desks.",
    ]

    if fundamentals_from:
        honest_gaps.append(f"New company data could not be fetched; growth and any quoted P/E are from {fundamentals_from}.")
    if current_price_d is None:
        honest_gaps.append(
            "Historical OHLCV market price data is unavailable; price move decomposition and Then-vs-Now comparison are omitted."
        )

    if curr_pe_d is None:
        honest_gaps.append(
            "Current P/E is not meaningful because trailing reported EPS is zero or negative."
            if eps_now_d is not None
            else "Current P/E is unavailable from fundamentals provider."
        )
    elif uses_forward_pe:
        honest_gaps.append("Trailing P/E is unavailable; the current P/E shown is a forward estimate.")
    if rev_growth_d is None:
        honest_gaps.append("Revenue growth is unavailable from fundamentals provider.")
    if pe_5y_high_d is None:
        honest_gaps.append("Historical 5-year P/E high is unavailable; the valuation ceiling check is omitted.")

    if eps_now_d is None:
        honest_gaps.append(
            "Reported EPS for the last four quarters is unavailable; EPS vs. multiple decomposition is omitted."
        )
    else:
        honest_gaps.append(
            "EPS and P/E use company-reported EPS, which can exclude one-off items and differ from GAAP figures."
        )
        honest_gaps.append(
            "Price returns include reinvested dividends, so the multiple change includes the dividend contribution."
        )
        for label, eps in (("1Y", eps_1y_d), ("3Y", eps_3y_d)):
            if eps is None:
                honest_gaps.append(f"Reported EPS {label} ago is unavailable; the {label} decomposition is omitted.")
    return honest_gaps


def _decompose_price_moves(
    current_price_d: Optional[Decimal], p_1y_d: Optional[Decimal], p_3y_d: Optional[Decimal], date_today: str,
    date_1y: str, date_3y: str, eps_now_d: Optional[Decimal], eps_3y_d: Optional[Decimal],
    eps_1y_d: Optional[Decimal],
) -> List[PriceMoveDecomposition]:
    decompositions: List[PriceMoveDecomposition] = []
    if current_price_d is not None and eps_now_d is not None:
        if p_1y_d is not None and eps_1y_d is not None:
            decomp_1y = PriceMoveDecompositionEngine.evaluate(
                horizon_label="1Y",
                start_date=date_1y,
                end_date=date_today,
                start_price=p_1y_d,
                end_price=current_price_d,
                start_eps=eps_1y_d,
                end_eps=eps_now_d,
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
                end_eps=eps_now_d,
            )
            decompositions.append(decomp_3y)
    return decompositions


class PositionReviewApplicationService:
    """Orchestrates comprehensive position review analytics for a single stock."""

    def __init__(
        self,
        ohlcv_service: OhlcvDataServicePort,
        fundamentals_provider: Optional[FundamentalsDataProviderPort] = None,
        portfolio_reader: Optional[Any] = None,
        thesis_provider: Optional[Any] = None,
        trade_reader: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    ):
        self._ohlcv_service = ohlcv_service
        self._fundamentals_provider = fundamentals_provider
        self._portfolio_reader = portfolio_reader
        self._thesis_provider = thesis_provider
        self._trade_reader = trade_reader

    def _read_candles(self, clean_ticker: str) -> List[Any]:
        candles = []
        try:
            ohlcv_res = self._ohlcv_service.get_ohlcv(clean_ticker, range_str="5y", interval_str="1d")
            if ohlcv_res and hasattr(ohlcv_res, "candles") and ohlcv_res.candles:
                candles = ohlcv_res.candles
        except Exception as exc:
            log.warning("Failed to fetch OHLCV for %s: %s", clean_ticker, exc)
        return candles

    def _read_holding(
        self, portfolio_id: Optional[str], clean_ticker: str,
    ) -> Tuple[Dict[str, Any], List[OpenPurchase], bool]:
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

        purchases: List[OpenPurchase] = []
        is_company = True  # until the portfolio says it is gold, a fund or cash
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
                            is_company = classify_asset_type(
                                getattr(h, "symbol", ""),
                                asset_type_raw=getattr(h, "asset_type", None),
                                name=getattr(h, "company_name", None),
                            ) in ("EQUITY", "REIT")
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
                            if self._trade_reader:
                                purchases = open_purchases(self._trade_reader(portfolio_id), clean_ticker, units_d)
                            if purchases:
                                holding_summary["entry_date"] = purchases[0].day.isoformat()
                            break
            except Exception as p_err:
                log.debug("Failed to read portfolio holding in position review: %s", p_err)
        return holding_summary, purchases, is_company

    def _resolve_falsifiers(self, clean_ticker: str, is_company: bool) -> List[Dict[str, Any]]:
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
                            "unit": getattr(f, "unit", None),
                            "narrative_explanation": getattr(f, "narrative_explanation", ""),
                        })
            except Exception as f_err:
                log.debug("Could not resolve dynamic falsifiers for %s: %s", clean_ticker, f_err)

        if not resolved_falsifiers and is_company:
            resolved_falsifiers = [
                {
                    "falsifier_id": "MARGIN_FLOOR",
                    "metric_name": "Operating Margin Floor",
                    "condition": "<",
                    "threshold_value": 15.0,
                    "unit": "PERCENT",
                    "narrative_explanation": "Break below 15% signals structural cost pressure.",
                },
                {
                    "falsifier_id": "ROIC_COST_SPREAD",
                    "metric_name": "ROIC vs WACC Spread",
                    "condition": "<",
                    "threshold_value": 0.0,
                    "unit": "PERCENT",
                    "narrative_explanation": "Value destruction if ROIC falls below cost of capital.",
                },
            ]
        return resolved_falsifiers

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
        candles = self._read_candles(clean_ticker)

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
            day_today = dt_latest.date()
            date_today = day_today.isoformat()

            # Approx 252 trading days for 1Y
            idx_1y = max(0, len(candles) - 253)
            bar_1y = candles[idx_1y]
            p_1y_d = _parse_dec(bar_1y.close)
            dt_1y = datetime.fromtimestamp(bar_1y.timestamp / 1000.0, tz=local_tz)
            day_1y = dt_1y.date()
            date_1y = day_1y.isoformat()

            # Approx 756 trading days for 3Y
            idx_3y = max(0, len(candles) - 757)
            bar_3y = candles[idx_3y]
            p_3y_d = _parse_dec(bar_3y.close)
            dt_3y = datetime.fromtimestamp(bar_3y.timestamp / 1000.0, tz=local_tz)
            day_3y = dt_3y.date()
            date_3y = day_3y.isoformat()

        # 2. Query fundamentals via Port (Strictly zero yfinance in application layer)
        curr_pe_d: Optional[Decimal] = None
        pe_5y_high_d: Optional[Decimal] = None
        uses_forward_pe = False
        rev_growth_d: Optional[Decimal] = None
        then_growth_d: Optional[Decimal] = None
        upcoming_earnings = None
        company_name = clean_ticker
        eps_history = ReportedEpsHistory([])
        closes: List[Tuple[date, Decimal]] = []

        fundamentals_from = None
        if self._fundamentals_provider:
            is_thai = resolve_market(clean_ticker, market) == "TH"
            provider_symbol = with_thai_suffix(clean_ticker) if is_thai else clean_ticker
            try:
                prof = self._fundamentals_provider.get_stock_profile(provider_symbol) or {}
                curr_pe_d = _parse_dec(prof.get("trailing_pe"))
                if not curr_pe_d:
                    curr_pe_d = _parse_dec(prof.get("forward_pe"))
                    uses_forward_pe = curr_pe_d is not None
                rev_growth_d = _parse_dec(prof.get("revenue_growth_pct"))
                then_growth_d = _parse_dec(prof.get("then_growth_pct"))
                upcoming_earnings = prof.get("upcoming_earnings_date")
                fundamentals_from = prof.get("data_from")
                company_name = prof.get("company_name") or company_name
                eps_history = ReportedEpsHistory(
                    [(day, _parse_dec(eps)) for day, eps in prof.get("reported_eps") or []]
                )
                closes = [(day, Decimal(str(close))) for day, close in prof.get("unadjusted_closes") or []]
            except Exception as e:
                log.warning("Fundamentals provider failed for %s: %s", clean_ticker, e)

        # Past and present ratios must share one EPS basis: reported EPS for both, or no comparison.
        eps_now_d = eps_1y_d = eps_3y_d = then_pe_d = None
        if current_price_d is not None:
            eps_now_d = eps_history.trailing_eps(day_today)
            eps_1y_d = eps_history.trailing_eps(day_1y)
            eps_3y_d = eps_history.trailing_eps(day_3y)
        if eps_now_d is not None:
            pe_5y_high_d = eps_history.five_year_pe_high(closes)
            curr_pe_d = eps_history.trailing_pe(day_today, current_price_d)
            uses_forward_pe = False
            close_1y_d = next((close for day, close in reversed(closes) if day <= day_1y), None)
            if close_1y_d is not None:
                then_pe_d = eps_history.trailing_pe(day_1y, close_1y_d)

        honest_gaps = _honest_gaps(
            current_price_d, curr_pe_d, pe_5y_high_d, uses_forward_pe, rev_growth_d, fundamentals_from, eps_now_d,
            eps_3y_d, eps_1y_d,
        )

        # 3. Load portfolio holding context
        holding_summary, purchases, is_company = self._read_holding(portfolio_id, clean_ticker)

        # 4. Price Move Decompositions (1Y and 3Y) — omitted if real price or EPS is unavailable
        decompositions = _decompose_price_moves(
            current_price_d, p_1y_d, p_3y_d, date_today, date_1y, date_3y, eps_now_d, eps_3y_d, eps_1y_d,
        )

        # 5. Then vs Now Reconstruction — omitted if current market price is unavailable
        is_held = holding_summary["is_held"]
        entry_price = holding_summary.get("avg_cost")
        entry_date = holding_summary["entry_date"]
        if is_held:
            avg_cost_d = _parse_dec(entry_price)
            then_pe_d = (
                eps_history.purchase_pe(purchases, avg_cost_d)
                if purchases and avg_cost_d is not None and eps_now_d is not None
                else None
            )
            if entry_date is None:
                honest_gaps.append("The purchase date is unknown because the trade log does not match the units held.")

        then_now_snap: Optional[ThenVsNowSnapshot] = None
        if current_price_d is not None and (entry_price is not None or p_1y_d is not None):
            then_now_snap = ThenVsNowReconstructionEngine.evaluate(
                is_held=is_held,
                entry_date=entry_date,
                purchase_count=len(purchases),
                entry_price=entry_price if is_held else (float(p_1y_d) if p_1y_d is not None else None),
                current_price=float(current_price_d),
                then_pe=float(then_pe_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if then_pe_d is not None else None,
                now_pe=float(curr_pe_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if curr_pe_d is not None else None,
                then_growth_pct=float(then_growth_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if then_growth_d is not None else None,
                now_growth_pct=float(rev_growth_d.quantize(_Q1, rounding=ROUND_HALF_UP)) if rev_growth_d is not None else None,
            )

        # 6. Portfolio-Aware Decision Triggers (Dynamic Institutional Theses)
        resolved_falsifiers = self._resolve_falsifiers(clean_ticker, is_company)

        triggers = PortfolioTriggerResolver.resolve_triggers(
            falsifiers=resolved_falsifiers,
            holding_context=holding_summary,
            technical_stage=(2 if current_price_d >= p_1y_d else 4) if current_price_d is not None and p_1y_d is not None else None,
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
