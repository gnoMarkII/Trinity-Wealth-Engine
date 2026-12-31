"""Application Service for Automated Thesis & Falsifiers Synthesis.

Architecture Rule (Layer 2 - Application):
Orchestrates conversion of research notes, valuation models, and portfolio holdings
into structured, verifiable ThesisClaimRecords with quantitative FalsifierRules and Catalysts.
Strictly zero imports from API, infrastructure, or external frameworks.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.security import validate_ticker
from core.thesis.evidence_taxonomy import EvidenceTier
from core.input_sanitizer import sanitize_untrusted_input
from core.thesis.claim_validator import (
    ClaimRecord,
    ClaimValidationResult,
    batch_validate_claims,
    validate_claim_evidence,
)
from core.equity_analytics.analysis_view import AnalysisView
from core.thesis.metrics import company_floor
from core.thesis.results_day import CALENDAR_SOURCE, UNSCHEDULED, undated_disclosure_id
from core.thesis.models import (
    CatalystEvent,
    FalsifierRule,
    ThesisClaimRecord,
)
from core.portfolio_advisory.guardrails import resolve_holding_currency_and_market
from application.thesis.thesis_service import ThesisApplicationService
from core.portfolio.security_identity import classify_asset_type, market_currency, resolve_market, same_security

log = logging.getLogger(__name__)

# Only these report revenue, margins and earnings; everything else is watched by price.
_COMPANY_ASSET_CLASSES = ("EQUITY", "REIT")
_DEFAULT_STOP_RATIO = Decimal("0.85")
_LOWEST_STOP_RATIO = Decimal("0.70")


def _usable_stop(stop: Optional[Decimal], price: Decimal) -> bool:
    """Whether a price floor could warn in time: under today's price, but not so far under that it never fires."""
    return stop is not None and price * _LOWEST_STOP_RATIO <= stop < price


def _price_and_name(
    clean_ticker: str, analysis: Optional[AnalysisView], company_name: str, unit_currency: str, holding: Any,
) -> Tuple[Decimal, str, str]:
    """The price of the analysis, else of the holding, with its currency."""
    current_price = analysis.price if analysis and analysis.price and analysis.price > 0 else Decimal("0")

    # Fallback to portfolio holdings if price missing from sidecar
    if current_price <= Decimal("0") and holding is not None:
        try:
            _, native_curr = resolve_holding_currency_and_market(holding)
            if native_curr:
                unit_currency = native_curr
            p_val = getattr(holding, "current_price_thb", None) if unit_currency == "THB" else getattr(holding, "current_price_usd", None)
            if p_val is None:
                p_val = getattr(holding, "current_price", None)
            if p_val:
                current_price = Decimal(str(p_val))
                company_name = getattr(holding, "company_name", None) or company_name
        except Exception as exc:
            log.warning("Could not resolve portfolio holding price for %s: %s", clean_ticker, exc)
    return current_price, unit_currency, company_name


def _choose_stop_loss(
    custom_stop_loss: Optional[float], analysis: Optional[AnalysisView], current_price: Decimal, base_summary: str,
) -> Optional[Decimal]:
    stop_loss: Optional[Decimal] = None
    if custom_stop_loss is not None:
        stop_loss = Decimal(str(custom_stop_loss))
    else:
        match_stop = re.search(r"ตัดขาดทุนที่\s*([\d\.,]+)", base_summary)
        if match_stop:
            try:
                stop_loss = Decimal(match_stop.group(1).replace(",", ""))
            except Exception:
                stop_loss = None
        if not _usable_stop(stop_loss, current_price):
            stop_loss = analysis.bear_case_value if analysis else None
        if not _usable_stop(stop_loss, current_price):
            # Without a price no floor can be checked, so none is set
            stop_loss = (current_price * _DEFAULT_STOP_RATIO).quantize(Decimal("0.01"))
    return stop_loss


def _choose_margin_floor(
    custom_margin_floor: Optional[float], analysis: Optional[AnalysisView], is_company: bool, base_summary: str,
) -> Tuple[Optional[Decimal], str]:
    margin_floor: Optional[Decimal] = None
    margin_metric = "operating_margin"
    if custom_margin_floor is not None:
        margin_floor = Decimal(str(custom_margin_floor))
    elif is_company:
        match_margin = re.search(r"Margin\s*ไม่ให้ต่ำกว่า\s*([\d\.]+)%", base_summary)
        if match_margin:
            try:
                margin_floor = Decimal(match_margin.group(1))
            except Exception:
                margin_floor = None
        if margin_floor is None:
            op_margin = analysis.operating_margin_pct if analysis else None
            if op_margin is not None:
                margin_floor = company_floor(op_margin)
            else:
                margin_floor = company_floor(analysis.fcf_margin_pct if analysis else None)
                margin_metric = "fcf_margin"
    return margin_floor, margin_metric


def _falsifier_rules(
    clean_ticker: str, unit_currency: str, stop_loss: Optional[Decimal], growth_floor: Optional[Decimal],
    margin_floor: Optional[Decimal], margin_metric: str,
) -> List[FalsifierRule]:
    falsifiers: List[FalsifierRule] = []
    if stop_loss is not None and stop_loss > Decimal("0"):
        falsifiers.append(
            FalsifierRule(
                falsifier_id=f"FAL-{clean_ticker}-PRICE-STOP",
                metric_name="current_price",
                operator="<",
                threshold_value=stop_loss,
                unit=unit_currency,
                period_basis="DAILY",
                invalidation_impact="FORCES_PORTFOLIO_TRIM",
                narrative_explanation=f"Price falling below {unit_currency} {stop_loss} breaches stop-loss discipline.",
            )
        )

    if growth_floor is not None:
        falsifiers.append(
            FalsifierRule(
                falsifier_id=f"FAL-{clean_ticker}-REV-GROWTH",
                metric_name="revenue_growth_yoy",
                operator="<",
                threshold_value=growth_floor,
                unit="PERCENT",
                period_basis="QUARTERLY",
                invalidation_impact="BREAKS_BUY_CASE",
                narrative_explanation=f"Revenue growth decelerating below {growth_floor}% YoY indicates fundamental impairment.",
            )
        )

    if margin_floor is not None:
        falsifiers.append(
            FalsifierRule(
                falsifier_id=f"FAL-{clean_ticker}-MARGIN-FLOOR",
                metric_name=margin_metric,
                operator="<",
                threshold_value=margin_floor,
                unit="PERCENT",
                period_basis="QUARTERLY",
                invalidation_impact="FORCES_PORTFOLIO_TRIM",
                narrative_explanation=f"{margin_metric} compression below {margin_floor}% signals cost escalation.",
            )
        )
    return falsifiers


def _catalyst_events(clean_ticker: str, is_company: bool, catalyst_date_str: Optional[str]) -> List[CatalystEvent]:
    catalysts: List[CatalystEvent] = []
    if catalyst_date_str:
        catalysts = [
            CatalystEvent(
                catalyst_id=f"CAT-{clean_ticker}-EARNINGS",
                event_name=f"{clean_ticker} Quarterly Earnings Release",
                expected_date_str=catalyst_date_str,
                confidence_window_days=7,
                source_locator=CALENDAR_SOURCE,
                status="PENDING",
                direction="N/A",
            )
        ]
    elif is_company:
        catalysts = [
            CatalystEvent(
                catalyst_id=undated_disclosure_id(clean_ticker),
                event_name=f"{clean_ticker} Periodic Financial Disclosure",
                expected_date_str=UNSCHEDULED,
                confidence_window_days=14,
                source_locator=f"{clean_ticker} SEC/SET Disclosures",
                status="PENDING",
                direction="N/A",
            )
        ]
    return catalysts


def _claims_behind_floors(
    custom_growth_floor: Optional[float], custom_margin_floor: Optional[float], clean_ticker: str,
    analysis: Optional[AnalysisView], is_company: bool, yoy_growth: Any, margin_metric: str,
) -> List[ClaimRecord]:
    """An analysis holds no filing of the company, so its figures count as worked out, not as documented."""
    # An analysis holds no filing of the company, so its figures count as worked out, not as documented
    source_citation = f"Internal sidecar analysis for {clean_ticker} (unverified against primary regulatory filing)"

    claimed_margin_val = None
    if analysis is not None:
        op_margin_val = analysis.operating_margin_pct
        claimed_margin_val = op_margin_val if op_margin_val is not None else analysis.fcf_margin_pct

    claims_to_validate: List[ClaimRecord] = []
    if is_company and custom_growth_floor is None and yoy_growth is not None:
        claims_to_validate.append(
            ClaimRecord(
                claim_id=f"CLM-{clean_ticker}-REV-GROWTH",
                ticker=clean_ticker,
                statement=f"{clean_ticker} revenue growth baseline is {yoy_growth}% YoY.",
                metric_name="revenue_growth_yoy",
                claimed_value=Decimal(str(yoy_growth)),
                evidence_tier=EvidenceTier.INFERRED,
                source_locator=source_citation,
                tolerance_bps=100,
            )
        )
    if is_company and custom_margin_floor is None and claimed_margin_val is not None:
        claims_to_validate.append(
            ClaimRecord(
                claim_id=f"CLM-{clean_ticker}-MARGIN-FLOOR",
                ticker=clean_ticker,
                statement=f"{clean_ticker} {margin_metric} baseline is {claimed_margin_val}%.",
                metric_name=margin_metric,
                claimed_value=Decimal(str(claimed_margin_val)),
                evidence_tier=EvidenceTier.INFERRED,
                source_locator=source_citation,
                tolerance_bps=100,
            )
        )
    return claims_to_validate


class ThesisSynthesisApplicationService:
    """Automates synthesis of institutional investment theses and falsifier boundaries."""

    def __init__(
        self,
        thesis_service: ThesisApplicationService,
        sidecar_reader: Optional[Callable[[str], Optional[AnalysisView]]] = None,
        portfolio_reader: Optional[Callable[..., Any]] = None,
        earnings_date_reader: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self._thesis_service = thesis_service
        self._earnings_date_reader = earnings_date_reader
        self._sidecar_reader = sidecar_reader
        self._portfolio_reader = portfolio_reader

    def synthesize_thesis_for_ticker(
        self,
        ticker: str,
        dry_run: bool = False,
        custom_stop_loss: Optional[float] = None,
        custom_growth_floor: Optional[float] = None,
        custom_margin_floor: Optional[float] = None,
        author_role: str = "HERMES_ADVISOR",
        portfolio_id: str = "default",
    ) -> Dict[str, Any]:
        """Synthesizes structured ThesisClaimRecord with verified quantitative falsifiers."""
        clean_ticker = validate_ticker(ticker)

        # 1. Check if an active thesis already exists
        existing = self._thesis_service.get_active_thesis(clean_ticker)
        if existing and existing.status == "ACTIVE":
            return {
                "status": "ALREADY_ACTIVE",
                "ticker": clean_ticker,
                "claim_id": existing.claim_id,
                "message": f"Active thesis {existing.claim_id} already exists for {clean_ticker}",
                "claim": existing.to_dict(),
            }

        # 2. Extract context from sidecar if available
        analysis: Optional[AnalysisView] = None
        if self._sidecar_reader:
            try:
                analysis = self._sidecar_reader(clean_ticker)
            except Exception as exc:
                log.warning("Could not read sidecar for %s: %s", clean_ticker, exc)

        company_name = (analysis.company_name if analysis else None) or clean_ticker
        market = resolve_market(clean_ticker, analysis.market if analysis else None)
        is_th = market == "TH"
        unit_currency = market_currency(market)

        holding = self._find_holding(clean_ticker, portfolio_id)
        has_company_floors = custom_growth_floor is not None or custom_margin_floor is not None
        # Naming a growth or margin floor is the caller's own statement that this is a company.
        if holding is None and analysis is None and self._portfolio_reader and not has_company_floors:
            raise ValueError(
                f"{clean_ticker} has no readable holding and no equity analysis, so its asset type and price are unknown."
            )
        asset_class = classify_asset_type(
            clean_ticker,
            asset_type_raw=getattr(holding, "asset_type", None),
            name=getattr(holding, "company_name", None),
        )
        is_company = asset_class in _COMPANY_ASSET_CLASSES
        if not is_company and has_company_floors:
            raise ValueError(
                f"{clean_ticker} is {asset_class}, not a company: revenue growth and margin floors do not apply."
            )

        current_price, unit_currency, company_name = _price_and_name(
            clean_ticker, analysis, company_name, unit_currency, holding,
        )

        base_summary = analysis.base_case_summary if analysis else ""
        sanitization = sanitize_untrusted_input(base_summary)
        if not sanitization.is_safe:
            log.warning("Untrusted instruction detected in sidecar for %s: %s", clean_ticker, [e.pattern_name for e in sanitization.exceptions])
            base_summary = sanitization.cleaned_text

        # 3. Determine Stop Loss threshold
        stop_loss = _choose_stop_loss(custom_stop_loss, analysis, current_price, base_summary)

        # 4. Determine Growth Floor threshold
        growth_floor: Optional[Decimal] = None
        yoy_growth = analysis.revenue_growth_pct if analysis else None
        if custom_growth_floor is not None:
            growth_floor = Decimal(str(custom_growth_floor))
        elif is_company:
            growth_floor = company_floor(yoy_growth)

        # 5. Determine Margin Floor threshold (separating operating_margin vs fcf_margin)
        margin_floor, margin_metric = _choose_margin_floor(custom_margin_floor, analysis, is_company, base_summary)

        # 6. Formulate Falsifier Rules
        falsifiers = _falsifier_rules(
            clean_ticker, unit_currency, stop_loss, growth_floor, margin_floor, margin_metric,
        )

        # 7. Formulate Catalyst Event (Check real calendar if available)
        catalyst_date_str = self._next_earnings_date(clean_ticker) if is_company else None
        catalysts = _catalyst_events(clean_ticker, is_company, catalyst_date_str)

        # 8. Claims behind the floors
        claims_to_validate = _claims_behind_floors(
            custom_growth_floor, custom_margin_floor, clean_ticker, analysis, is_company, yoy_growth, margin_metric,
        )

        validation_results, _ = batch_validate_claims(claims_to_validate, {})
        resolved_evidence_tier = EvidenceTier.INFERRED if sanitization.is_safe else EvidenceTier.UNVERIFIED

        # 9. Investment Claim Statement
        if len(base_summary.strip()) > 20:
            thesis_statement = base_summary.strip()
        elif is_company:
            thesis_statement = f"Long position in {company_name} ({clean_ticker}) supported by structural secular growth and resilient margin profile."
        else:
            thesis_statement = self.price_only_statement(clean_ticker, asset_class)

        now_utc = datetime.now(timezone.utc).isoformat()
        claim_record = ThesisClaimRecord.create(
            claim_id=f"TH-{clean_ticker}-v1",
            ticker=clean_ticker,
            version=1,
            as_of_utc=now_utc,
            claim_statement=thesis_statement,
            falsifiers=falsifiers,
            linked_catalysts=catalysts,
            status="ACTIVE",
            evidence_tier=resolved_evidence_tier,
            author_role=author_role,
        )

        if not dry_run:
            final_claim = self._thesis_service.record_new_thesis(
                ticker=clean_ticker,
                claim_statement=thesis_statement,
                falsifiers=falsifiers,
                catalysts=catalysts,
                evidence_tier=resolved_evidence_tier,
                author_role=author_role,
            )
        else:
            final_claim = claim_record

        res: Dict[str, Any] = {
            "status": "SYNTHESIZED",
            "ticker": clean_ticker,
            "dry_run": dry_run,
            "claim_id": final_claim.claim_id,
            "evidence_tier": resolved_evidence_tier.value,
            "is_untrusted_input_sanitized": not sanitization.is_safe,
            "claim_validations": [v.to_dict() for v in validation_results],
            "falsifiers": [f.to_dict() for f in falsifiers],
            "falsifiers_count": len(falsifiers),
            "catalysts": [c.to_dict() for c in catalysts],
            "catalysts_count": len(catalysts),
            "growth_floor_pct": float(growth_floor) if growth_floor is not None else None,
            "margin_floor_pct": float(margin_floor) if margin_floor is not None else None,
            "stop_loss": float(stop_loss) if stop_loss is not None else None,
            "claim": final_claim.to_dict(),
        }
        if not sanitization.is_safe:
            res["security_warning"] = "UNTRUSTED_INSTRUCTION_DETECTED"
            res["sanitization_exceptions"] = [e.pattern_name for e in sanitization.exceptions]
        return res

    @staticmethod
    def price_only_statement(ticker: str, asset_class: str) -> str:
        """Statement for gold, funds and other holdings that have no company accounts."""
        return (
            f"{ticker} is held as {asset_class.lower()} and is watched by price only; "
            "revenue, margin and earnings rules do not apply. Its share of the portfolio is governed by the bucket targets."
        )

    def _next_earnings_date(self, ticker: str) -> Optional[str]:
        """The next results day, or None when it is unknown or could not be read."""
        if not self._earnings_date_reader:
            return None
        try:
            return self._earnings_date_reader(ticker) or None
        except Exception as exc:
            log.warning("Could not read the next earnings date for %s: %s", ticker, exc)
            return None

    def _find_holding(self, ticker: str, portfolio_id: str) -> Optional[Any]:
        """Returns the holding for a ticker, or None when it is not held or the portfolio is unreadable."""
        if not self._portfolio_reader:
            return None
        try:
            state = self._portfolio_reader(portfolio_id=portfolio_id, refresh_prices=False)
        except Exception as exc:
            log.warning("Could not read portfolio holdings for %s: %s", ticker, exc)
            return None
        for h in getattr(state, "holdings", []) or []:
            if same_security(str(getattr(h, "symbol", "")).strip().upper(), ticker):
                return h
        return None

    def validate_thesis_claims(
        self,
        claims: Sequence[ClaimRecord],
        primary_source_facts: Dict[str, Any],
    ) -> tuple[List[ClaimValidationResult], bool]:
        """Validates quantitative claim batch against primary source facts."""
        return batch_validate_claims(claims, primary_source_facts)

    def batch_synthesize_portfolio_theses(
        self,
        portfolio_id: str = "default",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Scans portfolio holdings and synthesizes theses for all uncovered assets."""
        if not self._portfolio_reader:
            return {"error": "portfolio_reader is not wired"}

        try:
            p_state = self._portfolio_reader(portfolio_id=portfolio_id, refresh_prices=False)
        except Exception as exc:
            return {"error": f"Failed to read portfolio state: {exc}"}

        raw_holdings = getattr(p_state, "holdings", []) or []
        portfolio_tickers = [
            str(getattr(h, "symbol", "")).strip().upper()
            for h in raw_holdings
            if getattr(h, "symbol", None) and "CASH" not in str(getattr(h, "symbol", "")).upper()
        ]

        if not portfolio_tickers:
            return {
                "portfolio_id": portfolio_id,
                "message": "No active non-cash holdings in portfolio",
                "prior_coverage_pct": 0.0,
                "newly_synthesized_count": 0,
                "uncovered_remaining": [],
            }

        coverage = self._thesis_service.get_thesis_coverage(portfolio_tickers)
        uncovered = coverage.get("uncovered_tickers", [])

        synthesized_results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []

        for ticker in uncovered:
            try:
                res = self.synthesize_thesis_for_ticker(
                    ticker=ticker,
                    dry_run=dry_run,
                    author_role="HERMES_ADVISOR",
                    portfolio_id=portfolio_id,
                )
                synthesized_results.append(res)
            except Exception as err:
                log.exception("Error synthesizing thesis for %s: %s", ticker, err)
                errors.append({"ticker": ticker, "error": str(err)})

        new_coverage = self._thesis_service.get_thesis_coverage(portfolio_tickers) if not dry_run else coverage

        return {
            "portfolio_id": portfolio_id,
            "total_holdings": len(portfolio_tickers),
            "prior_coverage_pct": coverage.get("coverage_pct", 0.0),
            "prior_covered_count": coverage.get("covered_count", 0),
            "newly_synthesized_count": len(synthesized_results),
            "new_coverage_pct": new_coverage.get("coverage_pct", 0.0),
            "newly_synthesized": synthesized_results,
            "errors": errors,
        }
