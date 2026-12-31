"""Application use-case service for Thesis lifecycle & As-Of Research State.



Architecture Rule (Layer 2 - Application):

Orchestrates domain models (ThesisEvaluator, ThesisClaimRecord) and ports.

Strictly zero imports from infrastructure or external frameworks.

"""

from __future__ import annotations



from datetime import date, datetime, timezone

from decimal import Decimal

import logging
import threading

from typing import Any, Dict, List, Optional, Sequence, Tuple



from core.market_calendar import BANGKOK_TZ
from core.provenance import is_available_as_of, normalize_utc_iso

from core.security import validate_ticker

from core.thesis.evaluator import ThesisEvaluator

from core.thesis.evidence_taxonomy import EvidenceTier
from core.thesis.metrics import STATEMENT_METRICS, QuarterFigure, RuleReading, is_entered_by_hand

from core.thesis.models import (

    CatalystEvent,

    FalsifierRule,

    ThesisClaimRecord,

    ThesisExceptionRow,

)

from application.thesis.ports import (

    MarketObservationPort,
    QuarterFigurePort,
    ResultsDayPort,

    ThesisExceptionStorePort,

    ThesisStorePort,

)
from core.portfolio.security_identity import symbol_lookup_variants
from core.thesis.results_day import waits_for_results, with_current_results_day



log = logging.getLogger(__name__)





class ThesisApplicationService:

    """Coordinates structured thesis lifecycle, As-Of history queries, and watchdog scans."""



    def __init__(

        self,

        store: ThesisStorePort,

        exception_store: Optional[ThesisExceptionStorePort] = None,

        market_observer: Optional[MarketObservationPort] = None,

        quarter_figures: Optional[QuarterFigurePort] = None,
        results_days: Optional[ResultsDayPort] = None,

    ) -> None:

        self._store = store

        self._exception_store = exception_store

        self._market_observer = market_observer

        self._quarter_figures = quarter_figures
        self._results_days = results_days



    def record_new_thesis(

        self,

        ticker: str,

        claim_statement: str,

        falsifiers: Sequence[FalsifierRule] = (),

        catalysts: Sequence[CatalystEvent] = (),

        evidence_tier: EvidenceTier = EvidenceTier.DOCUMENTED,

        author_role: str = "HUMAN_PM",

        as_of_utc: Optional[str] = None,

    ) -> ThesisClaimRecord:

        """Records initial version (v1) of an investment thesis claim."""

        clean_ticker = validate_ticker(ticker)

        if self._store.load_claims(clean_ticker) and self._store.get_active_claim(clean_ticker) is None:
            return self.revise_thesis(
                ticker=clean_ticker,
                claim_statement=claim_statement,
                falsifiers=falsifiers,
                catalysts=catalysts,
                evidence_tier=evidence_tier,
                author_role=author_role,
                as_of_utc=as_of_utc,
            )

        now_utc = normalize_utc_iso(as_of_utc) if as_of_utc else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        claim_id = f"TH-{clean_ticker}-v1"



        claim = ThesisClaimRecord.create(

            claim_id=claim_id,

            ticker=clean_ticker,

            version=1,

            as_of_utc=now_utc,

            claim_statement=claim_statement,

            falsifiers=falsifiers,

            linked_catalysts=catalysts,

            status="ACTIVE",

            evidence_tier=evidence_tier,

            author_role=author_role,

            prior_claim_id=None,

        )

        self._store.save_claim(claim)

        log.info("Recorded new thesis claim %s for %s", claim_id, clean_ticker)

        return claim



    _ticker_locks_guard = threading.Lock()
    _ticker_locks: Dict[str, threading.Lock] = {}

    @classmethod
    def _get_ticker_lock(cls, ticker: str) -> threading.Lock:
        with cls._ticker_locks_guard:
            lock = cls._ticker_locks.get(ticker)
            if lock is None:
                lock = threading.Lock()
                cls._ticker_locks[ticker] = lock
            return lock

    def revise_thesis(
        self,
        ticker: str,
        claim_statement: str,
        falsifiers: Sequence[FalsifierRule] = (),
        catalysts: Sequence[CatalystEvent] = (),
        evidence_tier: EvidenceTier = EvidenceTier.DOCUMENTED,
        author_role: str = "HUMAN_PM",
        prior_claim_id: Optional[str] = None,
        as_of_utc: Optional[str] = None,
    ) -> ThesisClaimRecord:
        """Creates a new version (vN) in the append-only ledger linked to prior_claim_id."""
        clean_ticker = validate_ticker(ticker)
        with self._get_ticker_lock(clean_ticker):
            history = self._store.load_claims(clean_ticker)
            new_version = (max([c.version for c in history], default=0) + 1)
            parent_id = prior_claim_id or (history[-1].claim_id if history else None)
            claim_id = f"TH-{clean_ticker}-v{new_version}"
            now_utc = normalize_utc_iso(as_of_utc) if as_of_utc else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            claim = ThesisClaimRecord.create(
                claim_id=claim_id,
                ticker=clean_ticker,
                version=new_version,
                as_of_utc=now_utc,
                claim_statement=claim_statement,
                falsifiers=falsifiers,
                linked_catalysts=catalysts,
                status="ACTIVE",
                evidence_tier=evidence_tier,
                author_role=author_role,
                prior_claim_id=parent_id,
            )
            self._store.save_claim(claim)
            log.info("Appended revised thesis claim %s (parent: %s) for %s", claim_id, parent_id, clean_ticker)
            self._close_superseded_exceptions(history)

            return claim



    def retire_thesis(self, ticker: str, author_role: str = "HUMAN_PM") -> Optional[ThesisClaimRecord]:
        """Stops watching a ticker by appending a RETIRED version; earlier versions stay in history."""

        clean_ticker = validate_ticker(ticker)

        with self._get_ticker_lock(clean_ticker):
            history = self._store.load_claims(clean_ticker)
            current = self._store.get_active_claim(clean_ticker)
            if current is None:
                self._close_superseded_exceptions(history)
                return None

            version = max(c.version for c in history) + 1
            claim = ThesisClaimRecord.create(
                claim_id=f"TH-{clean_ticker}-v{version}",
                ticker=clean_ticker,
                version=version,
                as_of_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                claim_statement=current.claim_statement,
                falsifiers=current.falsifiers,
                linked_catalysts=current.linked_catalysts,
                status="RETIRED",
                evidence_tier=current.evidence_tier,
                author_role=author_role,
                prior_claim_id=current.claim_id,
            )
            self._store.save_claim(claim)
            log.info("Retired thesis claim %s for %s", current.claim_id, clean_ticker)
            self._close_superseded_exceptions(history)
            return claim

    def _close_superseded_exceptions(self, replaced: Sequence[ThesisClaimRecord]) -> None:
        """Pending alerts are read by ticker, so alerts of replaced versions must be closed here."""
        if not self._exception_store or not replaced:
            return
        try:
            self._exception_store.supersede_exceptions([c.claim_id for c in replaced])
        except Exception as err:
            log.warning("Could not close alerts of replaced thesis versions for %s: %s", replaced[-1].ticker, err)



    def get_active_thesis(self, ticker: str) -> Optional[ThesisClaimRecord]:

        """Loads latest active claim for the specified ticker."""

        claim = self._store.get_active_claim(validate_ticker(ticker))
        return self._with_results_day(claim) if claim else None

    def _with_results_day(self, claim: ThesisClaimRecord) -> ThesisClaimRecord:
        """Shows the results day the calendar gives now; the saved version stays as it was written."""
        if self._results_days is None or not waits_for_results(claim):
            return claim
        try:
            return with_current_results_day(claim, self._results_days.saved_results_day(claim.ticker))
        except Exception as err:
            log.warning("Could not read the results day of %s: %s", claim.ticker, err)
            return claim



    def get_thesis_as_of(self, ticker: str, as_of_utc: str) -> Optional[ThesisClaimRecord]:

        """Time-travel query: retrieves the active claim record effective as of the specified historical date."""

        history = self._store.load_claims(validate_ticker(ticker))

        eligible = [c for c in history if is_available_as_of(c.as_of_utc, as_of_utc)]

        if not eligible:

            return None

        # Sort by version descending and return latest applicable

        eligible.sort(key=lambda c: c.version, reverse=True)

        return eligible[0]



    def list_active_theses(self) -> List[ThesisClaimRecord]:

        """Returns all currently active thesis claims across the fund."""

        return [self._with_results_day(claim) for claim in self._store.list_all_active_claims()]



    # R20 alias for backward-compatibility with callers/tools expecting list_all_theses

    def list_all_theses(self) -> List[ThesisClaimRecord]:

        """Alias for list_active_theses to satisfy callers/tools."""

        return self.list_active_theses()



    def get_thesis_coverage(self, portfolio_tickers: Sequence[str]) -> Dict[str, Any]:

        """Calculates thesis coverage metrics across given portfolio tickers."""

        clean_tickers_list: List[str] = []
        for t in portfolio_tickers:
            if not t or not str(t).strip():
                continue
            try:
                clean_tickers_list.append(validate_ticker(t))
            except ValueError as err:
                log.warning("Skipping invalid ticker %r during thesis coverage: %s", t, err)
        clean_tickers = sorted(list(set(clean_tickers_list)))
        clean_tickers_set = set(clean_tickers)

        active_claims = self.list_active_theses()

        covered_tickers_set = {c.ticker.strip().upper() for c in active_claims}



        covered: List[str] = []

        uncovered: List[str] = []

        for t in clean_tickers:

            if any(v in covered_tickers_set for v in symbol_lookup_variants(t, "TH")):

                covered.append(t)

            else:

                uncovered.append(t)



        total = len(clean_tickers)

        cov_count = len(covered)

        cov_pct = round((cov_count / total * 100.0), 1) if total > 0 else 0.0

        monitored_theses = [
            {
                "claim_id": c.claim_id,
                "ticker": c.ticker,
                "version": c.version,
                "as_of_utc": c.as_of_utc,
                "status": c.status,
                "author_role": c.author_role,
                "evidence_tier": c.evidence_tier.value,
                "claim_statement": c.claim_statement,
                "in_portfolio": any(v in clean_tickers_set for v in symbol_lookup_variants(c.ticker, "TH")),
                "falsifiers": [
                    {
                        "falsifier_id": f.falsifier_id,
                        "metric_name": f.metric_name,
                        "operator": f.operator,
                        "threshold_value": str(f.threshold_value),
                        "unit": f.unit,
                        "period_basis": f.period_basis,
                        "invalidation_impact": f.invalidation_impact,
                    }
                    for f in c.falsifiers
                ],
                "linked_catalysts": [
                    {
                        "catalyst_id": cat.catalyst_id,
                        "event_name": cat.event_name,
                        "expected_date_str": cat.expected_date_str,
                        "status": cat.status,
                    }
                    for cat in c.linked_catalysts
                ],
            }
            for c in sorted(active_claims, key=lambda x: (x.as_of_utc or "", x.ticker), reverse=True)
        ]

        return {

            "total_holdings_count": total,

            "covered_count": cov_count,

            "uncovered_count": len(uncovered),

            "coverage_pct": cov_pct,

            "covered_tickers": covered,

            "uncovered_tickers": uncovered,

            "monitored_theses": monitored_theses,

        }



    def run_watchdog_scan(

        self,

        ticker: Optional[str] = None,

        as_of_date_str: Optional[str] = None,

        observed_metrics_override: Optional[Dict[str, Decimal]] = None,

        observed_events_override: Optional[Dict[str, Dict[str, Any]]] = None,

        observed_metrics_by_ticker: Optional[Dict[str, Dict[str, Decimal]]] = None,

    ) -> List[ThesisExceptionRow]:

        """Scans active claims against market reality and records exceptions."""

        now_date = as_of_date_str or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d")

        now_utc = f"{now_date}T00:00:00Z" if as_of_date_str else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        claims = [self.get_active_thesis(ticker)] if ticker else self.list_active_theses()

        valid_claims = [c for c in claims if c is not None]



        all_exceptions: List[ThesisExceptionRow] = []

        # One source read per scan: each read covers every ticker and is expensive.
        observer = self._market_observer.snapshot() if self._market_observer else None

        for claim in valid_claims:

            metrics: Dict[str, Decimal] = {}

            # Use overrides or query via market observation port
            if observed_metrics_by_ticker and claim.ticker in observed_metrics_by_ticker:
                metrics.update(observed_metrics_by_ticker[claim.ticker])
            if observed_metrics_override:
                for k, v in observed_metrics_override.items():
                    if k not in metrics:
                        metrics[k] = v

            figures, notes = self._fill_metrics(claim, observer, metrics, date.fromisoformat(now_date[:10]))

            events: Dict[str, Dict[str, Any]] = {}
            if observed_events_override:
                events.update(observed_events_override)

            exceptions = ThesisEvaluator.evaluate_claim(

                claim=claim,

                observed_metrics=metrics,

                as_of_date_str=now_date,

                detected_at_utc=now_utc,

                observed_events=events,

                source_citations={name: f"{fig.source} งวด {fig.period}" for name, fig in figures.items()},

                unavailable_notes=notes,

            )



            for exc in exceptions:

                all_exceptions.append(exc)

                if self._exception_store:

                    try:

                        self._exception_store.insert_exception(exc)

                    except Exception as err:

                        log.warning("Could not persist exception %s: %s", exc.exception_id, err)

            self._resolve_cleared_alerts(claim, exceptions, metrics, now_date)



        return all_exceptions



    def _fill_metrics(
        self,
        claim: ThesisClaimRecord,
        observer: Optional[MarketObservationPort],
        metrics: Dict[str, Decimal],
        as_of: date,
    ) -> Tuple[Dict[str, QuarterFigure], Dict[str, str]]:
        """Adds the metrics the claim's rules need: from saved analyses, else the latest reported quarter.

        Returns the quarterly figures used, and why a figure at hand was not used.
        """
        figures: Dict[str, QuarterFigure] = {}
        notes: Dict[str, str] = {}
        for name in dict.fromkeys(f.metric_name for f in claim.falsifiers):
            if name in metrics:
                continue
            val = observer.get_financial_metric(claim.ticker, name) if observer else None
            if val is not None:
                try:
                    metrics[name] = Decimal(str(val))
                except Exception:
                    pass
                continue
            figure = self._quarter_figures.latest(claim.ticker, name) if self._quarter_figures else None
            if figure is None or not figure.is_known_on(as_of):
                continue
            if figure.is_too_old_on(as_of):
                notes[name] = f"ตัวเลขเก่าเกินไป: งวด {figure.period} จบ {figure.period_end}"
                continue
            figures[name] = figure
            metrics[name] = figure.value
        return figures, notes

    def read_rules(self, ticker: str) -> List[RuleReading]:
        """What each rule of the active thesis is checked against today. Raises no alerts."""
        claim = self.get_active_thesis(ticker)
        if claim is None:
            return []
        now = datetime.now(BANGKOK_TZ)
        metrics: Dict[str, Decimal] = {}
        observer = self._market_observer.snapshot() if self._market_observer else None
        figures, notes = self._fill_metrics(claim, observer, metrics, now.date())
        readings = []
        for rule in claim.falsifiers:
            name = rule.metric_name
            value = metrics.get(name)
            breached = None
            if value is not None:
                breached = ThesisEvaluator.evaluate_falsifier(claim, rule, value, now.isoformat()) is not None
            readings.append(
                RuleReading(rule, breached, value, figures.get(name), notes.get(name, ""), is_entered_by_hand(name))
            )
        return readings

    def record_figure(self, ticker: str, metric_name: str, figure: QuarterFigure) -> None:
        """Saves a figure the company published, for a rule of the active thesis that needs one."""
        claim = self.get_active_thesis(ticker)
        if claim is None:
            raise LookupError(f"ไม่พบ thesis ที่ใช้งานอยู่ของ {ticker}")
        if self._quarter_figures is None or not is_entered_by_hand(metric_name) or metric_name not in {
            f.metric_name for f in claim.falsifiers
        }:
            raise ValueError(f"กรอก {metric_name} เองไม่ได้")
        if not figure.value.is_finite():
            raise ValueError("ค่าต้องเป็นตัวเลข")
        if not figure.is_known_on(datetime.now(BANGKOK_TZ).date()):
            raise ValueError("วันจบงวดต้องไม่อยู่ในอนาคต")
        self._quarter_figures.record(claim.ticker, metric_name, figure)
        log.info("[THESIS FIGURE] | %s %s %s | %s", claim.ticker, metric_name, figure.value, figure.period)

    def refresh_company_data(self) -> None:
        """Fetches what active theses are read with, statements and results days, so that pages never wait for it."""
        for claim in self.list_active_theses():
            if self._quarter_figures and any(f.metric_name in STATEMENT_METRICS for f in claim.falsifiers):
                try:
                    self._quarter_figures.refresh(claim.ticker)
                except Exception as err:
                    log.warning("Could not refresh statements of %s: %s", claim.ticker, err)
            if self._results_days and waits_for_results(claim):
                try:
                    self._results_days.refresh_results_day(claim.ticker)
                except Exception as err:
                    log.warning("Could not refresh the results day of %s: %s", claim.ticker, err)

    def _resolve_cleared_alerts(
        self,
        claim: ThesisClaimRecord,
        raised: Sequence[ThesisExceptionRow],
        metrics: Dict[str, Decimal],
        as_of_date_str: str,
    ) -> None:
        """Closes earlier alerts of a claim whose rule was checked again and is back to normal."""
        if not self._exception_store:
            return
        try:
            rows = self._exception_store.list_pending_exceptions(claim.ticker, limit=1000)
            cleared = ThesisEvaluator.cleared_rule_alerts(
                [r for r in rows if r.claim_id == claim.claim_id], raised, metrics, as_of_date_str
            )
            if cleared:
                self._exception_store.resolve_exceptions([r.exception_id for r in cleared])
                log.info("Resolved %d cleared thesis alerts for %s", len(cleared), claim.ticker)
        except Exception as err:
            log.warning("Could not resolve cleared alerts for %s: %s", claim.ticker, err)

