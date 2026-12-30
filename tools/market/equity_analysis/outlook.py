"""What analysts expect against what the price expects, and whether the accounts were out long enough to use."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.equity_analytics.signal_audit import audit_signal_maturity
from schemas.micro_quant_schemas import ReverseDCFResult
from tools.market.consensus_engine import compute_horizon_matched_expectation_gap
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.inputs import Surroundings
from tools.market.equity_analysis.scores import Scores


@dataclass(frozen=True)
class Maturity:
    basis: str = "not_evaluated"
    passed: Optional[bool] = None
    flags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Outlook:
    worked_out_at: str
    as_of_date: str  # of the last price
    maturity: Maturity
    expectation_gap_pct: Optional[float]
    eps_momentum: Optional[float]
    consensus_status: str
    consensus_flags: List[str]
    pit_bands: Optional[Dict[str, Any]]
    pit_bands_status: str
    pit_observations: int


def look_ahead(basis: Basis, around: Surroundings, scores: Scores, reverse: ReverseDCFResult) -> Outlook:
    now = datetime.now(timezone.utc).isoformat()
    as_of_date = basis.snapshot.latest_ohlcv_date or now[:10]
    gap, eps_momentum, status, flags = compute_horizon_matched_expectation_gap(
        consensus_data=_consensus(around.revisions, scores.eps_estimate_change_30d_pct),
        market_implied_growth_pct=reverse.market_implied_growth_pct,
    )
    bands = around.pit_bands
    return Outlook(
        worked_out_at=now, as_of_date=as_of_date, maturity=_maturity(basis, as_of_date),
        expectation_gap_pct=gap, eps_momentum=eps_momentum, consensus_status=status, consensus_flags=flags,
        pit_bands=bands.model_dump() if bands is not None else None,
        pit_bands_status=bands.status if bands is not None else "unavailable",
        pit_observations=bands.observations_count if bands is not None else 0,
    )


def _maturity(basis: Basis, as_of_date: str) -> Maturity:
    """Only the SEC tells the day of the report. Without it, the end of the period can only prove that it is too early."""
    filed_on = basis.autopsy.filed_on if basis.autopsy else None
    known_from = filed_on or (basis.latest.fiscal_period_end if basis.latest else None)
    if not known_from:
        return Maturity()
    if not audit_signal_maturity(as_of_date=as_of_date, filing_date=str(known_from), embargo_days=2):
        return Maturity("immature_disclosure", False, ("immature_financial_disclosure:signal_audit",))
    return Maturity("mature", True) if filed_on else Maturity("filing_date_unknown")


def _consensus(revisions: Optional[dict], change_30d_pct: Optional[float]) -> Optional[dict]:
    if revisions is None or "trend_0y" in revisions:
        return revisions
    return {
        **revisions,
        "trend_0y": {
            "current_estimate": revisions.get("estimate_current"),
            "estimate_30d_ago": revisions.get("estimate_30d_ago"),
            "change_30d_pct": change_30d_pct,
        },
    }
