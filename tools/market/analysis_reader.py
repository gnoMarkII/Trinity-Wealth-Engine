"""The one way from a saved report to figures: check it, complete it, and give the view that all pages share.

Readers of a few figures take the view. Readers that print hundreds of them take the checked ``QuantSignals``.
It is outside ``core/`` because the core may not know the shape of the saved files.
"""
from __future__ import annotations

from typing import Any, Mapping

from core.equity_analytics.analysis_view import AnalysisView, view_of
from schemas.micro_quant_schemas import MicroQuantOutput, QuantSignals

# A report keeps these twice; one of the two places may be empty.
_KEPT_TWICE = (
    "piotroski_breakdown", "reverse_dcf_result", "tactical_setup", "insider_conviction", "earnings_guidance_context",
    "deterministic_scorecard", "thesis_falsifiers", "evidence_snapshot",
)


def complete_signals(report: MicroQuantOutput) -> QuantSignals:
    signals = report.quant_signals
    missing = {
        name: getattr(report, name) for name in _KEPT_TWICE if not getattr(signals, name) and getattr(report, name) is not None
    }
    return signals.model_copy(update=missing) if missing else signals


def view_of_report(report: MicroQuantOutput) -> AnalysisView:
    return view_of(
        complete_signals(report), analysis_date=report.analysis_date, base_case_summary=report.base_case_summary
    )


def read_report(raw: Mapping[str, Any]) -> AnalysisView:
    """Raises ``ValidationError`` for a file that is no report."""
    return view_of_report(MicroQuantOutput.model_validate(raw))
