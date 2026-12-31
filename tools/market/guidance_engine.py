"""Semantic & Quote-Anchored Guidance Validation Engine (Phase 3 & v3.1).

Binds earnings call transcripts to reported fiscal periods, extracts structured guidance,
and performs Two-Stage Quote Verification (verbatim text presence + parameter checks)
before feeding into the Deterministic Scorecard.
"""
from pathlib import Path
from typing import Optional, Tuple

from core.equity_analytics.canary_guard import scan_untrusted_text
from schemas.micro_quant_schemas import DataStatus, EarningsGuidanceContext
from tools.archivist.core import VAULT_PATH
from tools.market.guidance.claims import (
    GuidanceNote,
    add_billings_growth,
    add_operating_margin,
    management_tone,
    margin_trajectory,
    revenue_growth,
)
from tools.market.guidance.notes import _parse_quarter_tag, newest_call, why_out_of_date  # noqa: F401
from tools.market.guidance.quotes import compute_quote_hash, verified_quotes, verify_quote_presence  # noqa: F401


def extract_verified_earnings_guidance(
    ticker: str,
    target_fiscal_period: Optional[str] = None,
    vault_base: Optional[Path] = None,
) -> Tuple[Optional[EarningsGuidanceContext], list[str]]:
    """Extracts and verifies earnings guidance for given ticker and fiscal period.

    Returns:
        tuple[Optional[EarningsGuidanceContext], list[str]]: (guidance_context, data_quality_flags)
    """
    base_path = vault_base or VAULT_PATH
    call = newest_call(base_path, ticker.strip().upper())
    if call is None:
        return None, ["missing_earnings_call_transcript"]
    flags = why_out_of_date(call, target_fiscal_period)
    is_lagging = bool(flags)

    # Guard untrusted external transcript text against prompt injection / delimiter escapes
    body = call.body
    body_scan = scan_untrusted_text(body, raise_on_critical=False)
    if not body_scan.is_safe:
        flags.append("prompt_injection_detected:earnings_guidance")
        body = body_scan.sanitized_text

    said = call.metadata.get("guidance")
    said = said if isinstance(said, dict) else {}
    source = str(call.path.relative_to(base_path)).replace("\\", "/")
    note = GuidanceNote(
        said=said,
        quotes=verified_quotes(said.get("key_executive_quotes") or [], body, source, flags),
        period=call.period or call.path.stem.split("_")[0],
        source=source,
        flags=flags,
    )
    growth = revenue_growth(note)
    add_billings_growth(note)
    add_operating_margin(note)
    trajectory = margin_trajectory(note)

    status: DataStatus = "unavailable"
    if is_lagging and (growth is not None or note.claims or note.quotes):
        status = "partial"
    elif growth is not None or note.claims or trajectory is not None:
        status = "available"
    elif note.quotes:
        status = "partial"

    return EarningsGuidanceContext(
        fiscal_quarter=note.period,
        revenue_growth_guidance_pct=growth,
        operating_margin_trajectory=trajectory,
        management_tone=management_tone(said),
        verified_claims=note.claims,
        key_executive_quotes=note.quotes,
        source_note_path=source,
        status=status,
    ), flags
