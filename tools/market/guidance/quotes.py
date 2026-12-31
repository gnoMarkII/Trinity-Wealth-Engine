"""Quotes of the management count only when the note really contains them."""
import hashlib
import re
from typing import Any, Iterable, List, Optional, Tuple

from core.equity_analytics.canary_guard import scan_untrusted_text

ENOUGH_FROM_THE_BODY = 3
SHORTEST_FROM_THE_BODY = 15
_INJECTION_FLAG = "prompt_injection_quote_dropped:earnings_guidance"


def compute_quote_hash(quote_text: str) -> str:
    """Computes a SHA256 substring hash for source references."""
    normalized = " ".join(quote_text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def verify_quote_presence(quote_text: str, note_content: str) -> Tuple[bool, int, int]:
    """Verifies that quote exists verbatim inside the transcript/note content.

    Returns:
        tuple[bool, int, int]: (is_verified, start_char, end_char)
    """
    clean_quote = quote_text.strip()
    if not clean_quote:
        return False, -1, -1

    pos = note_content.find(clean_quote)
    if pos != -1:
        return True, pos, pos + len(clean_quote)

    # Secondary whitespace-tolerant search
    pattern = re.escape(clean_quote).replace(r"\ ", r"\s+")
    match = re.search(pattern, note_content)
    if match:
        return True, match.start(), match.end()

    return False, -1, -1


# A numeric claim is bound only to a verified quote that talks about that metric.
_CLAIM_QUOTE_KEYWORDS = {
    "revenue_growth_guidance_pct": ("revenue", "sales", "top line", "top-line"),
    "billings_growth_guidance_pct": ("billings",),
    "non_gaap_operating_margin_midpoint_pct": ("operating margin",),
}


def _quote_for_metric(metric_name: str, verified_quotes: List[str]) -> Optional[str]:
    keywords = _CLAIM_QUOTE_KEYWORDS.get(metric_name, ())
    for quote in verified_quotes:
        lowered = quote.lower()
        if any(k in lowered for k in keywords):
            return quote
    return None


def _is_safe(quote: str, flags: List[str]) -> bool:
    if scan_untrusted_text(quote, raise_on_critical=False).is_safe:
        return True
    if _INJECTION_FLAG not in flags:
        flags.append(_INJECTION_FLAG)
    return False


def _with_reference(quote: str, start: int, end: int, source: str, anchor: str) -> str:
    return f'"{quote}" (ref: {source}#{anchor}_{start}_{end}:{compute_quote_hash(quote)})'


def _named_in_the_note(candidates: Iterable[Any], body: str, source: str, flags: List[str]) -> List[str]:
    verified: List[str] = []
    for candidate in candidates:
        quote = str(candidate).strip()
        if not _is_safe(quote, flags):
            continue
        is_there, start, end = verify_quote_presence(quote, body)
        if is_there:
            verified.append(_with_reference(quote, start, end, source, "char"))
        else:
            flags.append("unverified_candidate_quote_dropped")
    return verified


def _marked_in_the_body(body: str, source: str, flags: List[str]) -> List[str]:
    verified: List[str] = []
    for match in re.finditer(r'>\s*["“](.+?)["”]', body):
        quote = match.group(1).strip()
        if len(quote) < SHORTEST_FROM_THE_BODY or not _is_safe(quote, flags):
            continue
        is_there, start, end = verify_quote_presence(quote, body)
        if is_there:
            verified.append(_with_reference(quote, start, end, source, "offset"))
            if len(verified) >= ENOUGH_FROM_THE_BODY:
                break
    return verified


def verified_quotes(candidates: Iterable[Any], body: str, source: str, flags: List[str]) -> List[str]:
    """Those that the note names, else those that its text sets apart as quotes."""
    return _named_in_the_note(candidates, body, source, flags) or _marked_in_the_body(body, source, flags)
