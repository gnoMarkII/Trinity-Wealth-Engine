"""LLM-backed adapter for extracting and resolving earnings promises."""
import json
import logging
import re
from typing import Any, Dict, List, Optional
import httpx

from core.equity_analytics.canary_guard import scan_untrusted_text
from core.financial_parsers import extract_json_block
from core.llm_factory import get_llm, detect_provider
from core.model_registry import get_model_name

log = logging.getLogger(__name__)


def _extract_json_block(text: Any) -> Optional[dict]:
    """Extract and parse first valid JSON object from LLM response."""
    if isinstance(text, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in text
        )
    return extract_json_block(text)


def _sanitize_transcript_for_llm(transcript_text: str) -> str:
    """Scan untrusted earnings call text before LLM synthesis and neutralize injection strings."""
    scan = scan_untrusted_text(transcript_text or "", raise_on_critical=False)
    safe_text = scan.sanitized_text
    if not scan.is_safe:
        rules = [v.get("rule", "UNKNOWN") for v in scan.violations]
        log.warning("Canary guard sanitized prompt injection patterns in transcript: %s", rules)
        for violation in scan.violations:
            matched = violation.get("matched_text")
            if matched:
                safe_text = safe_text.replace(matched, "[REDACTED_INJECTION]")
    return safe_text


class PromiseExtractorAdapter:
    """Implements PromiseExtractorPort using configured LLM with strict verbatim discipline."""

    def __init__(self, slot_key: str = "promise_extractor") -> None:
        self._slot_key = slot_key

    def _get_llm_client(self):
        model_name = get_model_name(self._slot_key)
        provider = detect_provider(model_name)
        return get_llm(provider=provider, model_name=model_name, task=self._slot_key).with_retry(
            retry_if_exception_type=(
                httpx.TimeoutException,
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                TimeoutError,
                ConnectionError,
            ),
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )

    def extract_commitments_from_transcript(
        self,
        company: str,
        ticker: str,
        fiscal_quarter: str,
        call_date: str,
        fy_end_month: str,
        open_promises: List[Dict[str, Any]],
        transcript_text: str,
    ) -> Dict[str, Any]:
        """Extract checkable promises, reiterations, and restatements from a single transcript."""
        open_context = ""
        if open_promises:
            open_context = "CURRENT OPEN PROMISES IN LEDGER (for reiterations/restatements matching):\n"
            for p in open_promises:
                tgt_desc = (
                    f"Point: {p.get('target_point')}" if p.get("target_point") is not None
                    else f"Range: {p.get('target_low')} - {p.get('target_high')}" if p.get("target_low") is not None
                    else p.get("target_kind") or ""
                )
                open_context += (
                    f"- ID: {p.get('id')}, Metric: {p.get('metric')}, "
                    f"Due: {p.get('due')}, Target: {tgt_desc}\n"
                )

        from core.prompt_harness import get_harness
        from core.security import redact_for_egress

        prompt = get_harness("promise_extractor").get_skill_text(
            "EXTRACT.md",
            company=company,
            ticker=ticker,
            fiscal_quarter=fiscal_quarter,
            call_date=call_date,
            fy_end_month=fy_end_month,
            open_context=open_context,
            transcript_text=_sanitize_transcript_for_llm(transcript_text)[:90000],
        )
        safe_prompt, _ = redact_for_egress(prompt)
        llm = self._get_llm_client()
        resp = llm.invoke(safe_prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        data = _extract_json_block(content)
        if not data or not isinstance(data, dict):
            log.warning("Promise extraction returned invalid JSON for %s %s", ticker, fiscal_quarter)
            return {"promises": [], "reiterations": [], "restatements": []}
        return data

    def resolve_promise(
        self,
        promise: Dict[str, Any],
        resolving_quarter: str,
        grace_quarter: Optional[str],
        transcript_text: str,
    ) -> Dict[str, Any]:
        """Check promise outcome against later transcript text."""
        target_desc = (
            f"Point: {promise.get('target_point')}" if promise.get("target_point") is not None
            else f"Range: {promise.get('target_low')} - {promise.get('target_high')}" if promise.get("target_low") is not None
            else promise.get("target_kind") or ""
        )
        from core.prompt_harness import get_harness
        from core.security import redact_for_egress

        prompt = get_harness("promise_extractor").get_skill_text(
            "RESOLVE.md",
            promise_id=promise.get("id") or "",
            speaker=promise.get("speaker") or "",
            made_in=promise.get("made_in") or "",
            quote=promise.get("quote") or "",
            metric=promise.get("metric") or "",
            target_desc=target_desc,
            unit=promise.get("unit") or "",
            due=promise.get("due") or "",
            basis=promise.get("basis") or "",
            resolving_quarter=resolving_quarter,
            grace_quarter=grace_quarter or "n/a",
            transcript_text=_sanitize_transcript_for_llm(transcript_text)[:90000],
        )
        safe_prompt, _ = redact_for_egress(prompt)
        llm = self._get_llm_client()
        resp = llm.invoke(safe_prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        data = _extract_json_block(content)
        if not data or not isinstance(data, dict):
            return {
                "status": "Unverifiable",
                "resolved_in": resolving_quarter,
                "evidence_quote": "",
                "notes": "LLM returned unparseable resolution",
                "notes_th": "ไม่สามารถแปลงผลลัพธ์การตรวจสอบได้",
            }
        return data
