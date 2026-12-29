"""Reads what a company does, has it told in Thai, and keeps the answers in files."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from core.equity_analytics.canary_guard import scan_untrusted_text
from core.equity_analytics.advantage import YearOfAccounts
from core.equity_analytics.income_flow import YearlyReport
from core.llm_factory import detect_provider, get_llm
from core.model_registry import get_model_name
from core.prompt_harness import get_harness
from core.security import redact_for_egress
from tools._atomic_io import _atomic_write_to

log = logging.getLogger(__name__)

LONGEST_BUSINESS = 3000  # characters
LONGEST_SUMMARY = 700
COUNTS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def business_of(profile: Mapping[str, Any], longest: int = LONGEST_BUSINESS) -> Tuple[str, str]:
    """Industry and what the company does, cut after a whole sentence."""
    text = " ".join(str(profile.get("longBusinessSummary") or "").split())
    if len(text) > longest:
        head = text[:longest]
        end = head.rfind(". ")
        text = head[: end + 1] if end > 0 else head
    industry = str(profile.get("industry") or "")
    return industry, text if scan_untrusted_text(text).is_safe else ""


def _numbers(text: str) -> set[str]:
    """Also those written as English words, such as four segments."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return {n.replace(",", "") for n in _NUMBER.findall(text)} | {str(i) for i, word in enumerate(COUNTS, 2) if word in words}


def checked_summary(answer: str, business: str) -> str:
    """The summary, or nothing when it is not Thai, too long, or holds a number the company did not write."""
    text = " ".join(answer.split())
    is_thai = len(re.findall(r"[\u0e00-\u0e7f]", text)) >= 20
    if not is_thai or len(text) > LONGEST_SUMMARY or _numbers(text) - _numbers(business) or not scan_untrusted_text(text).is_safe:
        return ""
    return text


def ask_in_thai(business: str) -> str:
    prompt, _ = redact_for_egress(get_harness("company_summary").get_skill_text("SKILL.md", business=business))
    model = get_model_name("company_summary")
    llm = get_llm(detect_provider(model), model, temperature=0.0)
    for _ in range(2):  # the wording differs from one answer to the next
        content = llm.invoke(prompt).content
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if summary := checked_summary(str(content), business):
            return summary
    log.info("[COMPANY PROFILE] | both summaries were refused")
    return ""


class CompanyProfileSource:
    def __init__(
        self,
        profile: Callable[[str], Mapping[str, Any]],
        reports: Callable[[Sequence[str]], Mapping[str, YearlyReport]],
        accounts: Callable[[str], Sequence[YearOfAccounts]],
        in_thai: Callable[[str], str] = ask_in_thai,
    ) -> None:
        self._profile = profile
        self._reports = reports
        self.accounts = accounts
        self.in_thai = in_thai

    def business(self, provider_symbol: str) -> Tuple[str, str]:
        return business_of(self._profile(provider_symbol))

    def report(self, symbol: str) -> YearlyReport:
        return self._reports([symbol])[symbol]


class FileCompanyProfileStore:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def load(self, symbol: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self._path(symbol).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            log.warning("[COMPANY PROFILE] | %s | kept profile is unreadable: %s", symbol, type(exc).__name__)
            return None

    def save(self, symbol: str, profile: Mapping[str, Any]) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        _atomic_write_to(self._path(symbol), json.dumps(profile, ensure_ascii=False, indent=1))

    def _path(self, symbol: str) -> Path:
        # Windows keeps some names, such as CON and PRN, for devices
        return self._folder / f"_{symbol}.json"
