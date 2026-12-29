"""Reads what a company does, has it told in Thai, and keeps the answers in files."""
from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from core.equity_analytics.canary_guard import scan_untrusted_text
from core.equity_analytics.advantage import YearOfAccounts
from core.equity_analytics.income_flow import YearlyReport
from core.llm_factory import detect_provider, get_llm
from core.model_registry import get_model_name
from core.prompt_harness import get_harness
from core.security import redact_for_egress
from tools._atomic_io import _atomic_write_to

log = logging.getLogger(__name__)
Opinion = Tuple[List[str], str]  # origins of an advantage, and the reason in Thai

LONGEST_BUSINESS = 3000  # characters
LONGEST_SUMMARY = 700
LONGEST_REASON = 450
ORIGINS = {"brand", "switching", "network", "cost", "licence"}  # of an advantage over competitors
MOST_ORIGINS = 2
VOTES = 5
LONGEST_ANSWER = 2000  # tokens; a model that repeats itself would go on for minutes
COUNTS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_ADVICE = re.compile("ควรซื้อ|ควรขาย|น่าซื้อ|น่าลงทุน|ราคาเป้าหมาย")
_BROKEN_WORD = re.compile("[\u0e00-\u0e7f][a-z]")  # half Thai and half English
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


def checked_summary(answer: str, business: str, longest: int = LONGEST_SUMMARY) -> str:
    """The summary, or nothing when it is not Thai, too long, or holds a number the company did not write."""
    text = " ".join(answer.split())
    is_thai = len(re.findall(r"[\u0e00-\u0e7f]", text)) >= 20
    if not is_thai or len(text) > longest or _numbers(text) - _numbers(business) or not scan_untrusted_text(text).is_safe:
        return ""
    return text


def checked_opinion(answer: str, business: str) -> Optional[Opinion]:
    """The opinion, or None when it is not of the form that was asked for. Without an origin there is no reason either:
    that the AI sees none does not prove that there is none."""
    first, _, rest = answer.strip().partition("\n")
    origins = list(dict.fromkeys(word.strip() for word in first.lower().split(",")))
    if origins == ["none"]:
        return [], ""
    reason = checked_summary(rest, business, LONGEST_REASON)
    if len(origins) > MOST_ORIGINS or not set(origins) <= ORIGINS or not reason or _ADVICE.search(reason) or _BROKEN_WORD.search(reason):
        return None
    return origins, reason


def _ask(skill: str, times: int, **data: str) -> Iterator[str]:
    """Answers of the model that has the name of the skill, all asked for at once when there are several."""
    prompt, _ = redact_for_egress(get_harness(skill).get_skill_text("SKILL.md", **data))
    model = get_model_name(skill)
    llm = get_llm(detect_provider(model), model, temperature=0.0, max_output_tokens=LONGEST_ANSWER, task=skill)
    for reply in llm.batch([prompt] * times):
        content = reply.content
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        yield str(content)


def ask_in_thai(business: str) -> str:
    for _ in range(2):  # the wording differs from one answer to the next
        for answer in _ask("company_summary", 1, business=business):
            if summary := checked_summary(answer, business):
                return summary
    log.info("[COMPANY PROFILE] | both summaries were refused")
    return ""


def ask_for_opinion(business: str) -> Opinion:
    """What most of several answers agree on, because one in three changes when the model is asked again. The model does
    not see the figures, or it would find an origin for every good one."""
    found = [o for answer in _ask("company_advantage", VOTES, business=business) if (o := checked_opinion(answer, business))]
    votes = Counter(origin for origins, _ in found for origin in origins)
    agreed = {origin for origin, count in votes.items() if count * 2 > VOTES}
    # The reason has to be about these and no others
    return next((o for o in found if agreed and set(o[0]) == agreed), ([], ""))


class CompanyProfileSource:
    def __init__(
        self,
        profile: Callable[[str], Mapping[str, Any]],
        reports: Callable[[Sequence[str]], Mapping[str, YearlyReport]],
        accounts: Callable[[str], Sequence[YearOfAccounts]],
        in_thai: Callable[[str], str] = ask_in_thai,
        opinion: Callable[[str], Opinion] = ask_for_opinion,
    ) -> None:
        self._profile = profile
        self._reports = reports
        self.accounts = accounts
        self.in_thai = in_thai
        self.opinion = opinion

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
