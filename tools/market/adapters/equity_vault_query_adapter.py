"""Driven adapter for the read-only Equity Vault query port.

This module is the only owner of the Vault/Markdown/sidecar representation
used by the Equity read models.  The application service and HTTP routers deal
only in plain mappings, so the storage format can change independently.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Optional

from application.equity.query_service import (
    EquityDataCorruptError,
    EquityNoteAccessError,
)
from core.nlp_utils import calculate_freshness
from schemas.macro_schemas import ThemeCategory
from schemas.micro_quant_schemas import MicroQuantOutput
from tools.archivist.parser import (
    extract_yaml_frontmatter_value,
    parse_company_news_items,
)
from core.portfolio.security_identity import bare_symbol, resolve_market, symbol_lookup_variants

log = logging.getLogger(__name__)

_EQUITY_MENTION_ALIASES: dict[str, tuple[str, ...]] = {
    "GOOGL": ("GOOG",),
    "GOOG": ("GOOGL",),
    "BRK.B": ("BRK-B", "BRK.A", "BRK-A"),
    "BRK-B": ("BRK.B", "BRK.A", "BRK-A"),
    "BRK.A": ("BRK-A", "BRK.B", "BRK-B"),
}
_AMBIGUOUS_UPPERCASE_WORDS: frozenset[str] = frozenset({
    "ALL", "AND", "ARE", "BIG", "BUT", "CAN", "CEO", "CFO", "COO", "CTO",
    "DAY", "ETF", "FED", "FOR", "GDP", "GET", "HAS", "HOW", "IPO", "KEY",
    "LOW", "MAY", "NET", "NEW", "NOT", "NOW", "ONE", "OUT", "OWN", "PER",
    "PUT", "ROI", "RUN", "SEC", "SEE", "SET", "THE", "TOP", "TWO", "USA",
    "USD", "USE", "WAY", "WHO", "WHY", "YES", "YOY", "QOQ",
})
_FRONTMATTER_CONTINUATION_KEY_RE = re.compile(
    r"(?im)^(?:extracted_tickers|mentioned_tickers|affected_tickers|last_updated|date|canonical_url|related_entities)\s*:"
)
_FM_LIST_KEY_NAMES = "extracted_tickers|mentioned_tickers|affected_tickers|tickers?"
_FM_SCALAR_KEY_NAMES = f"{_FM_LIST_KEY_NAMES}|ticker|symbol"
_ASSETS_SECTION_RE = re.compile(r"(?im)^##\s+หุ้นและสินทรัพย์\b([\s\S]*?)(?=^##\s+|\Z)")
_SUMMARY_SECTION_RE = re.compile(r"(?im)^##\s+ใจความสำคัญ\b([\s\S]*?)(?=^##\s+|\Z)")
_IMPACT_SCORE_RE = re.compile(
    r"\*\*Macro Impact:\*\*\s*(\d+(?:\.\d+)?)\s*/\s*10(?:\s*\|\s*\*\*Asset Impact:\*\*\s*(\d+(?:\.\d+)?)\s*/\s*10)?",
    re.IGNORECASE,
)


# The adapter is rebuilt per request, so both caches live at module level.
# Entries are keyed by (path, mtime_ns, size) and therefore expire on any write.
_FileSignature = tuple[str, int, int]
_SCAN_CACHE_FOLDERS = frozenset({"News", "YouTube_Summaries"})
_MAX_UNMATCHED_TICKERS = 64
_MAX_EVALUATED_AT_ENTRIES = 4096
_MAX_NEWS_MEDIA_TICKERS = 16
_cache_lock = threading.Lock()
_evaluated_at_cache: OrderedDict[_FileSignature, str] = OrderedDict()
_unmatched_notes_cache: OrderedDict[tuple[str, str, bool], set[_FileSignature]] = OrderedDict()
# Parsed news and videos of matching notes: (vault, ticker) -> path -> (signature, media).
_news_media_cache: OrderedDict[tuple[str, str], dict[str, tuple[_FileSignature, Optional[_NoteMedia]]]] = OrderedDict()
# Lower-case ASCII text of every note, shared by all tickers to rule notes out without reading them:
# folder -> path -> (signature, text).
_note_ascii_cache: OrderedDict[str, dict[str, tuple[_FileSignature, bytes]]] = OrderedDict()
_MAX_NOTE_ASCII_FOLDERS = 4
# Shares one signature tuple per file between all cached tickers.
_note_signatures: dict[str, _FileSignature] = {}


@dataclass(frozen=True)
class _NoteMedia:
    """News or video content parsed from one note, independent of the current time."""

    kind: str  # "article", "news_list" or "youtube"
    payload: dict[str, Any]
    last_updated: Optional[str] = None
    news_date: Optional[str] = None


def _file_signature(path: Path) -> _FileSignature:
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def _scan_signatures(root: Path) -> dict[str, _FileSignature]:
    """Collect signatures from directory entries, avoiding one stat call per note."""
    signatures: dict[str, _FileSignature] = {}
    pending = [str(root)]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    elif entry.name.lower().endswith(".md"):
                        try:
                            stat = entry.stat()
                        except OSError:
                            continue
                        signatures[entry.path] = (entry.path, stat.st_mtime_ns, stat.st_size)
        except OSError:
            continue
    return signatures


def _load_unmatched(key: tuple[str, str, bool]) -> set[_FileSignature]:
    with _cache_lock:
        known = _unmatched_notes_cache.get(key)
        if known is None:
            return set()
        _unmatched_notes_cache.move_to_end(key)
        return set(known)


def _remember_unmatched(key: tuple[str, str, bool], found: list[_FileSignature]) -> None:
    if not found:
        return
    with _cache_lock:
        known = _unmatched_notes_cache.setdefault(key, set())
        _unmatched_notes_cache.move_to_end(key)
        for signature in found:
            shared = _note_signatures.get(signature[0])
            if shared != signature:
                if shared is not None:
                    known.discard(shared)
                _note_signatures[signature[0]] = shared = signature
            known.add(shared)
        while len(_unmatched_notes_cache) > _MAX_UNMATCHED_TICKERS:
            _unmatched_notes_cache.popitem(last=False)


def _load_news_media(key: tuple[str, str]) -> dict[str, tuple[_FileSignature, Optional[_NoteMedia]]]:
    with _cache_lock:
        known = _news_media_cache.get(key)
        if known is None:
            return {}
        _news_media_cache.move_to_end(key)
        return known


def _remember_news_media(
    key: tuple[str, str], entries: dict[str, tuple[_FileSignature, Optional[_NoteMedia]]]
) -> None:
    """Replace the whole mapping, so readers of the previous one are never affected."""
    with _cache_lock:
        _news_media_cache[key] = entries
        _news_media_cache.move_to_end(key)
        while len(_news_media_cache) > _MAX_NEWS_MEDIA_TICKERS:
            _news_media_cache.popitem(last=False)


def _load_note_ascii(folder: str) -> dict[str, tuple[_FileSignature, bytes]]:
    with _cache_lock:
        return dict(_note_ascii_cache.get(folder, {}))


def _remember_note_ascii(folder: str, entries: dict[str, tuple[_FileSignature, bytes]]) -> None:
    with _cache_lock:
        _note_ascii_cache[folder] = entries
        _note_ascii_cache.move_to_end(folder)
        while len(_note_ascii_cache) > _MAX_NOTE_ASCII_FOLDERS:
            _note_ascii_cache.popitem(last=False)


def _copy_item(item: dict[str, Any]) -> dict[str, Any]:
    return {key: list(value) if isinstance(value, list) else value for key, value in item.items()}


@dataclass(frozen=True)
class _TickerMatchSpec:
    """Compiled matchers and variants for one canonical equity ticker."""

    clean: str
    bare: str
    variants: tuple[str, ...]
    mention_variants: tuple[str, ...]
    filename_re: re.Pattern[str]
    tag_re: re.Pattern[str]
    wikilink_re: re.Pattern[str]
    fm_inline_re: re.Pattern[str]
    fm_list_key_re: re.Pattern[str]
    yaml_list_item_re: re.Pattern[str]
    related_security_re: re.Pattern[str]
    exchange_token_re: re.Pattern[str]
    emphasis_token_re: Optional[re.Pattern[str]]
    assets_emphasis_re: re.Pattern[str]


def _build_ticker_match_spec(clean_ticker: str) -> _TickerMatchSpec:
    """Compile folder variants and content matchers for a validated ticker."""
    bare = bare_symbol(clean_ticker)
    variants = tuple(symbol_lookup_variants(clean_ticker))
    mention_variants = tuple(
        dict.fromkeys(
            list(variants)
            + list(_EQUITY_MENTION_ALIASES.get(clean_ticker, ()))
            + list(_EQUITY_MENTION_ALIASES.get(bare, ()))
        )
    )
    strict_escaped = "|".join(re.escape(v) for v in variants)
    mention_escaped = "|".join(re.escape(v) for v in mention_variants)
    unambiguous = [v for v in mention_variants if len(v) >= 2 and v.upper() not in _AMBIGUOUS_UPPERCASE_WORDS]
    emphasis_token_re: Optional[re.Pattern[str]] = None
    if unambiguous:
        upper_escaped = "|".join(re.escape(v.upper()) for v in unambiguous)
        emphasis_token_re = re.compile(
            rf"(?:(?<!\*)\*\*(?:{upper_escaped})\*\*(?!\*)|`(?:{upper_escaped})`|\(\s*(?:{upper_escaped})\s*\))"
        )
    upper_mention_escaped = "|".join(re.escape(v.upper()) for v in mention_variants)
    return _TickerMatchSpec(
        clean=clean_ticker,
        bare=bare,
        variants=variants,
        mention_variants=mention_variants,
        filename_re=re.compile(rf"(?<![A-Za-z0-9])(?:{strict_escaped})(?![A-Za-z0-9])", re.IGNORECASE),
        tag_re=re.compile(rf"(?i)(?<![A-Za-z0-9_])#(?:{mention_escaped})\b"),
        wikilink_re=re.compile(rf"(?i)\[\[(?:[^\]]+/)?(?:{mention_escaped})(?:[|#][^\]]*)?\]\]"),
        fm_inline_re=re.compile(
            rf"(?im)^\s*(?:{_FM_SCALAR_KEY_NAMES}):\s*(?:\[[^\]]*\b(?:{mention_escaped})\b|\S*\b(?:{mention_escaped})\b)"
        ),
        fm_list_key_re=re.compile(rf"(?im)^\s*(?:{_FM_LIST_KEY_NAMES}):\s*$"),
        yaml_list_item_re=re.compile(rf"(?im)^\s*-\s*['\"]?(?:{mention_escaped})['\"]?\s*$"),
        related_security_re=re.compile(
            rf"(?is)entity_type:\s*security\s*\r?\n\s*key:\s*['\"]?(?:{mention_escaped})['\"]?(?:\s|$)"
        ),
        exchange_token_re=re.compile(
            rf"\(\s*(?:NASDAQ|NYSE|AMEX|CBOE|SET|BKK|OTC)\s*:\s*(?:{upper_mention_escaped})\s*\)"
        ),
        emphasis_token_re=emphasis_token_re,
        assets_emphasis_re=re.compile(
            rf"(?:(?<!\*)\*\*(?:{upper_mention_escaped})\*\*(?!\*)|`(?:{upper_mention_escaped})`|\b(?:{upper_mention_escaped})\b)"
        ),
    )


def _split_frontmatter_header_and_body(content: str) -> tuple[str, str]:
    """Split frontmatter metadata and body, preserving two-fence migrated headers."""
    stripped = content.lstrip("\ufeff")
    if not (stripped.startswith("---\n") or stripped.startswith("---\r\n")):
        return "", stripped.strip()
    head = stripped[:8192]
    fences = [m for m in re.finditer(r"(?m)^---\s*$", head) if m.start() > 0]
    if not fences:
        return "", stripped.strip()
    end_fence = fences[0]
    if len(fences) > 1:
        gap = head[fences[0].end():fences[1].start()]
        if not re.search(r"(?m)^\s*(?:#|>)", gap) and _FRONTMATTER_CONTINUATION_KEY_RE.search(gap):
            end_fence = fences[1]
    return stripped[3:end_fence.start()], stripped[end_fence.end():].strip()


def _extract_yaml_field(fm_block: str, *keys: str) -> Optional[str]:
    """Extract the first non-empty scalar field value matching keys in priority order."""
    if not fm_block:
        return None
    for key in keys:
        pattern = rf"(?im)^\s*{re.escape(key)}\s*:\s*(?:[\"'](?P<qval>[^\"'\r\n]+)[\"']|(?P<uval>[^\r\n#]+))"
        match = re.search(pattern, fm_block)
        if not match:
            continue
        raw = match.group("qval") if match.group("qval") is not None else match.group("uval")
        val = (raw or "").strip()
        if val and val.lower() not in {"null", "none", "n/a", "ไม่ยืนยัน"}:
            return val
    return None


def _extract_yaml_list(fm_block: str, *keys: str) -> list[str]:
    """Extract list items from inline `[A, B]` or multiline `- ITEM` YAML fields."""
    if not fm_block:
        return []
    values: list[str] = []
    seen: set[str] = set()
    lines = fm_block.splitlines()
    for key in keys:
        key_re = re.compile(rf"^\s*{re.escape(key)}\s*:\s*(.*)$", re.IGNORECASE)
        for idx, line in enumerate(lines):
            m = key_re.match(line)
            if not m:
                continue
            rest = m.group(1).strip()
            if rest.startswith("[") and rest.endswith("]"):
                for token in rest[1:-1].split(","):
                    cleaned = token.strip().strip("'\"")
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        values.append(cleaned)
                continue
            if rest and not rest.startswith("#"):
                cleaned = rest.strip().strip("'\"")
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    values.append(cleaned)
                continue
            for sub in lines[idx + 1:]:
                if not sub.strip():
                    continue
                if re.match(r"^\s*-\s+(.+)$", sub):
                    cleaned = sub.split("-", 1)[1].strip().strip("'\"")
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        values.append(cleaned)
                else:
                    break
    return values


def _parse_published(published: Any) -> Optional[datetime]:
    """Parse an ISO timestamp or date as UTC, or return None."""
    if not published:
        return None
    try:
        parsed = datetime.fromisoformat(str(published).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _newest_first_key(item: dict[str, Any]) -> datetime:
    """Sort key for ``reverse=True``: undated items go last."""
    return _parse_published(item.get("published_at")) or datetime.min.replace(tzinfo=timezone.utc)


def _newer_stamp(current: Optional[str], candidate: Any) -> Optional[str]:
    """Return the later of two date strings, keeping ``current`` when they cannot be compared."""
    if not candidate:
        return current
    if not current:
        return str(candidate)
    current_dt, candidate_dt = _parse_published(current), _parse_published(candidate)
    if candidate_dt is not None and (current_dt is None or candidate_dt > current_dt):
        return str(candidate)
    return current


def _compute_age_freshness(
    published: Any, item: dict[str, Any], now_utc: datetime
) -> tuple[int, str, bool]:
    """Compute (age_hours, freshness_reason, is_stale) from ISO/date timestamps."""
    published_dt = _parse_published(published)
    if published_dt is not None:
        age_hours = max(0, int((now_utc - published_dt).total_seconds() / 3600))
        _, freshness_reason = calculate_freshness(age_hours, ThemeCategory.RISK_SENTIMENT)
        return age_hours, freshness_reason, age_hours > 48
    age_hours = int(item.get("age_hours", 9999))
    freshness_reason = str(item.get("freshness_reason", "Unknown age"))
    return age_hours, freshness_reason, bool(item.get("is_stale", True))


def _extract_summary_bullets(body_text: str, *, limit: int = 8) -> list[str]:
    """Extract key summary bullets or concise prose lines from markdown body."""
    sec_m = _SUMMARY_SECTION_RE.search(body_text)
    target = sec_m.group(1) if sec_m else body_text
    bullets: list[str] = []
    for raw_line in target.splitlines():
        ln = raw_line.strip()
        if not ln or ln.startswith(("---", "<iframe", "![", "[Open source", "> แหล่งที่มา:", "#")):
            continue
        if re.match(r"^[-*]\s+", ln):
            cleaned = re.sub(r"^[-*]\s+", "", ln).replace("**", "").strip()
            if cleaned:
                bullets.append(cleaned)
        elif not sec_m and not ln.startswith(">"):
            cleaned = ln.replace("**", "").strip()
            if cleaned:
                bullets.append(cleaned)
        if len(bullets) >= limit:
            break
    return bullets


def _parse_article_md_news_item(
    path: Path, fm_block: str, body_text: str, now_utc: datetime
) -> Optional[dict[str, Any]]:
    """Parse an individual Vault News markdown article into a news item dict."""
    entity_type = (_extract_yaml_field(fm_block, "entity_type") or "").lower()
    if entity_type == "youtube_summary":
        return None
    title = _extract_yaml_field(fm_block, "title")
    if not title:
        h1 = re.search(r"(?m)^#\s+(.+)$", body_text)
        if h1:
            title = h1.group(1).strip()
        else:
            title = re.sub(r"^20\d{2}-\d{2}-\d{2}[_\s-]+", "", path.stem).strip() or path.stem
    if not title:
        return None

    source = _extract_yaml_field(fm_block, "publisher", "canonical_publisher", "source") or "News Vault"
    link = _extract_yaml_field(fm_block, "source_url", "canonical_url", "url", "link") or ""
    if not link:
        m_link = re.search(r">\s*แหล่งที่มา:\s*(https?://\S+)", body_text)
        if m_link:
            link = m_link.group(1).strip()

    published_at = _extract_yaml_field(fm_block, "last_updated", "published_at", "date")
    if not published_at:
        m_date = re.search(r"20\d{2}-\d{2}-\d{2}", path.name)
        if m_date:
            published_at = m_date.group(0)

    summary_bullets = _extract_summary_bullets(body_text, limit=5)
    summary = " | ".join(summary_bullets)[:600] if summary_bullets else ""
    if not summary and not link:
        return None

    macro_score = None
    asset_score = None
    m_imp = _IMPACT_SCORE_RE.search(body_text)
    if m_imp:
        macro_score = float(m_imp.group(1))
        asset_score = float(m_imp.group(2)) if m_imp.group(2) else None

    affected = _extract_yaml_list(
        fm_block, "extracted_tickers", "affected_tickers", "mentioned_tickers", "tickers"
    )
    age_hours, freshness_reason, is_stale = _compute_age_freshness(
        published_at, {"age_hours": 9999, "is_stale": True}, now_utc
    )
    return {
        "title": title,
        "source": source,
        "link": link,
        "published_at": published_at,
        "age_hours": age_hours,
        "freshness_reason": freshness_reason,
        "is_stale": is_stale,
        "sources_count": 1,
        "summary": summary or title,
        "what_happened": summary or None,
        "why_it_matters": None,
        "thesis_signal": None,
        "impact_type": None,
        "macro_impact_score": macro_score,
        "asset_impact_score": asset_score,
        "portfolio_impact_note": None,
        "youtube_corroboration": None,
        "affected_tickers": affected or None,
    }


def _parse_youtube_md_mention(
    path: Path, fm_block: str, body_text: str
) -> Optional[dict[str, Any]]:
    """Parse a Vault YouTube_Summaries markdown note into a youtube_mention dict."""
    title = _extract_yaml_field(fm_block, "title", "original_title")
    if not title:
        h1 = re.search(r"(?m)^#\s+(.+)$", body_text)
        title = h1.group(1).strip() if h1 else path.stem
    link = _extract_yaml_field(fm_block, "source_url", "url", "link") or ""
    vid = _extract_yaml_field(fm_block, "video_id") or ""
    if not vid and link:
        m_vid = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{6,})", link)
        if m_vid:
            vid = m_vid.group(1)
    if not link and vid:
        link = f"https://www.youtube.com/watch?v={vid}"
    channel = _extract_yaml_field(fm_block, "channel")
    if not channel:
        m_ch = re.search(r"ช่อง:\s*([^|\r\n]+)", body_text)
        channel = m_ch.group(1).strip() if m_ch else "YouTube"
    published_at = _extract_yaml_field(fm_block, "published_at", "date", "ingested_at")
    if not published_at:
        m_date = re.search(r"20\d{2}-\d{2}-\d{2}", path.name)
        published_at = m_date.group(0) if m_date else None

    mentioned = _extract_yaml_list(fm_block, "extracted_tickers", "mentioned_tickers", "tickers")
    assets_m = _ASSETS_SECTION_RE.search(body_text)
    if assets_m:
        seen_t = set(mentioned)
        for tok in re.findall(r"\*\*([A-Z][A-Z0-9.\-]{0,9})\*\*", assets_m.group(1)):
            if tok not in seen_t and tok not in _AMBIGUOUS_UPPERCASE_WORDS:
                seen_t.add(tok)
                mentioned.append(tok)

    takeaways = _extract_summary_bullets(body_text, limit=8)
    return {
        "video_id": vid,
        "title": title,
        "thai_title": title,
        "channel": channel,
        "link": link,
        "published_at": published_at,
        "key_takeaways": takeaways,
        "alignment_with_news": None,
        "alignment_note": None,
        "mentioned_tickers": mentioned,
    }


def _strip_comments(body_text: str) -> str:
    return re.sub(r"<!--[\s\S]*?-->", " ", body_text).strip()


def _extract_note_media(
    folder_name: str, path: Path, content: str, fm_block: str, clean_body: str, now_utc: datetime
) -> Optional[_NoteMedia]:
    """Parse the news items or video mention held by one matching note."""
    if folder_name == "YouTube_Summaries":
        video = _parse_youtube_md_mention(path, fm_block, clean_body)
        return _NoteMedia("youtube", video) if video is not None else None
    if "สรุปย่อ:" in content or re.search(r"(?m)^\s*\d+\.\s+\*\*", clean_body):
        candidate = parse_company_news_items(content)
        if isinstance(candidate, dict) and candidate.get("items"):
            return _NoteMedia("news_list", candidate)
    article = _parse_article_md_news_item(path, fm_block, clean_body, now_utc)
    if article is None:
        return None
    return _NoteMedia(
        "article",
        article,
        last_updated=_extract_yaml_field(fm_block, "last_updated", "date"),
        news_date=_extract_yaml_field(fm_block, "date"),
    )


def _could_match_note(
    spec: _TickerMatchSpec, folder_name: str, filename: str, content: str, *, include_extended: bool
) -> bool:
    """Cheaply rule out notes that cannot satisfy any rule in ``_match_note_content``."""
    if "Earnings_Calls" in folder_name:
        return True
    if include_extended and (
        folder_name.startswith(("Stocks/", "20_Stocks/")) or spec.filename_re.search(filename)
    ):
        return True
    folded = content.casefold()
    return any(variant.casefold() in folded for variant in spec.mention_variants)


def _match_note_content(
    spec: _TickerMatchSpec,
    folder_name: str,
    filename: str,
    content: str,
    fm_block: str,
    body_text: str,
    *,
    include_extended: bool,
) -> Optional[str]:
    """Classify how a markdown note matches the target ticker, or None if unmatched."""
    if "Earnings_Calls" in folder_name:
        return "earnings_call"
    if spec.tag_re.search(content):
        return "tag"
    if spec.wikilink_re.search(content):
        return "wikilink"
    header_probe = fm_block or content[:4096]
    if (
        spec.fm_inline_re.search(header_probe)
        or (spec.fm_list_key_re.search(header_probe) and spec.yaml_list_item_re.search(header_probe))
        or spec.related_security_re.search(header_probe)
    ):
        return "frontmatter"
    if spec.exchange_token_re.search(body_text):
        return "mention"
    assets_m = _ASSETS_SECTION_RE.search(body_text)
    if assets_m and spec.assets_emphasis_re.search(assets_m.group(1)):
        return "mention"
    if spec.emphasis_token_re and spec.emphasis_token_re.search(body_text):
        return "mention"
    if include_extended and (
        folder_name.startswith("Stocks/")
        or folder_name.startswith("20_Stocks/")
        or spec.filename_re.search(filename)
    ):
        return "ticker_path"
    return None

try:
    from tools.archivist import core as _archivist_core

    _INITIAL_ARCHIVIST_VAULT = Path(_archivist_core.VAULT_PATH).resolve()
except Exception:  # pragma: no cover - import failure is handled on access
    _INITIAL_ARCHIVIST_VAULT = None


class EquityVaultQueryAdapter:
    """Read Equity sidecars and notes from the configured Vault."""

    def __init__(self, vault_path: Optional[Path] = None, *, v2_only: bool = False) -> None:
        self._vault_path = vault_path
        self._v2_only = v2_only

    @property
    def vault_path(self) -> Path:
        if self._vault_path is not None:
            return Path(self._vault_path).resolve()
        # Kept inside the driven adapter for compatibility with callers that
        # patch the archivist configuration at runtime.
        from tools.archivist import core as archivist_core

        patched_core_path = Path(archivist_core.VAULT_PATH).resolve()
        if _INITIAL_ARCHIVIST_VAULT is None or patched_core_path != _INITIAL_ARCHIVIST_VAULT:
            return patched_core_path
        configured = os.getenv("OBSIDIAN_VAULT_PATH")
        return Path(configured).resolve() if configured else patched_core_path

    @staticmethod
    def _validate_ticker(ticker: str) -> str:
        clean = ticker.strip().upper()
        if not clean or len(clean) > 20 or not re.match(r"^[A-Z0-9.\-_]+$", clean):
            raise ValueError("Invalid ticker format")
        if ".." in clean or "/" in clean or "\\" in clean:
            raise ValueError("Path traversal not allowed")
        return clean

    @staticmethod
    def _validate_model(data: dict[str, Any], expected_ticker: str) -> Optional[MicroQuantOutput]:
        try:
            model = MicroQuantOutput.model_validate(data)
            datetime.strptime(model.analysis_date, "%Y-%m-%d")
            datetime.fromisoformat(model.quant_signals.evaluated_at.replace("Z", "+00:00"))
            datetime.fromisoformat(model.sentiment_context.evaluated_at.replace("Z", "+00:00"))
            if expected_ticker.upper() != model.ticker.upper():
                return None
            if model.ticker.upper() != model.quant_signals.ticker.upper():
                return None
            return model
        except Exception:
            return None

    @staticmethod
    def _date_key(path: Path) -> tuple[str, bool, str]:
        m = re.search(r"20\d{2}-\d{2}-\d{2}", path.stem)
        date_str = m.group(0) if m else ""
        eval_time = ""
        try:
            signature = _file_signature(path)
            with _cache_lock:
                cached = _evaluated_at_cache.get(signature)
            if cached is not None:
                eval_time = cached
            else:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                evaluated_at = payload.get("quant_signals", {}).get("evaluated_at", "")
                if evaluated_at:
                    eval_time = str(evaluated_at)
                with _cache_lock:
                    _evaluated_at_cache[signature] = eval_time
                    while len(_evaluated_at_cache) > _MAX_EVALUATED_AT_ENTRIES:
                        _evaluated_at_cache.popitem(last=False)
        except Exception:
            pass
        effective_date = eval_time or date_str
        if not effective_date:
            effective_date = path.stem.split(" ")[-1]
        is_clean = not bool(re.search(r"_[a-f0-9]{6}\.json$", path.name))
        return effective_date, is_clean, path.name

    def _sidecar_files(self, ticker: Optional[str] = None) -> list[Path]:
        all_files: list[Path] = []

        # 1. Fast indexed path via SQLite catalog
        try:
            from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter
            from tools.archivist.catalog_runtime import resolve_catalog_path
            cat_db = resolve_catalog_path(self.vault_path, require_exists=True)
            if cat_db.exists():
                cat = SqliteNoteCatalogAdapter(db_path=cat_db, vault_root=self.vault_path, read_only=True)
                rel_paths = cat.get_sidecars(ticker)
                for rp in rel_paths:
                    p = self.vault_path / rp
                    if p.exists() and p.is_file():
                        all_files.append(p)
        except Exception:
            all_files.clear()

        # 2. Merge disk discovery even when the catalog is only partially indexed.
        if ticker:
            # V2 path: Stocks/{ticker}/Analysis/*.json
            all_files.extend(self.vault_path.glob(f"30_Knowledge_Base/Stocks/{ticker}/Analysis/**/* Equity Analysis *.json"))
            if not self._v2_only:
                all_files.extend(self.vault_path.glob(f"30_Knowledge_Base/Stocks/{ticker}/{ticker} Equity Analysis *.json"))
            # System sidecar path (.system/sidecars/{ticker}/)
            all_files.extend(self.vault_path.glob(f".system/sidecars/{ticker}/**/* Equity Analysis *.json"))
        else:
            # V2 path: Stocks/*/Analysis/*.json
            all_files.extend(self.vault_path.glob("30_Knowledge_Base/Stocks/*/Analysis/**/* Equity Analysis *.json"))
            if not self._v2_only:
                all_files.extend(self.vault_path.glob("30_Knowledge_Base/Stocks/*/* Equity Analysis *.json"))
            # System sidecar path
            all_files.extend(self.vault_path.glob(".system/sidecars/*/**/* Equity Analysis *.json"))

        # Catalog + disk can list the same pointer twice. Deduplicate first,
        # then omit latest pointers only if a dated report for that ticker exists.
        unique: dict[Path, Path] = {}
        for path in all_files:
            if self._v2_only:
                try:
                    parts = path.resolve().relative_to(self.vault_path).parts
                except ValueError:
                    continue
                canonical = (len(parts) >= 5 and parts[:2] == ("30_Knowledge_Base", "Stocks") and parts[3] == "Analysis")
                system_sidecar = len(parts) >= 4 and parts[:2] == (".system", "sidecars")
                if not (canonical or system_sidecar):
                    continue
            if path.is_file() and not any(part in {"Revisions", ".trash"} for part in path.parts):
                unique.setdefault(path.resolve(), path)
        dated_tickers = {
            path.name.split(" Equity Analysis ", 1)[0].upper()
            for path in unique.values() if re.search(r"20\d{2}-\d{2}-\d{2}", path.name)
        }
        return [path for path in unique.values() if not (
            path.name.endswith("latest.json")
            and path.name.split(" Equity Analysis ", 1)[0].upper() in dated_tickers
        )]

    def _latest_sidecar(
        self, files: list[Path], expected_ticker: str, *, strict: bool
    ) -> Optional[tuple[MicroQuantOutput, Path]]:
        if not files:
            return None
        sorted_files = sorted(files, key=self._date_key, reverse=True)
        if strict:
            latest_file = sorted_files[0]
            try:
                with latest_file.open("r", encoding="utf-8") as handle:
                    model = self._validate_model(json.load(handle), expected_ticker)
            except Exception as exc:
                raise EquityDataCorruptError(str(latest_file)) from exc
            if model is None:
                raise EquityDataCorruptError(str(latest_file))
            return model, latest_file

        for path in sorted_files:
            try:
                with path.open("r", encoding="utf-8") as handle:
                    model = self._validate_model(json.load(handle), expected_ticker)
                if model is not None:
                    return model, path
            except Exception:
                log.warning("Skipping malformed Equity sidecar: %s", path)

        return None

    @staticmethod
    def _model_detail(model: MicroQuantOutput, sidecar: Path, vault_path: Path) -> dict[str, Any]:
        relative = str(sidecar.relative_to(vault_path)).replace("\\", "/")
        quant = model.quant_signals.model_dump()
        sentiment = model.sentiment_context.model_dump()
        for additive_key in (
            "piotroski_breakdown",
            "reverse_dcf_result",
            "tactical_setup",
            "insider_conviction",
            "earnings_guidance_context",
            "deterministic_scorecard",
            "thesis_falsifiers",
            "evidence_snapshot",
        ):
            top_val = getattr(model, additive_key, None)
            if top_val is not None and quant.get(additive_key) in (None, [], {}):
                if hasattr(top_val, "model_dump"):
                    quant[additive_key] = top_val.model_dump()
                elif isinstance(top_val, list):
                    quant[additive_key] = [
                        x.model_dump() if hasattr(x, "model_dump") else x for x in top_val
                    ]
                else:
                    quant[additive_key] = top_val

        # Check if companion markdown report actually exists on disk
        companion_md = sidecar.with_suffix(".md")
        if not companion_md.exists():
            clean_name = re.sub(r"_[a-f0-9]{6}\.md$", ".md", companion_md.name)
            candidate = companion_md.parent / clean_name
            if candidate.exists():
                companion_md = candidate
            elif ".system" in sidecar.parts:
                kb_candidate = vault_path / "30_Knowledge_Base" / "Stocks" / model.ticker / "Analysis" / clean_name
                if kb_candidate.exists():
                    companion_md = kb_candidate

        source_file_rel = str(companion_md.relative_to(vault_path)).replace("\\", "/") if companion_md.exists() else None

        return {
            "ticker": model.ticker,
            "market": model.market,
            "company_name": model.quant_signals.company_name,
            "analysis_date": model.analysis_date,
            "evaluated_at": model.quant_signals.evaluated_at,
            "market_sentiment": model.sentiment_context.market_sentiment,
            "composite_score": model.quant_signals.composite_score,
            "action_stance": (
                (quant.get("deterministic_scorecard") or {}).get("action_stance")
                if isinstance(quant.get("deterministic_scorecard"), dict)
                else None
            ),
            "data_quality_flags": getattr(model.quant_signals, "data_quality_flags", []),
            "source_file": source_file_rel,
            "sidecar_file": relative,
            "quant_signals": quant,
            "sentiment_context": sentiment,
            "narrative_analysis": model.narrative_analysis,
            "base_case_summary": model.base_case_summary,
            "generated_by": model.generated_by,
            "portfolio_context": model.portfolio_context.model_dump() if getattr(model, "portfolio_context", None) else None,
            "thesis_delta": model.thesis_delta.model_dump() if getattr(model, "thesis_delta", None) else None,
        }

    def list_latest(self) -> list[dict[str, Any]]:
        grouped: dict[str, list[Path]] = {}
        for path in self._sidecar_files():
            # In V2, parent may be 'Analysis', so ticker is parent.parent.name
            if path.parent.name.lower() == "analysis":
                ticker_candidate = path.parent.parent.name.upper()
            else:
                ticker_candidate = path.parent.name.upper()
            grouped.setdefault(ticker_candidate, []).append(path)

        result: list[dict[str, Any]] = []
        for ticker, paths in grouped.items():
            latest = self._latest_sidecar(paths, ticker, strict=False)
            if latest:
                result.append(self._model_detail(latest[0], latest[1], self.vault_path))
        result.sort(key=lambda item: (item["evaluated_at"], item["ticker"]), reverse=True)
        return result

    def get_detail(self, ticker: str) -> Optional[dict[str, Any]]:
        clean = self._validate_ticker(ticker)
        files = self._sidecar_files(clean)
        if not files:
            return None
        latest = self._latest_sidecar(files, clean, strict=True)
        if latest is None:
            return None
        return self._model_detail(latest[0], latest[1], self.vault_path)

    @staticmethod
    def _extract_yt_dict(y: dict[str, Any]) -> dict[str, Any]:
        yt_title = y.get("thai_title") or y.get("title", "")
        vid = y.get("video_id", "")
        return {
            "video_id": vid,
            "title": yt_title,
            "thai_title": yt_title,
            "channel": y.get("channel", "YouTube"),
            "link": y.get("link") or (f"https://www.youtube.com/watch?v={vid}" if vid else ""),
            "published_at": y.get("published_at"),
            "key_takeaways": y.get("key_takeaways", []),
            "alignment_with_news": y.get("alignment_with_news"),
            "alignment_note": y.get("alignment_note"),
            "mentioned_tickers": y.get("mentioned_tickers") or y.get("tickers") or [],
        }

    @staticmethod
    def _extract_digest_news_item(n: dict[str, Any]) -> dict[str, Any]:
        if isinstance(n.get("links"), list) and n["links"]:
            link_val = n["links"][0]
        else:
            link_val = n.get("link") or n.get("url") or ""
        return {
            "title": n.get("thai_headline") or n.get("headline") or n.get("title", ""),
            "source": n.get("source") or "Daily Digest",
            "link": link_val,
            "published_at": n.get("published_at"),
            "age_hours": n.get("age_hours", 0),
            "freshness_reason": n.get("freshness_label", "Fresh"),
            "is_stale": n.get("is_stale", False),
            "sources_count": n.get("sources_count", 1),
            "summary": n.get("what_happened") or n.get("summary", ""),
            "what_happened": n.get("what_happened"),
            "why_it_matters": n.get("why_it_matters"),
            "thesis_signal": n.get("thesis_signal"),
            "impact_type": n.get("impact_type"),
            "macro_impact_score": n.get("macro_impact_score"),
            "asset_impact_score": n.get("asset_impact_score"),
            "portfolio_impact_note": n.get("portfolio_impact_note"),
            "youtube_corroboration": n.get("youtube_corroboration"),
            "affected_tickers": n.get("affected_tickers") or n.get("tickers"),
        }

    def _read_digest_store_news(self, spec: _TickerMatchSpec) -> Optional[dict[str, Any]]:
        candidate_stores: list[Path] = []
        env_digest = os.getenv("DIGEST_STORE_PATH")
        if env_digest:
            candidate_stores.append(Path(env_digest))
        else:
            candidate_stores.append(self.vault_path / "digest_store.json")
        try:
            from tools.macro.digest_store import (
                get_ticker_intelligence,
                load_digest_store,
                resolve_digest_store_path,
            )

            candidate_stores.append(Path(resolve_digest_store_path()))
        except Exception:
            get_ticker_intelligence = None  # type: ignore[assignment]
            load_digest_store = None  # type: ignore[assignment]

        seen_store_paths: set[Path] = set()
        resolved_stores: list[Path] = []
        for sp in candidate_stores:
            rsp = sp.resolve()
            if rsp not in seen_store_paths and rsp.is_file():
                seen_store_paths.add(rsp)
                resolved_stores.append(rsp)

        digest_result: Optional[dict[str, Any]] = None
        default_market = resolve_market(spec.clean) or "US"
        mention_bares = {bare_symbol(v) for v in spec.mention_variants}
        escaped_mentions = "|".join(re.escape(v) for v in spec.mention_variants)
        mention_regex = re.compile(rf"(?<![A-Za-z0-9])(?:{escaped_mentions})(?![A-Za-z0-9])", re.IGNORECASE)

        try:
            if get_ticker_intelligence is not None:
                store_targets: list[Optional[str]] = [str(sp) for sp in resolved_stores] or [None]
                intel_news: list[dict[str, Any]] = []
                intel_yt: list[dict[str, Any]] = []
                last_upd: Optional[str] = None
                for sp_arg in store_targets:
                    for query_var in dict.fromkeys([spec.clean] + list(spec.mention_variants)):
                        intel = get_ticker_intelligence(query_var, store_path=sp_arg)
                        intel_news.extend(intel.get("news_items") or [])
                        intel_yt.extend(intel.get("youtube_mentions") or [])
                        if not last_upd and intel.get("last_updated"):
                            last_upd = intel.get("last_updated")
                if intel_news or intel_yt:
                    digest_result = {
                        "ticker": spec.clean,
                        "market": default_market,
                        "last_updated": last_upd or datetime.now(timezone.utc).isoformat(),
                        "news_date": datetime.now().strftime("%Y-%m-%d"),
                        "items": [self._extract_digest_news_item(n) for n in intel_news if isinstance(n, dict)],
                        "youtube_mentions": [self._extract_yt_dict(y) for y in intel_yt if isinstance(y, dict)],
                    }
        except Exception as exc:
            log.warning("Could not load ticker intelligence from digest store: %s", exc)

        try:
            if load_digest_store is not None:
                for store_path in resolved_stores:
                    raw_store = load_digest_store(str(store_path))
                    if not isinstance(raw_store, dict):
                        continue
                    extra_items: list[dict[str, Any]] = []
                    extra_yt: list[dict[str, Any]] = []
                    hist_containers: list[Any] = [
                        raw_store.get("latest_daily"),
                        raw_store.get("latest_weekly"),
                    ]
                    for hist_key in ("daily_history", "weekly_history"):
                        hist_val = raw_store.get(hist_key)
                        if isinstance(hist_val, dict):
                            hist_containers.extend(hist_val.values())
                        elif isinstance(hist_val, (list, tuple)):
                            hist_containers.extend(hist_val)
                    for rec in hist_containers:
                        if not isinstance(rec, dict):
                            continue
                        for n in rec.get("items") or rec.get("news_items") or rec.get("curated_news") or []:
                            if not isinstance(n, dict):
                                continue
                            raw_tks = (n.get("tickers") or []) + (n.get("affected_tickers") or [])
                            n_tickers = {bare_symbol(str(t)) for t in raw_tks if t}
                            blob = (
                                f"{n.get('title', '')} {n.get('headline', '')} "
                                f"{n.get('thai_headline', '')} {n.get('what_happened', '')} {n.get('summary', '')}"
                            )
                            if (mention_bares & n_tickers) or mention_regex.search(blob):
                                extra_items.append(self._extract_digest_news_item(n))
                        for y in rec.get("youtube_mentions") or rec.get("youtube_highlights") or []:
                            if not isinstance(y, dict):
                                continue
                            raw_y_tks = (
                                (y.get("tickers") or [])
                                + (y.get("affected_tickers") or [])
                                + (y.get("mentioned_tickers") or [])
                            )
                            y_tickers = {bare_symbol(str(t)) for t in raw_y_tks if t}
                            blob = f"{y.get('title', '')} {y.get('thai_title', '')} {y.get('alignment_note', '')}"
                            if (mention_bares & y_tickers) or mention_regex.search(blob):
                                extra_yt.append(self._extract_yt_dict(y))
                    if extra_items or extra_yt:
                        if digest_result is None:
                            digest_result = {
                                "ticker": spec.clean,
                                "market": default_market,
                                "last_updated": datetime.now(timezone.utc).isoformat(),
                                "news_date": datetime.now().strftime("%Y-%m-%d"),
                                "items": [],
                                "youtube_mentions": [],
                            }
                        digest_result["items"].extend(extra_items)
                        digest_result["youtube_mentions"].extend(extra_yt)
        except Exception as exc:
            log.debug("Digest store history scan skipped for %s: %s", spec.clean, exc)
        return digest_result

    def _collect_structured_news_files(
        self, spec: _TickerMatchSpec, *, skip_root_news_md: bool
    ) -> tuple[list[Path], list[Path]]:
        v2_news_dirs = [self.vault_path / "30_Knowledge_Base" / "News"]
        root_news_dir = v2_news_dirs[0]
        for var in spec.variants:
            v2_news_dirs.append(self.vault_path / "30_Knowledge_Base" / "Stocks" / var / "News")
        v2_json_files: list[Path] = []
        v2_md_files: list[Path] = []
        seen_v2_paths: set[Path] = set()
        for v2_news_dir in v2_news_dirs:
            if not v2_news_dir.is_dir():
                continue
            for f in v2_news_dir.rglob("*.json"):
                if f.is_file() and f not in seen_v2_paths and "news" in f.stem.lower() and spec.filename_re.search(f.name):
                    seen_v2_paths.add(f)
                    v2_json_files.append(f)
            if skip_root_news_md and v2_news_dir == root_news_dir:
                continue
            for f in v2_news_dir.rglob("*.md"):
                if f.is_file() and f not in seen_v2_paths and "news" in f.stem.lower() and spec.filename_re.search(f.name):
                    seen_v2_paths.add(f)
                    v2_md_files.append(f)

        v1_json_files: list[Path] = []
        v1_md_files: list[Path] = []
        for var in ([] if self._v2_only else spec.variants):
            stock_dir = self.vault_path / "30_Knowledge_Base" / "Stocks" / var
            if stock_dir.is_dir():
                v1_json_files.extend(
                    f for f in stock_dir.glob("*News*.json") if spec.filename_re.search(f.name) and f not in v1_json_files
                )
                v1_md_files.extend(
                    f for f in stock_dir.glob("*News*.md") if spec.filename_re.search(f.name) and f not in v1_md_files
                )
        return v2_json_files + v1_json_files, v2_md_files + v1_md_files

    @staticmethod
    def _ingest_vault_news_candidate(
        candidate: dict[str, Any],
        vault_items: list[dict[str, Any]],
        vault_yt: list[dict[str, Any]],
        vault_meta: dict[str, Optional[str]],
        now_utc: datetime,
    ) -> None:
        if not vault_meta["market"] and candidate.get("market") in ("TH", "US"):
            vault_meta["market"] = str(candidate["market"])
        vault_meta["last_updated"] = _newer_stamp(vault_meta["last_updated"], candidate.get("last_updated"))
        vault_meta["news_date"] = _newer_stamp(vault_meta["news_date"], candidate.get("date"))
        for y in candidate.get("youtube_mentions") or []:
            if isinstance(y, dict):
                vault_yt.append(_copy_item(y))
        for item in candidate.get("items") or []:
            if not isinstance(item, dict):
                continue
            published = item.get("published_at")
            age_hours, freshness_reason, stale = _compute_age_freshness(published, item, now_utc)
            vault_items.append({
                "title": item.get("title", ""),
                "source": item.get("source", "N/A"),
                "link": item.get("link", ""),
                "published_at": published,
                "age_hours": age_hours,
                "freshness_reason": freshness_reason,
                "is_stale": stale,
                "sources_count": item.get("sources_count", 1),
                "summary": item.get("summary") or item.get("what_happened") or "",
                "what_happened": item.get("what_happened"),
                "why_it_matters": item.get("why_it_matters"),
                "thesis_signal": item.get("thesis_signal"),
                "impact_type": item.get("impact_type"),
                "macro_impact_score": item.get("macro_impact_score"),
                "asset_impact_score": item.get("asset_impact_score"),
                "portfolio_impact_note": item.get("portfolio_impact_note"),
                "youtube_corroboration": item.get("youtube_corroboration"),
                "affected_tickers": item.get("affected_tickers") or item.get("tickers"),
            })

    def _add_note_media(
        self,
        media: Optional[_NoteMedia],
        vault_items: list[dict[str, Any]],
        vault_yt: list[dict[str, Any]],
        vault_meta: dict[str, Optional[str]],
        now_utc: datetime,
    ) -> None:
        """Append copies of parsed media, with ages computed for ``now_utc``."""
        if media is None:
            return
        if media.kind == "news_list":
            self._ingest_vault_news_candidate(media.payload, vault_items, vault_yt, vault_meta, now_utc)
        elif media.kind == "youtube":
            vault_yt.append(_copy_item(media.payload))
        else:
            item = _copy_item(media.payload)
            item["age_hours"], item["freshness_reason"], item["is_stale"] = _compute_age_freshness(
                item["published_at"], {"age_hours": 9999, "is_stale": True}, now_utc
            )
            vault_items.append(item)
            vault_meta["last_updated"] = _newer_stamp(vault_meta["last_updated"], media.last_updated)
            vault_meta["news_date"] = _newer_stamp(vault_meta["news_date"], media.news_date)

    def _scan_news_media(
        self, spec: _TickerMatchSpec, now_utc: datetime
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Optional[str]]]:
        """Collect news and videos for one ticker, reading only notes that are new or changed."""
        vault_items: list[dict[str, Any]] = []
        vault_yt: list[dict[str, Any]] = []
        vault_meta: dict[str, Optional[str]] = {"last_updated": None, "news_date": None, "market": None}
        media_key = (str(self.vault_path), spec.clean)
        known = _load_news_media(media_key)
        current: dict[str, tuple[_FileSignature, Optional[_NoteMedia]]] = {}
        for folder_name in ("News", "YouTube_Summaries"):
            target_dir = self.vault_path / "30_Knowledge_Base" / folder_name
            unmatched_key = (str(target_dir), spec.clean, False)
            unmatched = _load_unmatched(unmatched_key)
            newly_unmatched: list[_FileSignature] = []
            # Dropping non-ASCII characters can only join words, so a symbol missing here is missing in the note.
            symbols = [variant.casefold().encode("ascii") for variant in spec.mention_variants]
            signatures = _scan_signatures(target_dir)
            note_ascii = _load_note_ascii(str(target_dir))
            ascii_changed = False
            for path_str, signature in sorted(signatures.items()):
                if signature in unmatched:
                    continue
                entry = known.get(path_str)
                if entry is None or entry[0] != signature:
                    path = Path(path_str)
                    if "Revisions" in path.parts or path.name.startswith(".") or path.name == "index.md":
                        continue
                    seen_text = note_ascii.get(path_str)
                    if (
                        seen_text is not None
                        and seen_text[0] == signature
                        and not any(symbol in seen_text[1] for symbol in symbols)
                    ):
                        newly_unmatched.append(signature)
                        continue
                    try:
                        content = path.read_text(encoding="utf-8", errors="ignore")
                    except OSError as exc:
                        log.warning("Failed to inspect Equity note %s: %s", path, exc)
                        continue
                    if seen_text is None or seen_text[0] != signature:
                        note_ascii[path_str] = (signature, content.casefold().encode("ascii", "ignore"))
                        ascii_changed = True
                    matched = False
                    if _could_match_note(spec, folder_name, path.name, content, include_extended=False):
                        fm_block, body_text = _split_frontmatter_header_and_body(content)
                        matched = bool(_match_note_content(
                            spec, folder_name, path.name, content, fm_block, body_text, include_extended=False
                        ))
                    if not matched:
                        newly_unmatched.append(signature)
                        continue
                    entry = (
                        signature,
                        _extract_note_media(
                            folder_name, path, content, fm_block, _strip_comments(body_text), now_utc
                        ),
                    )
                current[path_str] = entry
                self._add_note_media(entry[1], vault_items, vault_yt, vault_meta, now_utc)
            if ascii_changed:
                _remember_note_ascii(
                    str(target_dir), {path: entry for path, entry in note_ascii.items() if path in signatures}
                )
            _remember_unmatched(unmatched_key, newly_unmatched)
        _remember_news_media(media_key, current)
        return vault_items, vault_yt, vault_meta

    def _build_merged_news_payload(
        self,
        spec: _TickerMatchSpec,
        digest_result: Optional[dict[str, Any]],
        all_json_files: list[Path],
        all_md_files: list[Path],
        vault_items: list[dict[str, Any]],
        vault_yt: list[dict[str, Any]],
        vault_meta: dict[str, Optional[str]],
        now_utc: datetime,
    ) -> Optional[dict[str, Any]]:
        def _file_sort_key(p: Path) -> tuple[str, float]:
            m = re.search(r"20\d{2}-\d{2}-\d{2}", p.name)
            return (m.group(0) if m else "1970-01-01", p.stat().st_mtime)

        for json_file in sorted(all_json_files, key=_file_sort_key, reverse=True):
            try:
                candidate = json.loads(json_file.read_text(encoding="utf-8"))
                if isinstance(candidate, dict):
                    self._ingest_vault_news_candidate(candidate, vault_items, vault_yt, vault_meta, now_utc)
            except Exception as exc:
                log.warning("Failed to read Equity news JSON %s: %s", json_file, exc)

        for md_file in sorted(all_md_files, key=_file_sort_key, reverse=True):
            try:
                candidate = parse_company_news_items(md_file.read_text(encoding="utf-8"))
                if isinstance(candidate, dict):
                    self._ingest_vault_news_candidate(candidate, vault_items, vault_yt, vault_meta, now_utc)
            except Exception as exc:
                log.warning("Failed to parse Equity news Markdown %s: %s", md_file, exc)

        if (
            not digest_result
            and not vault_items
            and not vault_yt
            and vault_meta["last_updated"] is None
            and vault_meta["news_date"] is None
        ):
            return None

        merged_items: list[dict[str, Any]] = []
        seen_item_keys: set[str] = set()
        for src_item in (digest_result.get("items", []) if digest_result else []) + vault_items:
            link_norm = str(src_item.get("link") or "").strip().lower()
            title_norm = re.sub(r"\s+", " ", str(src_item.get("title") or "").strip().lower())
            date_norm = str(src_item.get("published_at") or "").strip()[:10]
            k = f"l:{link_norm}|{title_norm}" if link_norm else f"t:{title_norm}|{date_norm}"
            if k in ("l:|", "t:|") or k in seen_item_keys:
                continue
            seen_item_keys.add(k)
            merged_items.append(src_item)

        merged_yt: list[dict[str, Any]] = []
        seen_yt_keys: set[str] = set()
        for yt in (digest_result.get("youtube_mentions", []) if digest_result else []) + vault_yt:
            vid = str(yt.get("video_id") or "").strip()
            t_norm = re.sub(r"\s+", " ", str(yt.get("title") or "").strip().lower())
            k = f"v:{vid}" if vid else f"t:{t_norm}"
            if k in ("v:", "t:") or k in seen_yt_keys:
                continue
            seen_yt_keys.add(k)
            merged_yt.append(yt)

        # Readers such as the Roundtable take only the first items as "latest news".
        merged_items.sort(key=_newest_first_key, reverse=True)
        merged_yt.sort(key=_newest_first_key, reverse=True)

        out: dict[str, Any] = {
            "ticker": spec.clean,
            "market": (
                digest_result["market"]
                if digest_result and digest_result.get("market") in ("TH", "US")
                else ("TH" if vault_meta["market"] == "TH" else "US")
            ),
            "last_updated": _newer_stamp((digest_result or {}).get("last_updated"), vault_meta["last_updated"]),
            "news_date": (digest_result or {}).get("news_date") or vault_meta["news_date"],
            "items": merged_items,
        }
        if merged_yt or digest_result is not None:
            out["youtube_mentions"] = merged_yt
        return out

    def get_news(self, ticker: str) -> Optional[dict[str, Any]]:
        clean = self._validate_ticker(ticker)
        spec = _build_ticker_match_spec(clean)
        now_utc = datetime.now(timezone.utc)
        digest_result = self._read_digest_store_news(spec)
        all_json_files, all_md_files = self._collect_structured_news_files(spec, skip_root_news_md=True)
        vault_items, vault_yt, vault_meta = self._scan_news_media(spec, now_utc)
        return self._build_merged_news_payload(
            spec, digest_result, all_json_files, all_md_files, vault_items, vault_yt, vault_meta, now_utc
        )

    @staticmethod
    def _note_datetime(filename: str, mtime: float, content: str = "", fm_block: str = "") -> datetime:
        match = re.search(r"20\d{2}-\d{2}-\d{2}", filename)
        if not match and (fm_block or content):
            fm_date = _extract_yaml_field(fm_block, "date") if fm_block else None
            raw_date = fm_date or extract_yaml_frontmatter_value(content, "date") or ""
            match = re.search(r"20\d{2}-\d{2}-\d{2}", raw_date)
        if match:
            try:
                return datetime.strptime(match.group(0), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        return datetime.fromtimestamp(mtime, tz=timezone.utc)

    def _scan_vault_notes_and_media(
        self,
        spec: _TickerMatchSpec,
        days: int = 3,
        *,
        include_extended: bool = False,
        collect_news_media: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Optional[str]]]:
        now_utc = datetime.now(timezone.utc)
        cutoff = (now_utc - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0) if days > 0 else None
        vault_root = self.vault_path
        vault_name = os.getenv("OBSIDIAN_VAULT_NAME", vault_root.name)
        notes: list[dict[str, Any]] = []
        vault_items: list[dict[str, Any]] = []
        vault_yt: list[dict[str, Any]] = []
        vault_meta: dict[str, Optional[str]] = {"last_updated": None, "news_date": None, "market": None}
        seen: set[str] = set()

        search_targets: list[tuple[str, Path]] = [
            ("News", vault_root / "30_Knowledge_Base" / "News"),
            ("YouTube_Summaries", vault_root / "30_Knowledge_Base" / "YouTube_Summaries"),
        ]
        for var in spec.variants:
            if not self._v2_only:
                search_targets.append((f"Earnings_Calls/{var}", vault_root / "30_Knowledge_Base" / f"Earnings_Calls/{var}"))
            search_targets.extend([
                (f"Stocks/{var}/Earnings", vault_root / "30_Knowledge_Base" / f"Stocks/{var}/Earnings"),
                (f"Stocks/{var}/Analysis", vault_root / "30_Knowledge_Base" / f"Stocks/{var}/Analysis"),
            ])
        if include_extended:
            for var in spec.variants:
                search_targets.append((f"Stocks/{var}", vault_root / "30_Knowledge_Base" / f"Stocks/{var}"))
                if not self._v2_only:
                    search_targets.append((f"20_Stocks/{var}", vault_root / "20_Stocks" / var))
            search_targets.extend([
                ("Advisor_Notes", vault_root / "30_Knowledge_Base" / "Advisor_Notes"),
                ("Research", vault_root / "30_Knowledge_Base" / "Research"),
                ("Quant", vault_root / "30_Knowledge_Base" / "Quant"),
                ("20_Portfolio_Management", vault_root / "20_Portfolio_Management"),
            ])

        for folder_name, target_dir in search_targets:
            if not target_dir.exists():
                continue
            use_cache = folder_name in _SCAN_CACHE_FOLDERS
            cache_key = (str(target_dir), spec.clean, include_extended)
            signatures = _scan_signatures(target_dir) if use_cache else {}
            unmatched = _load_unmatched(cache_key) if use_cache else set()
            newly_unmatched: list[_FileSignature] = []
            for path in target_dir.rglob("*.md"):
                if "Revisions" in path.parts:
                    continue
                rel_path = path.relative_to(vault_root)
                relative = rel_path.as_posix()
                parts = rel_path.parts
                if (
                    self._v2_only
                    and len(parts) == 4
                    and parts[:2] == ("30_Knowledge_Base", "Stocks")
                    and path.name != f"{parts[2]}.md"
                ):
                    continue
                if relative in seen or path.name.startswith(".") or path.name == "index.md":
                    continue
                if cutoff is not None and folder_name in ("News", "YouTube_Summaries"):
                    m_date = re.search(r"20\d{2}-\d{2}-\d{2}", path.name)
                    if m_date:
                        try:
                            file_dt = datetime.strptime(m_date.group(0), "%Y-%m-%d").replace(tzinfo=timezone.utc)
                            if file_dt < cutoff:
                                continue
                        except ValueError:
                            pass
                signature = signatures.get(str(path))
                if signature is not None and signature in unmatched:
                    continue
                try:
                    content = path.read_text(encoding="utf-8", errors="ignore")
                    if not _could_match_note(
                        spec, folder_name, path.name, content, include_extended=include_extended
                    ):
                        if signature is not None:
                            newly_unmatched.append(signature)
                        continue
                    fm_block, body_text = _split_frontmatter_header_and_body(content)
                    matched_by = _match_note_content(
                        spec,
                        folder_name,
                        path.name,
                        content,
                        fm_block,
                        body_text,
                        include_extended=include_extended,
                    )
                    if not matched_by:
                        if signature is not None:
                            newly_unmatched.append(signature)
                        continue
                    note_dt = self._note_datetime(path.name, path.stat().st_mtime, content, fm_block=fm_block)
                    if cutoff is not None and note_dt < cutoff:
                        continue
                    seen.add(relative)
                    if folder_name == "YouTube_Summaries":
                        matched_by = "youtube"
                    elif "Earnings" in folder_name:
                        matched_by = "earnings_call"
                    elif folder_name.endswith("/Analysis") or "/Analysis" in relative:
                        matched_by = "equity_analysis"
                    elif folder_name == "News" or "/News/" in relative or "news" in path.stem.lower():
                        matched_by = "news"

                    clean_body = _strip_comments(body_text)
                    lines: list[str] = []
                    for raw_line in clean_body.splitlines():
                        ln = raw_line.strip()
                        if not ln or ln.startswith("---") or re.match(r"^\|[\s\-:|]+\|$", ln):
                            continue
                        ln = re.sub(r"^(?:#+\s*|>\s*)", "", ln).replace("**", "").strip()
                        if ln:
                            lines.append(ln)
                        if len(lines) >= 4:
                            break
                    notes.append({
                        "title": path.stem,
                        "folder": rel_path.parent.as_posix(),
                        "relative_path": relative,
                        "obsidian_uri": f"obsidian://open?vault={vault_name}&file={relative}",
                        "snippet": " ".join(lines)[:250],
                        "full_body": clean_body,
                        "modified_at": note_dt.isoformat(),
                        "matched_by": matched_by,
                    })

                    if collect_news_media and folder_name in _SCAN_CACHE_FOLDERS:
                        media = _extract_note_media(folder_name, path, content, fm_block, clean_body, now_utc)
                        self._add_note_media(media, vault_items, vault_yt, vault_meta, now_utc)
                except OSError as exc:
                    log.warning("Failed to inspect Equity note %s: %s", path, exc)
            _remember_unmatched(cache_key, newly_unmatched)

        folders_with_dated = {
            item["folder"]
            for item in notes
            if not re.search(r"(?:^|[_\s\-])latest$", item["title"], re.IGNORECASE)
        }
        notes = [
            item
            for item in notes
            if not (
                re.search(r"(?:^|[_\s\-])latest$", item["title"], re.IGNORECASE)
                and item["folder"] in folders_with_dated
            )
        ]
        notes.sort(key=lambda item: item["modified_at"], reverse=True)
        return {"ticker": spec.clean, "total_count": len(notes), "items": notes}, vault_items, vault_yt, vault_meta

    def capture_news_and_notes(
        self,
        ticker: str,
        days: int = 0,
        *,
        include_extended: bool = True,
    ) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
        """Capture news, YouTube mentions, and matching notes in one Vault traversal."""
        clean = self._validate_ticker(ticker)
        spec = _build_ticker_match_spec(clean)
        now_utc = datetime.now(timezone.utc)
        digest_result = self._read_digest_store_news(spec)
        all_json_files, all_md_files = self._collect_structured_news_files(spec, skip_root_news_md=True)
        notes_payload, vault_items, vault_yt, vault_meta = self._scan_vault_notes_and_media(
            spec,
            days=days,
            include_extended=include_extended,
            collect_news_media=True,
        )
        news_payload = self._build_merged_news_payload(
            spec, digest_result, all_json_files, all_md_files, vault_items, vault_yt, vault_meta, now_utc
        )
        return news_payload, notes_payload

    def list_extended_notes(self, ticker: str, days: int = 180) -> dict[str, Any]:
        """Return extended Vault research/portfolio notes for full corpus export."""
        return self._list_notes_impl(ticker, days=days, include_extended=True)

    def list_notes(
        self,
        ticker: str,
        days: int = 3,
    ) -> dict[str, Any]:
        return self._list_notes_impl(ticker, days=days, include_extended=False)

    def _list_notes_impl(
        self,
        ticker: str,
        days: int = 3,
        *,
        include_extended: bool = False,
    ) -> dict[str, Any]:
        clean = self._validate_ticker(ticker)
        spec = _build_ticker_match_spec(clean)
        notes_payload, _, _, _ = self._scan_vault_notes_and_media(
            spec, days=days, include_extended=include_extended, collect_news_media=False
        )
        return notes_payload

    def read_note(self, relative_path: str) -> dict[str, Any]:
        if ".." in relative_path or relative_path.startswith(("/", "\\")):
            raise EquityNoteAccessError("Invalid path format")
        root = self.vault_path
        target = (root / relative_path).resolve()
        if not target.is_relative_to(root):
            raise EquityNoteAccessError("Access denied: Outside vault boundary")
        if not target.exists() or not target.is_file():
            raise FileNotFoundError("Note file not found")
        if target.suffix != ".md":
            raise EquityNoteAccessError("Only markdown files can be read")
        content = target.read_text(encoding="utf-8")
        return {
            "title": target.stem,
            "relative_path": relative_path,
            "content": content,
            "modified_at": datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc).isoformat(),
        }
