from dataclasses import dataclass
from html import escape as _html_escape
from html.parser import HTMLParser
import json
import re
from typing import Any

_THAI_ID_PATTERN = re.compile(r'(?<!\d)(\d)-?(\d{4})-?(\d{5})-?(\d{2})-?(\d)(?!\d)')

_PII_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Credit card with separators: 4-4-4-4 groups (Visa/MC/Discover/etc.)
    (re.compile(r'(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}(?!\d)'), "[REDACTED_CREDIT_CARD]"),
    # Credit card without separators: major BIN prefixes only (Visa/MC/Amex)
    (re.compile(r'(?<!\d)(?:4\d{15}|5[1-5]\d{14}|2[2-7]\d{14}|3[47]\d{13})(?!\d)'), "[REDACTED_CREDIT_CARD]"),
    # Thai standard formatted bank account: 3-1-5-1 digits (e.g., 123-4-56789-0)
    (re.compile(r'(?<!\d)\d{3}-\d-\d{5}-\d(?!\d)'), "[REDACTED_BANK_ACCOUNT]"),
    # Email
    (re.compile(r'\b[\w.+\-]+@[\w\-]+\.[\w.\-]+\b', re.IGNORECASE), "[REDACTED_EMAIL]"),
    # Thai mobile: 0[6-9]x format (10 digits), with optional separators
    (re.compile(r'(?<!\d)0[6-9]\d[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)'), "[REDACTED_PHONE]"),
    # International format: +66 or 0066 prefix
    (re.compile(r'(?<!\d)(?:\+66|0066)[-.\s]?\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)'), "[REDACTED_PHONE]"),
]

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"\b(AIza[0-9A-Za-z_\-]{20,}|sk-[0-9A-Za-z_\-]{16,}|gh[pousr]_[0-9A-Za-z]{20,}|xox[baprs]-[0-9A-Za-z\-]{10,}|AKIA[0-9A-Z]{16})\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        re.compile(r"(?i)https://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api/webhooks/[^\s\"'<>)]+"),
        "[REDACTED_DISCORD_WEBHOOK]",
    ),
    (
        re.compile(r"(?i)\b(api[_-]?key|secret[_-]?key|client[_-]?secret|password|auth[_-]?token|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{8,}['\"]?"),
        r"\1=[REDACTED_SECRET]",
    ),
)


def _is_valid_thai_id(digits: str) -> bool:
    """Validate Thai national ID via official mod-11 checksum."""
    if len(digits) != 13 or not digits.isdigit():
        return False
    total = sum(int(d) * (13 - i) for i, d in enumerate(digits[:12]))
    check = (11 - (total % 11)) % 10
    return check == int(digits[12])


def _redact_thai_id(match: re.Match) -> str:
    digits = "".join(match.groups())
    return "[REDACTED_THAI_ID]" if _is_valid_thai_id(digits) else match.group(0)


def anonymize_pii(text: str) -> tuple[str, bool]:
    """Redact PII from text. Returns (cleaned_text, was_pii_found)."""
    if text is None:
        return "", False
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return "", False
    result = _THAI_ID_PATTERN.sub(_redact_thai_id, text)
    for pattern, placeholder in _PII_PATTERNS:
        result = pattern.sub(placeholder, result)
    return result, result != text


def redact_secrets(raw_text: str) -> tuple[str, bool]:
    """Redact API keys, private keys, bearer tokens, and secret assignments."""
    if not raw_text or not isinstance(raw_text, str):
        return ("" if raw_text is None else str(raw_text)), False
    redacted = raw_text
    found = False
    for pattern, repl in _SECRET_PATTERNS:
        new_text, count = pattern.subn(repl, redacted)
        if count > 0:
            found = True
            redacted = new_text
    return redacted, found


_JSON_STRING_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"')


def redact_for_egress(text: str, *, _depth: int = 0) -> tuple[str, bool]:
    """Redact credentials, API keys, and PII before text leaves the system to external LLMs."""
    if text is None:
        return "", False
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return "", False
    # Financial JSON numbers can resemble identifiers. Redact JSON string literals
    # in place so numeric tokens and formatting remain byte-for-byte exact, while
    # still redacting both dict keys and string values (including escaped strings).
    if _depth < 20 and text.lstrip().startswith(("{", "[")):
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            pass
        else:
            any_changed = False

            def _redact_token(match: re.Match[str]) -> str:
                nonlocal any_changed
                raw_token = match.group(0)
                raw_str = json.loads(raw_token)
                cleaned_str, changed = redact_for_egress(raw_str, _depth=_depth + 1)
                if not changed:
                    return raw_token
                any_changed = True
                return json.dumps(cleaned_str, ensure_ascii=False)

            redacted_json = _JSON_STRING_TOKEN_RE.sub(_redact_token, text)
            if not any_changed:
                return text, False
            return redacted_json, True
    redacted, had_secret = redact_secrets(text)
    redacted, had_pii = anonymize_pii(redacted)
    return redacted, (had_secret or had_pii)


def redact_structured_for_egress(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redact PII and secrets inside nested str/dict/list/tuple structures."""
    if _depth > 20:
        if isinstance(value, str):
            cleaned, _ = redact_for_egress(value, _depth=20)
            return cleaned
        return value
    if isinstance(value, str):
        cleaned, _ = redact_for_egress(value, _depth=_depth + 1)
        return cleaned
    if isinstance(value, dict):
        return {
            (redact_for_egress(k, _depth=_depth + 1)[0] if isinstance(k, str) else k): redact_structured_for_egress(
                v, _depth=_depth + 1
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_structured_for_egress(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_structured_for_egress(item, _depth=_depth + 1) for item in value)
    return value


_EMAIL_ID_REGEX = re.compile(r"^[A-Za-z0-9_.\-:@+=]{1,256}$")


def validate_email_identifier(value: str, field_name: str = "id") -> str:
    """Validate email/message/attachment identifiers against IMAP/header/path injection."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid {field_name}: must be a string")
    cleaned = value.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or not _EMAIL_ID_REGEX.match(cleaned)
    ):
        raise ValueError(f"Invalid {field_name}: contains disallowed characters")
    return cleaned


def sanitize_content_disposition_filename(filename: str, fallback: str = "document.pdf") -> str:
    """Sanitize a filename for safe inclusion inside HTTP Content-Disposition headers."""
    if not isinstance(filename, str):
        return fallback
    cleaned = re.sub(r"[\r\n\"'\\/;]+", "_", filename).strip()
    cleaned = re.sub(r"\.\.+", ".", cleaned).lstrip(".")
    return cleaned[:180] if cleaned else fallback


_DANGEROUS_HTML_TAGS = frozenset({
    "script",
    "iframe",
    "object",
    "embed",
    "applet",
    "form",
    "input",
    "button",
    "textarea",
    "select",
    "base",
    "meta",
    "link",
    "svg",
    "math",
})
_VOID_HTML_TAGS = frozenset({"br", "hr", "img", "col", "wbr"})
_DANGEROUS_URI_RE = re.compile(r"^\s*(?:javascript|vbscript|data\s*:\s*text/html)\s*:", re.IGNORECASE)
_DANGEROUS_CSS_RE = re.compile(r"(?:expression\s*\(|javascript\s*:|@import|behavior\s*:)", re.IGNORECASE)


class _StrictHtmlSanitizer(HTMLParser):
    """Stdlib HTML sanitizer that strips active scripting vectors from untrusted email HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._in_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        if lower_tag in _DANGEROUS_HTML_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lower_tag == "style":
            self._in_style = True
        safe_attrs: list[str] = []
        for attr_name, attr_val in attrs:
            lname = (attr_name or "").lower().strip()
            if not lname or lname.startswith("on") or lname in {"srcdoc", "formaction"}:
                continue
            val = attr_val or ""
            if lname in {"href", "src", "action", "xlink:href"} and _DANGEROUS_URI_RE.match(val):
                continue
            if lname == "style":
                val = _DANGEROUS_CSS_RE.sub("", val)
            safe_attrs.append(f' {lname}="{_html_escape(val, quote=True)}"')
        self._chunks.append(f"<{lower_tag}{''.join(safe_attrs)}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        if lower_tag in _DANGEROUS_HTML_TAGS or self._skip_depth > 0:
            return
        safe_attrs: list[str] = []
        for attr_name, attr_val in attrs:
            lname = (attr_name or "").lower().strip()
            if not lname or lname.startswith("on") or lname in {"srcdoc", "formaction"}:
                continue
            val = attr_val or ""
            if lname in {"href", "src", "action", "xlink:href"} and _DANGEROUS_URI_RE.match(val):
                continue
            if lname == "style":
                val = _DANGEROUS_CSS_RE.sub("", val)
            safe_attrs.append(f' {lname}="{_html_escape(val, quote=True)}"')
        self._chunks.append(f"<{lower_tag}{''.join(safe_attrs)} />")

    def handle_endtag(self, tag: str) -> None:
        lower_tag = tag.lower()
        if lower_tag in _DANGEROUS_HTML_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0 or lower_tag in _VOID_HTML_TAGS:
            return
        if lower_tag == "style":
            self._in_style = False
        self._chunks.append(f"</{lower_tag}>")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_style:
            self._chunks.append(_DANGEROUS_CSS_RE.sub("", data))
        else:
            self._chunks.append(_html_escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(f"&#{name};")

    def get_html(self) -> str:
        return "".join(self._chunks)


def sanitize_untrusted_html(html_text: str) -> str:
    """Strip scripts, event handlers, active elements, and dangerous URIs from untrusted HTML."""
    if not isinstance(html_text, str) or not html_text:
        return ""
    parser = _StrictHtmlSanitizer()
    parser.feed(html_text)
    parser.close()
    return parser.get_html()


def _sanitize_content_value(content: Any) -> Any:
    if isinstance(content, str):
        cleaned, _ = redact_for_egress(content)
        return cleaned
    if isinstance(content, list):
        sanitized_items = []
        for item in content:
            if isinstance(item, str):
                cleaned, _ = redact_for_egress(item)
                sanitized_items.append(cleaned)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                cleaned, _ = redact_for_egress(item["text"])
                sanitized_items.append({**item, "text": cleaned})
            else:
                sanitized_items.append(item)
        return sanitized_items
    return content


def sanitize_messages_for_llm(messages: Any) -> Any:
    """Apply PII & secret redaction to a message sequence (dicts, tuples, or message objects)."""
    if isinstance(messages, str):
        cleaned, _ = redact_for_egress(messages)
        return cleaned
    if not isinstance(messages, (list, tuple)):
        return messages
    sanitized: list[Any] = []
    for msg in messages:
        if isinstance(msg, dict) and "content" in msg:
            sanitized.append({**msg, "content": _sanitize_content_value(msg["content"])})
        elif isinstance(msg, tuple) and len(msg) == 2 and isinstance(msg[1], (str, list)):
            sanitized.append((msg[0], _sanitize_content_value(msg[1])))
        elif hasattr(msg, "content") and hasattr(msg, "model_copy"):
            new_content = _sanitize_content_value(getattr(msg, "content"))
            if new_content != getattr(msg, "content"):
                sanitized.append(msg.model_copy(update={"content": new_content}))
            else:
                sanitized.append(msg)
        else:
            sanitized.append(msg)
    return sanitized


_TICKER_REGEX = re.compile(r"^[A-Za-z0-9_\.\-\(\)&]+$")


def validate_ticker(ticker: str) -> str:
    """Validates that a ticker is alphanumeric with standard symbol characters and has no path traversal."""
    if not isinstance(ticker, str):
        raise ValueError(f"Ticker must be a string, got {type(ticker).__name__}")
    clean = ticker.strip().upper()
    if (
        not clean
        or clean.startswith(".")
        or not _TICKER_REGEX.match(clean)
        or ".." in clean
        or "/" in clean
        or "\\" in clean
    ):
        raise ValueError(f"Invalid ticker or path traversal attempt detected: {ticker!r}")
    return clean



@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Authenticated user/session principal representing the trusted identity."""
    subject_id: str
    session_id: str
    display_name: str = "HUMAN_PM"
    role: str = "PORTFOLIO_MANAGER_HERMES"
    is_authenticated: bool = True

    def get(self, key: str, default: Any = None) -> Any:
        if key == "user":
            return self.display_name or self.subject_id
        if key == "subject":
            return self.subject_id
        if key == "session_id":
            return self.session_id
        if key == "role":
            return self.role
        return default


# Re-export Hostile Input Sanitizer (Chapter 4 & Lab 4)
from core.input_sanitizer import (
    HostileInstructionSeverity,
    SanitizationException,
    SanitizationResult,
    sanitize_untrusted_input,
    strip_invisible_characters,
)

__all__ = [
    "AuthenticatedPrincipal",
    "HostileInstructionSeverity",
    "SanitizationException",
    "SanitizationResult",
    "anonymize_pii",
    "redact_for_egress",
    "redact_secrets",
    "redact_structured_for_egress",
    "sanitize_content_disposition_filename",
    "sanitize_messages_for_llm",
    "sanitize_untrusted_html",
    "sanitize_untrusted_input",
    "strip_invisible_characters",
    "validate_email_identifier",
    "validate_ticker",
]
