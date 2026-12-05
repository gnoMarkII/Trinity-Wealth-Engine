"""Lossless source partitioning shared by macro and equity research exports."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

# Leave headroom below NotebookLM's per-source limits and avoid 120s indexing timeouts
# while keeping total source counts safely within NotebookLM's 50-source notebook cap.
MAX_SOURCE_WORDS = 180_000
MAX_SOURCE_BYTES = 5 * 1024 * 1024
EXPORT_FORMAT_VERSION = "complete-v2-retention-v7"


def split_source_text(
    content: str,
    *,
    max_words: int = MAX_SOURCE_WORDS,
    max_bytes: int = MAX_SOURCE_BYTES,
) -> list[str]:
    """Split on lines/words when possible; concatenation restores every character.

    The byte bound also covers Thai text and very long JSON/string values that
    whitespace-based word counters would otherwise treat as a single word.
    """
    if max_words < 1 or max_bytes < 4:
        raise ValueError("Source limits require positive words and at least four UTF-8 bytes")
    if not content:
        return [content]
    chunks: list[str] = []
    start = 0
    while start < len(content):
        # At most max_bytes characters can fit; bisect to respect UTF-8 bytes.
        lo, hi = start + 1, min(len(content), start + max_bytes)
        while lo <= hi:
            mid = (lo + hi) // 2
            if len(content[start:mid].encode("utf-8")) <= max_bytes:
                lo = mid + 1
            else:
                hi = mid - 1
        end = hi
        for index, match in enumerate(re.finditer(r"\S+", content[start:end])):
            if index == max_words:
                end = start + match.start()
                break
        if end < len(content):
            # Prefer a complete line, without creating a tiny leading chunk.
            newline = content.rfind("\n", start, end)
            if newline >= start + (end - start) // 2:
                end = newline + 1
            else:
                boundary = max(content.rfind(" ", start, end), content.rfind("\t", start, end))
                if boundary >= start + (end - start) // 2:
                    end = boundary + 1
        chunks.append(content[start:end])
        start = end
    return chunks


def partition_sources(parts: Iterable[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Keep small filenames stable and number every piece of oversized families."""
    result: list[tuple[str, str, str]] = []
    for filename, title, content in parts:
        chunks = split_source_text(content)
        if len(chunks) == 1:
            result.append((filename, title, content))
            continue
        path = Path(filename)
        for index, chunk in enumerate(chunks, 1):
            result.append((
                f"{path.stem}-part-{index:03d}{path.suffix}",
                f"{title} (part {index}/{len(chunks)})",
                chunk,
            ))
    return result
