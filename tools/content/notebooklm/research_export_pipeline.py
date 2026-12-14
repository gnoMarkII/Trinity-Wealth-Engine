"""Upload frozen research sources and verify their complete indexed text.

Sources-only: no generated summaries, audio, studio, Discord, or deep research.
Source IDs are checkpointed before verification so retries do not duplicate uploads.
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from application.macro.notebooklm_export_ports import MacroExportPipelinePort
from application.equity.notebooklm_export_ports import EquityExportPipelinePort
from application.portfolio.pvd_notebooklm_export_ports import PvdExportPipelinePort
from core.logger import get_logger
from tools.content.notebooklm import adapter
from tools.content.notebooklm.research_export_manifest import (
    ManifestCorruptError, ResearchExportManifest,
    load_research_export_manifest, save_research_export_manifest,
)

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_FENCE_TAG_RE = r"(?:json(?::[A-Za-z0-9_.-]+)?|yaml|yml|toml|markdown|md|text|txt|python|py|csv|sql)"
_FENCE_LINE_RE = re.compile(r"^```[A-Za-z0-9_:.-]*$")
_INLINE_FENCE_START_RE = re.compile(r"^\s*```[A-Za-z0-9_:.-]*\s*")
_HR_LINE_RE = re.compile(r"[-=]{3,}")
_TABLE_SEP_RE = re.compile(r"\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*")
_BLOCK_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s+|>(?:\s+|$)|[-*+]\s+(?=\S)|\d+\.\s+(?=\S)|[ \t]{2,}(?:[-*+]|\d+\.)\s+(?=\S))"
)
_MD_LINK_RE = re.compile(r"\[([^\[\]]+)\]\(([^)\s]+)\)")
_BOLD_SPAN_RE = re.compile(r"\*\*([^\n*]+(?:\*[^\n*]+)*)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^\s*][^*]*?[^\s*]|[^\s*])\*(?!\*)")
_FENCE_START_RE = re.compile(rf"^\s*{_FENCE_TAG_RE}\n+")
_FENCE_SPLIT_RE = re.compile(rf"(?s)(.?)\n+{_FENCE_TAG_RE}\n+(.?)")
_FENCE_EOF_RE = re.compile(rf"\n+{_FENCE_TAG_RE}\s*$")


def _hoist_bold_links(match: re.Match[str]) -> str:
    """NotebookLM emits <a href> targets at the end of enclosing <strong> spans."""
    inner = match.group(1)
    urls: list[str] = []

    def _collect(link_match: re.Match[str]) -> str:
        urls.append(link_match.group(2))
        return link_match.group(1)

    text = _MD_LINK_RE.sub(_collect, inner)
    if not urls:
        return f"**{inner}**"
    return f"**{text}** {' '.join(urls)}"


def _rejoin_fence_split(match: re.Match[str]) -> str:
    before, after = match.group(1), match.group(2)
    # A `json` tag emitted right after a closing JSON `}`/`]` before prose/headings
    # indicates a closed code fence, so keep a newline for col-0 block-prefix stripping.
    if before in {"}", "]"} and (after.isalnum() or after in {"#", ">", "-", "*", "+"}):
        return f"{before}\n{after}"
    if (
        before in {",", ":", "{", "[", "}", "]", "(", ")", " ", "\t", "\n"}
        or after in {" ", "\t", "\n"}
        or (after in {"{", "["} and before not in {"", "{", "[", ":"})
    ):
        return f"{before} {after}"
    return f"{before}{after}"


def _canonicalize_indexed_text(content: str) -> str:
    """Normalize NotebookLM DOM rendering differences while preserving all data tokens.

    Google NotebookLM's `source_get_content` strips Markdown delimiters (`#`, `- `,
    `**`, backticks, table pipes/separators, link wrappers), hoists `href` targets to
    the end of enclosing `<strong>` spans, expands `---` rules, decodes HTML entities
    (`&amp;`, `&nbsp;`, `&#8230;`, smart-quote entities), unescapes Markdown `\\"`
    quotes and `\\\\` backslashes, and emits code-fence language labels (`json`) at
    chunk boundaries and EOF. Rejoining fence chunk breaks before line-level Markdown
    rules keeps JSON string literals from being misread as headings or split URLs.
    """
    normalized = unicodedata.normalize("NFC", content.lstrip("\ufeff")).replace("\r\n", "\n").replace("\r", "\n")
    pre_lines: list[str] = []
    for raw_line in normalized.splitlines():
        stripped = raw_line.strip()
        if _FENCE_LINE_RE.match(stripped) or _HR_LINE_RE.fullmatch(stripped) or _TABLE_SEP_RE.fullmatch(stripped):
            continue
        pre_lines.append(_INLINE_FENCE_START_RE.sub("", raw_line))

    rejoined = "\n".join(pre_lines)
    rejoined = re.sub(r"(?<=[}\]])---(?=\s|$)", "", rejoined)
    rejoined = _FENCE_START_RE.sub("", rejoined)
    rejoined = _FENCE_SPLIT_RE.sub(_rejoin_fence_split, rejoined)
    rejoined = _FENCE_EOF_RE.sub("", rejoined)

    chunks: list[str] = []
    for raw_line in rejoined.splitlines():
        cur = raw_line
        while True:
            nxt = _BLOCK_PREFIX_RE.sub("", cur)
            if nxt == cur:
                break
            cur = nxt
        if cur.strip() == "-":
            cur = cur.rstrip()
        stripped_cur = cur.lstrip()
        if not (stripped_cur.startswith('"') or "\\n" in cur):
            cur = _BOLD_SPAN_RE.sub(_hoist_bold_links, cur)
        cur = _MD_LINK_RE.sub(r"\1 \2", cur)
        cur = cur.replace('\\"', '"').replace("**", "").replace("`", "")
        cur = re.sub(r"\\+", r"\\", cur)
        cur = _ITALIC_RE.sub(r"\1", cur)
        if "|" in raw_line:
            cur = cur.replace("|", " ")
        chunks.append(cur)

    joined = " ".join(html.unescape("\n".join(chunks)).split())
    joined = re.sub(r"\(\s+", "(", joined)
    joined = re.sub(r"\s+\)", ")", joined)
    joined = re.sub(r"\[\s+", "[", joined)
    joined = re.sub(r"\s+\]", "]", joined)
    joined = re.sub(r"\{\s+", "{", joined)
    joined = re.sub(r"\s+\}", "}", joined)
    joined = re.sub(r"\s+:", ":", joined)
    joined = re.sub(r'"\s*:\s*', '":', joined)
    joined = re.sub(r"(?<=[A-Za-z0-9_])\s*=(?!=)\s*", "=", joined)
    return re.sub(r"\s+,", ",", joined)


def _indexed_text_hash(content: str) -> str:
    """Hash canonicalized non-whitespace tokens so arbitrary DOM chunk splits never false-fail."""
    canonical_nws = "".join(_canonicalize_indexed_text(content).split())
    return hashlib.sha256(canonical_nws.encode("utf-8")).hexdigest()


async def _remote_source_ids(session: Any, notebook_id: str) -> set[str]:
    response = await adapter.call_tool(session, "notebook_get", {"notebook_id": notebook_id})
    if not isinstance(response, dict) or response.get("status") not in ("success", "ready", "ok"):
        raise RuntimeError("Could not verify the notebook's remote source inventory")
    sources = response.get("sources")
    if not isinstance(sources, list):
        raise RuntimeError("notebook_get returned no source inventory")
    source_ids = {str(s.get("id") or s.get("source_id")) for s in sources
                  if isinstance(s, dict) and (s.get("id") or s.get("source_id"))}
    if len(source_ids) != len(sources):
        raise RuntimeError("notebook_get returned an invalid source inventory")
    return source_ids


async def _verify_readback(
    session: Any, source_id: str, expected_hash: str, *, attempts: int, interval: float,
) -> dict[str, str]:
    last_error = "Source is not indexed yet"
    last_mismatch_hash: Optional[str] = None
    mismatch_streak = 0
    for attempt in range(attempts):
        try:
            response = await adapter.call_tool(session, "source_get_content", {"source_id": source_id})
            if (isinstance(response, dict)
                    and response.get("status") in ("success", "ready", "ok")
                    and isinstance(response.get("content"), str)):
                raw_content = response["content"]
                if not raw_content.strip():
                    last_mismatch_hash = None
                    mismatch_streak = 0
                    last_error = "Source content is not ready (empty readback)"
                else:
                    actual_hash = _indexed_text_hash(raw_content)
                    if actual_hash == expected_hash:
                        return {"readback_sha256": actual_hash, "verified_at": _utc_now_iso(),
                                "verification": "full_text_v1"}
                    last_error = f"Full-text content mismatch (expected {expected_hash}, received {actual_hash})"
                    mismatch_streak = mismatch_streak + 1 if actual_hash == last_mismatch_hash else 1
                    last_mismatch_hash = actual_hash
                    if mismatch_streak >= 3:
                        # Server already finished indexing identical non-empty text; retrying 60x cannot converge.
                        break
            else:
                last_mismatch_hash = None
                mismatch_streak = 0
                last_error = str(response.get("error") or "Source content is not ready") if isinstance(response, dict) else "Invalid content response"
        except Exception as exc:
            last_mismatch_hash = None
            mismatch_streak = 0
            last_error = str(exc)
        if attempt + 1 < attempts:
            sleep_interval = interval if attempt < 15 else min(8.0, interval * 3.0)
            await asyncio.sleep(sleep_interval)
    raise RuntimeError(f"Could not verify full source text for {source_id}: {last_error}")


async def run_research_export_pipeline(
    bundle_dir: Path,
    export_id: str,
    *,
    title: Optional[str] = None,
    subject_label: str = "Macro",
    on_step: Optional[Callable[[str, str], None]] = None,
    poll_attempts: int = 60,
    poll_interval: float = 2.0,
) -> Dict[str, Any]:
    """Upload every frozen part; ready requires current remote inventory and text parity."""
    on_step = on_step or (lambda node, message: None)
    bundle_dir = bundle_dir.resolve()
    manifest_path = bundle_dir / "manifest.json"
    inventory_path = bundle_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    content_hash = inventory.get("content_hash", "")
    sources = inventory.get("sources")
    if not content_hash or not isinstance(sources, list) or not sources:
        raise ValueError("Frozen inventory must contain a content hash and at least one source")
    if inventory.get("total_sources", len(sources)) != len(sources):
        raise ValueError("Frozen inventory source count does not match its source list")

    # Validate the entire frozen bundle before making any remote mutations.
    prepared = []
    seen_names: set[str] = set()
    for source in sources:
        filename = source["file_name"]
        if filename in seen_names:
            raise ValueError(f"Duplicate source filename in inventory: {filename}")
        seen_names.add(filename)
        path = (bundle_dir / source["relative_path"]).resolve()
        if not path.is_relative_to(bundle_dir) or not path.is_file():
            raise ValueError(f"Frozen source is missing or outside the bundle: {filename}")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != source.get("sha256"):
            raise ValueError(f"Frozen source SHA-256 does not match inventory: {filename}")
        prepared.append((filename, path, sha, _indexed_text_hash(raw.decode("utf-8"))))

    manifest = load_research_export_manifest(manifest_path)
    if manifest is None:
        manifest = ResearchExportManifest(export_id=export_id, bundle_hash=content_hash)
    elif manifest.export_id != export_id or manifest.bundle_hash != content_hash:
        raise ManifestCorruptError("Manifest identity does not match the frozen export bundle")
    manifest.status = "uploading"
    manifest.updated_at = _utc_now_iso()
    save_research_export_manifest(manifest_path, manifest)
    adapter.check_binary_available()
    attempts = max(1, int(poll_attempts))
    interval = max(0.0, float(poll_interval))

    async with adapter.open_session() as session:
        await adapter.check_auth(session)
        remote_ids: set[str] = set()
        if not manifest.notebook_id:
            nb_title = title or f"{subject_label} Research — {inventory.get('snapshot_at', _utc_now_iso())[:16]}"
            response = await adapter.call_tool(session, "notebook_create", {"title": nb_title})
            notebook_id = response.get("notebook_id")
            if not notebook_id:
                raise RuntimeError("notebook_create did not return a notebook_id")
            manifest.notebook_id = notebook_id
            on_step("notebook_create", f"สร้าง NotebookLM สำเร็จ: {nb_title}")
        else:
            # Detect deleted sources before reusing any checkpointed IDs.
            remote_ids = await _remote_source_ids(session, manifest.notebook_id)
        manifest.notebook_url = f"https://notebooklm.google.com/notebook/{manifest.notebook_id}"
        save_research_export_manifest(manifest_path, manifest)

        uploaded_count = 0
        for index, (filename, path, sha, expected_text_hash) in enumerate(prepared, 1):
            previous = manifest.sources.get(filename, {})
            source_id = previous.get("source_id") if previous.get("sha256") == sha else None
            if source_id not in remote_ids:
                source_id = None
            record = {"file_name": filename, "sha256": sha, "source_id": source_id,
                      "status": "verifying" if source_id else "pending", "error": None}
            manifest.sources[filename] = record
            try:
                if not source_id:
                    on_step("source_add", f"กำลังส่งแหล่งข้อมูล {index}/{len(prepared)}: {filename}")
                    response = await adapter.call_tool(session, "source_add", {
                        "notebook_id": manifest.notebook_id, "source_type": "file",
                        "file_path": str(path), "wait": False,
                    })
                    source_id = response.get("source_id") if isinstance(response, dict) else None
                    if not source_id:
                        raise RuntimeError(f"source_add did not return a source_id: {response}")
                    record.update(source_id=source_id, status="verifying")
                    # Persist immediately, including IDs whose indexing is still pending.
                    manifest.updated_at = _utc_now_iso()
                    save_research_export_manifest(manifest_path, manifest)
                    remote_ids.add(source_id)
                on_step("verifying", f"กำลังตรวจเนื้อหาครบถ้วน: {filename}")
                proof = await _verify_readback(session, source_id, expected_text_hash,
                                               attempts=attempts, interval=interval)
                record.update(proof)
                record["status"] = "success"
                uploaded_count += 1
            except Exception as exc:
                logger.error("[%s NotebookLM] Source verification failed for %s: %s", subject_label, filename, exc)
                record.update(status="failed", error=str(exc))
            manifest.updated_at = _utc_now_iso()
            save_research_export_manifest(manifest_path, manifest)

        # A source can disappear while other files are being uploaded. Never return
        # ready unless every verified ID is still attached to this notebook.
        try:
            final_ids = await _remote_source_ids(session, manifest.notebook_id)
            inventory_error = None
        except Exception as exc:
            final_ids = set()
            inventory_error = str(exc)
        for filename, _, _, _ in prepared:
            record = manifest.sources[filename]
            if record["status"] == "success" and record["source_id"] not in final_ids:
                record.update(status="failed", error=inventory_error or "Verified source is missing from remote notebook")
                uploaded_count -= 1

        failed_count = len(prepared) - uploaded_count
        if not failed_count:
            manifest.status = "ready_with_warnings" if inventory.get("warnings") else "ready"
            on_step("complete", f"ส่งและตรวจข้อมูล {subject_label} ครบ {len(prepared)} แหล่งข้อมูลแล้ว")
        else:
            manifest.status = "partial" if uploaded_count else "failed"
            on_step(manifest.status, f"ตรวจข้อมูลสำเร็จ {uploaded_count}/{len(prepared)} แหล่งข้อมูล")
        manifest.updated_at = _utc_now_iso()
        save_research_export_manifest(manifest_path, manifest)
        return {"notebook_id": manifest.notebook_id, "notebook_url": manifest.notebook_url,
                "status": manifest.status, "total_sources": len(prepared),
                "uploaded_count": uploaded_count, "failed_count": failed_count,
                "manifest_path": str(manifest_path)}


class NotebookLMResearchExportPipelineAdapter(MacroExportPipelinePort):
    """Adapter implementing MacroExportPipelinePort using the local MCP runner."""

    async def execute_export(
        self,
        export_id: str,
        bundle_dir: Path,
        title: Optional[str] = None,
        on_step: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        return await run_research_export_pipeline(
            bundle_dir=bundle_dir,
            export_id=export_id,
            title=title,
            subject_label="Macro",
            on_step=on_step,
        )


class NotebookLMEquityExportPipelineAdapter(EquityExportPipelinePort):
    """Adapter implementing EquityExportPipelinePort using the local MCP runner."""

    async def execute_export(
        self,
        export_id: str,
        bundle_dir: Path,
        title: Optional[str] = None,
        on_step: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        return await run_research_export_pipeline(
            bundle_dir=bundle_dir,
            export_id=export_id,
            title=title,
            subject_label="Equity",
            on_step=on_step,
        )


class NotebookLMPvdExportPipelineAdapter(PvdExportPipelinePort):
    """Adapter implementing PvdExportPipelinePort using the local MCP runner."""

    async def execute_export(
        self,
        export_id: str,
        bundle_dir: Path,
        title: Optional[str] = None,
        on_step: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        return await run_research_export_pipeline(
            bundle_dir=bundle_dir,
            export_id=export_id,
            title=title,
            subject_label="PVD",
            on_step=on_step,
        )
