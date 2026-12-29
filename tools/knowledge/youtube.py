from langsmith import traceable
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from core.ai_usage.recorder import note_google_answer
from core.data_health import Outcome, check, reason_of, report
from core.logger import get_logger
from core.model_registry import get_model_name
from core.text_utils import strip_html_tags
from .core import _call_extractor_llm, _extractor_system_prompt

log = get_logger(__name__)

_TRANSCRIPT_CHAR_LIMIT = 20_000
_ytt_api = YouTubeTranscriptApi()
_YOUTUBE_SUMMARIES_PATH = (
    Path(os.getenv("OBSIDIAN_VAULT_PATH", "./memories"))
    / "30_Knowledge_Base/YouTube_Summaries"
)


class TranscriptUnavailable(Exception):
    """ไม่มี Transcript ในคลิป (ทั้งภาษาเป้าหมายและ fallback) — แยกจาก library exception เพื่อหลีกเลี่ยง constructor signature ของ v1.x"""


import json
from typing import Literal
from pydantic import BaseModel, Field
import yaml


class YouTubeVideoMetadata(BaseModel):
    video_id: str
    original_title: str | None = None
    channel: str | None = None
    published_at: str | None = None
    duration_seconds: int | None = None
    source_url: str
    metadata_source: Literal["yt-dlp", "oembed", "html", "unavailable"] = "unavailable"
    verification_status: Literal["verified", "partial", "unverified"] = "unverified"


def _extract_video_id(url_or_id: str) -> str | None:
    """สกัด Video ID (11 chars) จาก YouTube URL ทุกรูปแบบ หรือ ID ตรงๆ"""
    s = url_or_id.strip()
    if re.match(r'^[\w-]{11}$', s):
        return s
    m = re.search(r'(?:v=|/v/|youtu\.be/|/embed/|/shorts/|/live/)([\w-]{11})', s)
    return m.group(1) if m else None


def _get_youtube_summaries_path() -> Path:
    return Path(os.getenv("OBSIDIAN_VAULT_PATH", "./memories")).resolve() / "30_Knowledge_Base" / "YouTube_Summaries"


def _find_existing_insight(video_id: str) -> Path | None:
    """คืน Path ของไฟล์ insight ที่มีอยู่แล้ว หรือ None ถ้ายังไม่เคย ingest"""
    summaries_path = _get_youtube_summaries_path()
    if not summaries_path.exists():
        return None
    matches = list(summaries_path.rglob(f"*{video_id}*.md"))
    for p in matches:
        if "Inbox" not in p.parts and "Revisions" not in p.parts:
            return p

    for md_file in summaries_path.rglob("*.md"):
        if "Inbox" in md_file.parts or "Revisions" in md_file.parts:
            continue
        try:
            with open(md_file, "r", encoding="utf-8") as f:
                head = f.read(1024)
                if video_id in head:
                    return md_file
        except Exception:
            pass
    return None


def _entries_to_text(entries) -> str:
    """แปลง transcript entries เป็น plain text — รองรับทั้ง dict และ Snippet object (v1.x)"""
    parts = []
    for e in entries:
        text = e.get("text", "") if isinstance(e, dict) else getattr(e, "text", "")
        if text:
            parts.append(text)
    return " ".join(parts)


def _fetch_youtube_metadata(video_id: str) -> YouTubeVideoMetadata:
    """ดึง Metadata ที่ยืนยันได้ของวิดีโอ YouTube (yt-dlp -> oEmbed -> HTML)

    แยก published_at ออกจาก ingested_at เด็ดขาด หากดึงไม่ได้ให้เป็น None และมาร์ก unverified
    """
    url = f"https://www.youtube.com/watch?v={video_id}"

    # Tier 1: yt-dlp --dump-single-json --skip-download
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--dump-single-json",
        "--skip-download",
        "--no-warnings",
        url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        if res.returncode == 0 and res.stdout.strip():
            info = json.loads(res.stdout)
            title = info.get("title") or None
            uploader = info.get("uploader") or info.get("channel") or None
            upload_date_raw = info.get("upload_date")  # e.g. "20260715"
            published_at = None
            if upload_date_raw and len(upload_date_raw) == 8:
                published_at = f"{upload_date_raw[:4]}-{upload_date_raw[4:6]}-{upload_date_raw[6:]}"
            duration = info.get("duration")
            if title:
                return YouTubeVideoMetadata(
                    video_id=video_id,
                    original_title=title.strip(),
                    channel=uploader.strip() if uploader else None,
                    published_at=published_at,
                    duration_seconds=int(duration) if duration else None,
                    source_url=url,
                    metadata_source="yt-dlp",
                    verification_status="verified" if published_at else "partial",
                )
    except Exception as e:
        log.warning("yt-dlp metadata fetch failed for %s: %s", video_id, e)

    # Tier 2: oEmbed API
    try:
        import urllib.request
        oembed_url = f"https://www.youtube.com/oembed?url={url}&format=json"
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            title = data.get("title")
            channel = data.get("author_name")
            if title:
                return YouTubeVideoMetadata(
                    video_id=video_id,
                    original_title=title.strip(),
                    channel=channel.strip() if channel else None,
                    published_at=None,
                    duration_seconds=None,
                    source_url=url,
                    metadata_source="oembed",
                    verification_status="partial",
                )
    except Exception as e:
        log.warning("oEmbed metadata fetch failed for %s: %s", video_id, e)

    # Tier 3: HTML metadata fallback
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
            title_m = re.search(r'<meta property="og:title" content="([^"]+)">', html)
            title = title_m.group(1).strip() if title_m else None
            chan_m = re.search(r'<link itemprop="name" content="([^"]+)">', html)
            channel = chan_m.group(1).strip() if chan_m else None
            date_m = re.search(r'<meta itemprop="datePublished" content="([^"]+)">', html)
            published_at = date_m.group(1).split("T")[0] if date_m else None
            if title:
                return YouTubeVideoMetadata(
                    video_id=video_id,
                    original_title=title,
                    channel=channel,
                    published_at=published_at,
                    duration_seconds=None,
                    source_url=url,
                    metadata_source="html",
                    verification_status="verified" if published_at else "partial",
                )
    except Exception as e:
        log.warning("HTML metadata fetch failed for %s: %s", video_id, e)

    # Final Fallback: unverified
    return YouTubeVideoMetadata(
        video_id=video_id,
        original_title=None,
        channel=None,
        published_at=None,
        duration_seconds=None,
        source_url=url,
        metadata_source="unavailable",
        verification_status="unverified",
    )


def _get_channel_name(video_id: str) -> str:
    """สกัดชื่อช่องจากหน้าวิดีโอ"""
    meta = _fetch_youtube_metadata(video_id)
    return meta.channel or "Unknown_Channel"


def _get_raw_transcript(video_id: str) -> str:
    """ดึง Transcript ดิบ — ลอง Thai/English ก่อน แล้ว fallback ไปภาษาแรกที่มี (v1.x API)"""
    try:
        fetched = _ytt_api.fetch(video_id, languages=["th", "en"])
        return _entries_to_text(fetched)
    except NoTranscriptFound:
        pass

    # Fallback: ใช้ภาษาแรกที่ระบบให้มา
    transcript_list = _ytt_api.list(video_id)
    for t in transcript_list:
        try:
            fetched = t.fetch()
            text = _entries_to_text(fetched)
            if text.strip():
                return text
        except Exception:
            continue

    raise TranscriptUnavailable(f"ไม่พบ Transcript ในคลิปนี้ (ID: {video_id})")


def _get_ytdlp_subtitles(video_id: str) -> str | None:
    """Tier 2: ดึงข้อความซับไตเติลผ่าน yt-dlp โดยไม่ดาวน์โหลดไฟล์วิดีโอ (--skip-download)"""
    url = f"https://www.youtube.com/watch?v={video_id}"
    with tempfile.TemporaryDirectory() as tmp_dir:
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--skip-download",
            "--write-sub",
            "--write-auto-sub",
            "--sub-langs",
            "th,en,.*",
            "--sub-format",
            "vtt/srt/best",
            "-o",
            f"{tmp_dir}/%(id)s",
            url,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode != 0:
                log.warning("yt-dlp subtitle fetch failed | video_id=%s: %s", video_id, res.stderr)
                return None
            sub_files = list(Path(tmp_dir).glob(f"{video_id}*.*"))
            if not sub_files:
                return None
            sub_files.sort(key=lambda p: 0 if ".th." in p.name else (1 if ".en." in p.name else 2))
            content = sub_files[0].read_text(encoding="utf-8", errors="ignore")
            lines = []
            for line in content.splitlines():
                line = line.strip()
                if not line or "-->" in line or line.startswith("WEBVTT") or re.match(r"^\d+$", line):
                    continue
                # Strip WebVTT cue timestamps (e.g. <00:01:23.456>) and tags safely
                line_no_cues = re.sub(r"<\d{2}:[^>]+>", "", line)
                clean_line = strip_html_tags(line_no_cues).strip()
                if clean_line and (not lines or lines[-1] != clean_line):
                    lines.append(clean_line)
            text = " ".join(lines)
            return text if text.strip() else None
        except Exception as e:
            log.warning("yt-dlp subtitle execution error | video_id=%s: %s", video_id, e)
            return None


def _extract_via_gemini_url_direct(url: str, video_id: str) -> str:
    """Tier 3: ส่ง YouTube URL ให้ Google Gemini ดู/ฟังโดยตรง (Zero-Download Multimodal)"""
    from google import genai
    from google.genai.types import Part

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("ไม่พบ GOOGLE_API_KEY หรือ GEMINI_API_KEY สำหรับใช้งาน Gemini Multimodal")

    from core.model_registry import REGISTRY
    extractor_model = get_model_name("extractor")
    model_name = extractor_model if "gemini" in extractor_model.lower() else REGISTRY["extractor"].default

    client = genai.Client(api_key=api_key)
    canonical_yt_url = f"https://www.youtube.com/watch?v={video_id}" if video_id else url.split("&")[0]
    prompt = f"Source: YouTube: {video_id}\n\nกรุณาดู/ฟังวิดีโอ YouTube นี้ และสกัดข้อมูลการลงทุนตามคำสั่งใน System Prompt"

    with check("ai.models", model_name):
        response = client.models.generate_content(
            model=model_name,
            contents=[
                Part.from_uri(file_uri=canonical_yt_url, mime_type="video/mp4"),
                prompt,
            ],
            config={
                "system_instruction": _extractor_system_prompt(),
                "temperature": 0.0,
            },
        )
    note_google_answer(response, model_name, "extractor")
    return str(response.text).strip()


@tool
def ingest_youtube_transcript(url: str) -> str:
    """ดึงซับไตเติ้ล (Transcript) จากวิดีโอ YouTube และแปลงเป็น Markdown

    [Usage/When to use]
    ใช้เมื่อผู้ใช้ส่ง URL ของ YouTube ให้สรุป หรือสั่งให้ดึงข้อมูลจากคลิป YouTube
    - สามารถดึงข้อมูล Channel Name, วันที่เผยแพร่, และ Title มาใส่ใน YAML ให้อัตโนมัติ

    [Caution]
    - **Live Event**: หากวิดีโอยังเป็น Live Stream ที่ยังไม่จบ หรือรอ Live จะไม่สามารถดึง Transcript ได้
    - เครื่องมือนี้แค่ส่งคืนข้อความ Markdown (ไม่บันทึกไฟล์เอง)

    Args:
        url (str): ลิงก์วิดีโอ YouTube หรือ Video ID (เช่น 'https://www.youtube.com/watch?v=RjOEkDIZFZU' หรือ 'RjOEkDIZFZU')

    Returns:
        str: เนื้อหา Transcript ในรูปแบบ Markdown พร้อม YAML Frontmatter
    """
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        now_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. สกัด Video ID
        video_id = _extract_video_id(url)
        if not video_id:
            return f"ERROR: ไม่สามารถสกัด Video ID จาก '{url}' — ตรวจสอบว่า URL ถูกต้อง"

        # 2. ตรวจ Duplicate — หยุดทันทีถ้าเคย ingest แล้ว
        existing = _find_existing_insight(video_id)
        if existing:
            return f"[DUPLICATE] | video_id={video_id} | ไฟล์ {existing.name} มีอยู่แล้วใน Vault — ข้ามการประมวลผล"

        # 3. ดึงเนื้อหาและสกัดข้อมูล (3-Tier Zero-Download Pipeline)
        extracted = ""
        extraction_method = ""
        has_text = False
        trouble = ""  # why YouTube could not be read, as opposed to a clip without a transcript

        # Tier 1: youtube-transcript-api
        try:
            raw = _get_raw_transcript(video_id)
            if raw and raw.strip():
                has_text = True
                report("digest.videos", Outcome.OK, video_id)
                if len(raw) > _TRANSCRIPT_CHAR_LIMIT:
                    raw = raw[:_TRANSCRIPT_CHAR_LIMIT] + "\n...[ตัดทอน — Transcript เกิน 20,000 ตัวอักษร]"
                extracted = _call_extractor_llm(raw, f"YouTube: {video_id}")
                extraction_method = "Tier 1: YouTube Transcript API"
        except VideoUnavailable as e:
            if "live event" in str(e).lower() or "premieres" in str(e).lower():
                log.warning("YouTube video is upcoming live | video_id=%s", video_id)
                return f"ข้าม: วิดีโอนี้ยังไม่ถึงเวลา Live หรือกำลังรอ Premiere (ID: {video_id})"
            log.warning("YouTube video unavailable | video_id=%s", video_id)
            return f"ERROR: ไม่พบวิดีโอ (ID: {video_id}) — อาจถูกลบ, เป็น Private, หรือ Region-locked"
        except (NoTranscriptFound, TranscriptsDisabled, TranscriptUnavailable):
            log.info("Tier 1 transcript not found/disabled, trying Tier 2 yt-dlp subtitle scraper")
        except Exception as e:
            msg = str(e)
            if "live event" in msg.lower() or "premieres" in msg.lower():
                log.warning("YouTube video is upcoming live | video_id=%s", video_id)
                return f"ข้าม: วิดีโอนี้ยังไม่ถึงเวลา Live หรือกำลังรอ Premiere (ID: {video_id})"
            trouble = reason_of(e)
            log.warning("Tier 1 transcript fetch failed (%s), trying Tier 2 yt-dlp subtitle scraper", e)

        # Tier 2: yt-dlp Subtitle Scraper
        if not extracted:
            try:
                ytdlp_text = _get_ytdlp_subtitles(video_id)
                if ytdlp_text and ytdlp_text.strip():
                    has_text = True
                    report("digest.videos", Outcome.OK, video_id)
                    if len(ytdlp_text) > _TRANSCRIPT_CHAR_LIMIT:
                        ytdlp_text = ytdlp_text[:_TRANSCRIPT_CHAR_LIMIT] + "\n...[ตัดทอน — Transcript เกิน 20,000 ตัวอักษร]"
                    extracted = _call_extractor_llm(ytdlp_text, f"YouTube: {video_id}")
                    extraction_method = "Tier 2: yt-dlp Subtitle Scraper"
            except Exception as e:
                log.warning("Tier 2 yt-dlp subtitle fetch failed (%s), trying Tier 3 Gemini Multimodal", e)

        # Tier 3: Zero-Download Gemini Direct YouTube URL Understanding
        if trouble and not has_text:
            report("digest.videos", Outcome.FAILED, video_id, trouble)
        if not extracted:
            try:
                extracted = _extract_via_gemini_url_direct(url, video_id)
                extraction_method = "Tier 3: Gemini Direct YouTube Multimodal (Zero-Download)"
            except Exception as e:
                log.warning("YouTube 3-Tier extraction all failed | video_id=%s: %s", video_id, e)
                return f"ERROR: ดึงข้อมูลและสรุปเนื้อหาจาก YouTube ล้มเหลวทั้ง 3 ขั้นตอน (ID: {video_id}): {e}"

        if not extracted or not extracted.strip():
            return f"ERROR: ไม่สามารถสกัดข้อมูลจากวิดีโอนี้ได้ (ID: {video_id})"

        meta = _fetch_youtube_metadata(video_id)
        channel_name = meta.channel or "Unknown_Channel"
        title_display = meta.original_title or f"YouTube Insight {video_id}"
        extracted_tickers = sorted(set(re.findall(r"\[\[([A-Z0-9.\-:^]+)\]\]", extracted)))

        # 6. Build Markdown output พร้อม YAML frontmatter ผ่าน yaml.safe_dump
        thumbnail = f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
        fm_dict = {
            "title": title_display,
            "original_title": meta.original_title,
            "channel": channel_name,
            "video_id": video_id,
            "source_url": url,
            "image": thumbnail,
            "published_at": meta.published_at,
            "ingested_at": today,
            # `date` remains an ingestion date for legacy consumers.  Publication
            # provenance is represented only by `published_at` and must never be
            # inferred from this compatibility field.
            "date": today,
            "entity_type": "youtube_summary",
            "metadata_source": meta.metadata_source,
            "verification_status": meta.verification_status,
            "extracted_tickers": extracted_tickers,
            "extracted_themes": [],
            "key_metrics": "",
            "financial_contradictions": "",
            "tags": ["youtube", "transcript", "investment_insight"],
        }
        fm_str = yaml.safe_dump(fm_dict, allow_unicode=True, sort_keys=False).strip()

        content = "\n".join([
            "---",
            fm_str,
            "---",
            "",
            f"# {title_display}",
            f"> แหล่งที่มา: {url} | ช่อง: {channel_name} | วิธีสกัดข้อมูล: {extraction_method} | สถานะการยืนยัน: {meta.verification_status}",
            "",
            f'<iframe width="560" height="315" src="https://www.youtube.com/embed/{video_id}" frameborder="0" allowfullscreen></iframe>',
            "",
            extracted,
            "",
            "## หมายเหตุ",
            "",
            "> สกัดข้อมูลจาก YouTube Transcript ผ่าน LLM — ตรวจสอบความถูกต้องก่อนนำไปใช้ตัดสินใจลงทุน",
            "",
        ])

        return content
    except Exception as exc:
        return f"Error: {exc}"
