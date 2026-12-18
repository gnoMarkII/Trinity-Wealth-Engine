"""Minimal stdlib reader for official statistics workbooks (.xlsx).

Only reads cell *values* (shared strings, inline strings and numbers) from a named
sheet. No formulas are evaluated and no third-party dependency is required, which
keeps the Thai official-data adapters free of openpyxl.
"""
from __future__ import annotations

import io
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List

_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")

Rows = Dict[int, Dict[str, str]]


def column_index(letters: str) -> int:
    """Convert an Excel column label ('A', 'BX') into a 1-based index."""
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx


def ensure_xlsx_bytes(content: bytes, source: str) -> None:
    """Reject HTML/WAF pages or truncated downloads before parsing."""
    if not content:
        raise ValueError(f"{source}: empty download")
    head = content[:512].lower()
    if b"<html" in head or b"<!doctype" in head:
        raise ValueError(f"{source}: received an HTML page instead of an .xlsx workbook")
    if not content.startswith(b"PK"):
        raise ValueError(f"{source}: download is not an .xlsx (zip) workbook")


def _text(node: ET.Element) -> str:
    return "".join(t.text or "" for t in node.iter(f"{{{_NS['m']}}}t"))


def read_sheet(content: bytes, sheet_name: str, source: str = "xlsx") -> Rows:
    """Return {row_number: {column_letters: value}} for the sheet named ``sheet_name``."""
    ensure_xlsx_bytes(content, source)
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{source}: corrupt .xlsx workbook") from exc

    with zf:
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        rel_id = None
        for sheet in workbook.iter(f"{{{_NS['m']}}}sheet"):
            if (sheet.get("name") or "").strip() == sheet_name:
                rel_id = sheet.get(f"{{{_NS['r']}}}id")
                break
        if rel_id is None:
            raise ValueError(f"{source}: sheet '{sheet_name}' not found")

        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = None
        for rel in rels.iter(f"{{{_NS['rel']}}}Relationship"):
            if rel.get("Id") == rel_id:
                target = rel.get("Target") or ""
                break
        if not target:
            raise ValueError(f"{source}: sheet '{sheet_name}' has no worksheet part")
        sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(
            posixpath.join("xl", target)
        )

        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = [_text(si) for si in sst.iter(f"{{{_NS['m']}}}si")]

        root = ET.fromstring(zf.read(sheet_path))

    rows: Rows = {}
    for row in root.iter(f"{{{_NS['m']}}}row"):
        cells: Dict[str, str] = {}
        for cell in row.iter(f"{{{_NS['m']}}}c"):
            match = _CELL_REF_RE.match(cell.get("r") or "")
            if not match:
                continue
            ctype = cell.get("t")
            if ctype == "inlineStr":
                is_node = cell.find("m:is", _NS)
                value = _text(is_node) if is_node is not None else ""
            else:
                v_node = cell.find("m:v", _NS)
                if v_node is None or v_node.text is None:
                    continue
                value = v_node.text
                if ctype == "s":
                    try:
                        value = shared[int(value)]
                    except (ValueError, IndexError):
                        continue
            cells[match.group(1)] = value
        rows[int(row.get("r") or 0)] = cells
    return rows
