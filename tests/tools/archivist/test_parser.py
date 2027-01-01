import pytest
from tools.archivist.parser import (
    _strip_frontmatter,
    _parse_h2_sections,
    _chunk_file,
)
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

def test_strip_frontmatter():
    text1 = "---\ntitle: abc\n---\nBody content"
    assert _strip_frontmatter(text1) == "Body content"
    
    text2 = "No frontmatter here"
    assert _strip_frontmatter(text2) == "No frontmatter here"
    
    text3 = "---\ninvalid"
    assert _strip_frontmatter(text3) == "---\ninvalid"

def test_parse_h2_sections():
    text = "## Section 1\nContent 1\n## Section 2\nContent 2\n## Section 3\n"
    res = _parse_h2_sections(text)
    assert res["Section 1"] == "Content 1"
    assert res["Section 2"] == "Content 2"
    assert "Section 3" in res
    
def test_chunk_file(tmp_path, monkeypatch):
    import tools.archivist.parser as parser_module
    vault_dir = tmp_path.resolve()
    monkeypatch.setattr(parser_module, "VAULT_PATH", vault_dir)
    f = vault_dir / "test.md"
    f.write_text("Hello World", encoding="utf-8")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=5, chunk_overlap=0)
    texts, metas, ids = _chunk_file(f, splitter)
    assert len(texts) > 0
    assert metas[0]["source"] == "test.md"
    assert ids[0] == "test.md::0"


def test_parse_frontmatter_metadata():
    from tools.archivist.parser import parse_frontmatter_metadata
    md = """---
title: Test Note
extracted_tickers:
- AAPL
- NVDA
tags: [article, test]
---
# Body content
"""
    res = parse_frontmatter_metadata(md)
    assert res["title"] == "Test Note"
    assert res["extracted_tickers"] == ["AAPL", "NVDA"]
    assert res["tags"] == ["article", "test"]

    # No frontmatter
    assert parse_frontmatter_metadata("Just text") == {}
