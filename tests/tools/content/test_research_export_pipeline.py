"""Regression tests for verified, resumable research source ingestion."""
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path

import pytest

from tools._atomic_io import _atomic_write_to
from tools.content.notebooklm import research_export_pipeline as pipeline
from tools.content.notebooklm.research_export_manifest import load_research_export_manifest


@pytest.fixture
def research_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    content = "# Facts\nRevenue: -12.50 USD; allocation 0.00%.\nFinal evidence: ครบถ้วน\n"
    _atomic_write_to(bundle / "sources/facts.md", content)
    _atomic_write_to(bundle / "inventory.json", json.dumps({
        "content_hash": "corpus-hash", "total_sources": 1,
        "sources": [{"file_name": "facts.md", "relative_path": "sources/facts.md",
                     "sha256": hashlib.sha256(content.encode()).hexdigest()}],
    }))
    return bundle, content


@pytest.fixture
def remote(monkeypatch):
    class Remote:
        def __init__(self):
            self.sources = {}
            self.calls = []
            self.fail_content = False
            self.return_content = None
            self.hide_final_source = False

        async def call(self, session, name, args):
            self.calls.append(name)
            if name == "notebook_create":
                return {"notebook_id": "notebook"}
            if name == "notebook_get":
                ids = [] if self.hide_final_source else self.sources
                return {"status": "success", "sources": [{"id": sid} for sid in ids]}
            if name == "source_add":
                sid = f"source-{len(self.sources) + 1}"
                self.sources[sid] = Path(args["file_path"]).read_text(encoding="utf-8")
                return {"source_id": sid}
            if name == "source_get_content":
                if self.fail_content:
                    raise RuntimeError("Index temporarily unavailable")
                content = self.return_content
                if content is None:
                    content = self.sources[args["source_id"]]
                return {"status": "success", "content": content}
            raise AssertionError(f"Unexpected tool: {name}")

    @asynccontextmanager
    async def session():
        yield object()

    async def auth(session):
        pass

    state = Remote()
    monkeypatch.setattr(pipeline.adapter, "check_binary_available", lambda: None)
    monkeypatch.setattr(pipeline.adapter, "open_session", session)
    monkeypatch.setattr(pipeline.adapter, "check_auth", auth)
    monkeypatch.setattr(pipeline.adapter, "call_tool", state.call)
    return state


async def run(bundle):
    return await pipeline.run_research_export_pipeline(
        bundle, "export", poll_attempts=1, poll_interval=0,
    )


@pytest.mark.asyncio
async def test_full_readback_records_proof_and_resume_rechecks_without_upload(research_bundle, remote):
    bundle, _ = research_bundle
    assert (await run(bundle))["status"] == "ready"
    record = load_research_export_manifest(bundle / "manifest.json").sources["facts.md"]
    assert record["verification"] == "full_text_v1"
    assert record["readback_sha256"] and record["verified_at"]
    remote.calls.clear()
    assert (await run(bundle))["status"] == "ready"
    assert remote.calls == ["notebook_get", "source_get_content", "notebook_get"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["truncate", "sign", "decimal", "unit", "case"])
async def test_missing_or_altered_remote_content_never_becomes_ready(research_bundle, remote, mutation):
    bundle, content = research_bundle
    remote.return_content = {
        "truncate": content.split("Final evidence")[0],
        "sign": content.replace("-12.50", "12.50"),
        "decimal": content.replace("0.00%", "0.01%"),
        "unit": content.replace("USD", "THB"),
        "case": content.replace("USD", "usd"),
    }[mutation]
    result = await run(bundle)
    assert result["status"] == "failed"
    manifest = load_research_export_manifest(bundle / "manifest.json")
    assert "content mismatch" in manifest.sources["facts.md"]["error"]
    assert manifest.sources["facts.md"]["source_id"] == "source-1"


@pytest.mark.asyncio
async def test_whitespace_normalization_keeps_complete_content(research_bundle, remote):
    bundle, content = research_bundle
    remote.return_content = content.replace("\n", "\r\n").replace("Revenue: ", "Revenue:   ")
    assert (await run(bundle))["status"] == "ready"


@pytest.mark.asyncio
async def test_failed_indexing_retry_reuses_persisted_source_id(research_bundle, remote):
    bundle, _ = research_bundle
    remote.fail_content = True
    assert (await run(bundle))["status"] == "failed"
    remote.fail_content = False
    assert (await run(bundle))["status"] == "ready"
    assert remote.calls.count("source_add") == 1


@pytest.mark.asyncio
async def test_resume_reuploads_a_deleted_remote_source(research_bundle, remote):
    bundle, _ = research_bundle
    assert (await run(bundle))["status"] == "ready"
    remote.sources.clear()
    assert (await run(bundle))["status"] == "ready"
    assert remote.calls.count("source_add") == 2


@pytest.mark.asyncio
async def test_remote_deletion_before_final_inventory_prevents_ready(research_bundle, remote):
    bundle, _ = research_bundle
    remote.hide_final_source = True
    assert (await run(bundle))["status"] == "failed"
    record = load_research_export_manifest(bundle / "manifest.json").sources["facts.md"]
    assert "missing from remote notebook" in record["error"]


@pytest.mark.asyncio
async def test_tampered_frozen_file_rejected_before_remote_calls(research_bundle, remote):
    bundle, _ = research_bundle
    _atomic_write_to(bundle / "sources/facts.md", "Modified frozen financial data")
    with pytest.raises(ValueError, match="SHA-256"):
        await run(bundle)
    assert remote.calls == []


@pytest.mark.asyncio
async def test_manifest_identity_mismatch_rejected_before_remote_calls(research_bundle, remote):
    bundle, _ = research_bundle
    await run(bundle)
    remote.calls.clear()
    with pytest.raises(pipeline.ManifestCorruptError):
        await pipeline.run_research_export_pipeline(bundle, "other-export")
    assert remote.calls == []


@pytest.mark.asyncio
async def test_source_count_and_empty_inventory_cannot_report_ready(research_bundle, remote):
    bundle, _ = research_bundle
    path = bundle / "inventory.json"
    inventory = json.loads(path.read_text(encoding="utf-8"))
    inventory["total_sources"] = 2
    _atomic_write_to(path, json.dumps(inventory))
    with pytest.raises(ValueError, match="count"):
        await run(bundle)
    inventory["sources"] = []
    _atomic_write_to(path, json.dumps(inventory))
    with pytest.raises(ValueError, match="at least one source"):
        await run(bundle)
    assert remote.calls == []


@pytest.mark.asyncio
async def test_partial_export_retry_verifies_every_source_without_duplicate_uploads(research_bundle, remote, monkeypatch):
    bundle, _ = research_bundle
    extra = "# Second source\nComplete earnings-call transcript and final appendix"
    _atomic_write_to(bundle / "sources/second.md", extra)
    inventory_path = bundle / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory["total_sources"] = 2
    inventory["sources"].append({"file_name": "second.md", "relative_path": "sources/second.md",
                                 "sha256": hashlib.sha256(extra.encode()).hexdigest()})
    _atomic_write_to(inventory_path, json.dumps(inventory))
    original_call = remote.call

    async def truncate_second(session, name, args):
        response = await original_call(session, name, args)
        if name == "source_get_content" and args["source_id"] == "source-2":
            response["content"] = "Incomplete transcript"
        return response

    monkeypatch.setattr(pipeline.adapter, "call_tool", truncate_second)
    result = await run(bundle)
    assert (result["status"], result["uploaded_count"], result["failed_count"]) == ("partial", 1, 1)
    monkeypatch.setattr(pipeline.adapter, "call_tool", original_call)
    result = await run(bundle)
    assert result["status"] == "ready" and result["uploaded_count"] == 2
    assert remote.calls.count("source_add") == 2


def test_indexed_text_hash_tolerates_notebooklm_markdown_and_json_page_splits():
    local_md = (
        "# Alpha Report\n\n"
        "- **Margin:** `-12.5%` (>= 15% target)\n"
        "| Asset | Weight |\n"
        "| --- | --- |\n"
        "| GOOGL | 12.50% |\n"
        "[SEC Filing](https://sec.gov/filing)\n"
        "---\n"
        "```json\n"
        '{"value": 91447000000.0}\n'
        "```\n"
    )
    remote_dom_text = (
        "Alpha Report\n"
        "Margin: -12.5% (>= 15% target)\n"
        "Asset Weight\n"
        "GOOGL 12.50%\n"
        "SEC Filing https://sec.gov/filing\n"
        + "-" * 80 + "\n"
        "json\n\n"
        '{"value": 914470\n\njson\n\n00000.0}\n'
    )
    assert pipeline._indexed_text_hash(local_md) == pipeline._indexed_text_hash(remote_dom_text)
    # Sign, operator, numeric digit, case, and omission sensitivity must remain strict
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("-12.5%", "12.5%")
    )
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace(">=", ">")
    )
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("12.50%", "12.51%")
    )
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("GOOGL", "googl")
    )


def test_indexed_text_hash_handles_bold_split_gt_relative_links_and_unclosed_fences():
    local_md = (
        "# Equity Note\n\n"
        "> Quoted caveat [NVDA](../../../../Companies/NVDA/index.md)\n\n"
        "```json\n"
        '{"note": "say \\"hi\\""}\n'
        "- **Brent:** > 88 USD\n"
        "  - **Spread:** * > 1.5%\n"
        '{"tail": 1}---\n'
    )
    remote_dom_text = (
        "Equity Note\n\n"
        "Quoted caveat NVDA ../../../../Companies/NVDA/index.md\n\n"
        "json\n\n"
        '{"note": "say "hi""}\n'
        "Brent:\n\n > 88 USD\n"
        "Spread:\n\n * > 1.5%\n"
        '{"tail": 1}\n'
        + "-" * 80
    )
    assert pipeline._indexed_text_hash(local_md) == pipeline._indexed_text_hash(remote_dom_text)
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("> 88 USD", "88 USD")
    )


def test_indexed_text_hash_handles_bold_hoisted_links_pivot_spaces_and_json_chunk_splits():
    local_md = (
        "- **CRWD, [FTNT](../../../Stocks/FTNT/FTNT.md), S, NET, PANW** — Cybersecurity\n"
        "- **Pivot Levels:** pivot=`$216.31`, r1=`$231.7`\n"
        '{"asset": "Gold (Spot)"}\n'
        "```json:transcript_record\n"
        '{"body": "Vera Rubin and LPX.\\n\\n### Operator\\n[Read](https://news.google.com/abc?oc=5)"}\n'
        "```\n\n"
        "## 5. Persisted DCF Evaluation History\n"
    )
    remote_dom_text = (
        "CRWD, FTNT, S, NET, PANW\n\n../../../Stocks/FTNT/FTNT.md\n\n — Cybersecurity\n\n"
        "Pivot Levels:\n\n pivot= $216.31, r1= $231.7\n\n"
        '{"asset": "G\n\nold (Spot)"}\n\n'
        "json\n\n"
        '{"body": "Vera Rubin and LPX.\\n\\n\n\njson\n\n### Operator\\n[Read](https://news.google\n\njson\n\n.com/abc?oc=5)"}\n\n'
        "json\n\n"
        "5. Persisted DCF Evaluation History\n"
    )
    assert pipeline._indexed_text_hash(local_md) == pipeline._indexed_text_hash(remote_dom_text)
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("$216.31", "$216.32")
    )


def test_indexed_text_hash_handles_html_entities_and_escaped_backslashes():
    local_md = (
        "- **Summary:** The S&amp;P 500 &#8216;rally&#8217; &nbsp;&nbsp; &#8220;steady&#8221; &#8211; more&#8230; &zwnj;\n"
        "```json\n"
        '{"store_path": "C:\\\\ChinoDoc\\\\Projects\\\\digest_store.json", "spread_bps": 287.5}\n'
        "```\n"
    )
    remote_dom_text = (
        "Summary:\n\n The S&P 500 ‘rally’  “steady” – more… \u200c\n\n"
        "json\n\n"
        '{"store_path": "C:\\ChinoDoc\\Projects\\digest_store.json", "spread_bps": 287.5}\n'
    )
    assert pipeline._indexed_text_hash(local_md) == pipeline._indexed_text_hash(remote_dom_text)
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("287.5", "287.6")
    )
    assert pipeline._indexed_text_hash(local_md) != pipeline._indexed_text_hash(
        remote_dom_text.replace("S&P 500", "S&P 400")
    )


@pytest.mark.asyncio
async def test_verify_readback_aborts_early_on_persistent_non_empty_mismatch(research_bundle, remote):
    bundle, content = research_bundle
    remote.return_content = content.replace("0.00%", "99.99%")
    result = await pipeline.run_research_export_pipeline(
        bundle, "exp-fast-fail", poll_attempts=90, poll_interval=0.0,
    )
    assert result["status"] == "failed"
    assert remote.calls.count("source_get_content") == 3

