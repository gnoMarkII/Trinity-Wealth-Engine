"""Equity NotebookLM Bundle Builder — Assembles frozen research bundle on disk.

Hexagonal Architecture Invariant:
Implements EquityExportBundlePort. Operates as a driven adapter in tools/ compiling
an EquityCorpusSnapshot into atomic markdown files, inventory, and corpus snapshot.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from tools._atomic_io import _atomic_write_to
from tools.content.notebooklm.source_bundle import (
    EXPORT_FORMAT_VERSION, MAX_SOURCE_BYTES, MAX_SOURCE_WORDS, partition_sources,
)
from typing import Any, Dict, List, Optional, Tuple

from application.equity.notebooklm_export_ports import (
    EquityCorpusSnapshot,
    EquityExportBundlePort,
)
from tools.market.notebooklm.analysis import format_historical_analyses, format_latest_analysis
from tools.market.notebooklm.context import format_research_guide
from tools.market.notebooklm.financials import (
    format_earnings_calls,
    format_financials,
    format_insider_ownership,
)
from tools.market.notebooklm.market import (
    format_market_derivatives,
    format_news_and_references,
    format_price_and_notes,
    format_structured_appendix,
)


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _semantic_payload(snapshot: EquityCorpusSnapshot) -> Dict[str, Any]:
    """What decides whether two bundles say the same."""
    semantic_payload = {
        "export_format_version": EXPORT_FORMAT_VERSION,
        "source_limits": {"max_words": MAX_SOURCE_WORDS, "max_bytes": MAX_SOURCE_BYTES},
        "ticker": snapshot.ticker,
        "market": snapshot.market,
        "latest_analysis": snapshot.latest_analysis,
        "historical_analyses": snapshot.historical_analyses,
        "financials": snapshot.financials,
        "sec_financials": snapshot.sec_financials,
        "sec_insider_trades": snapshot.sec_insider_trades,
        "insider_filings": snapshot.insider_filings,
        "insider_db": snapshot.insider_db,
        "earnings_calls": snapshot.earnings_calls,
        "news": snapshot.news,
        "youtube_mentions": snapshot.youtube_mentions,
        "options_chain": snapshot.options_chain,
        "max_pain": snapshot.max_pain,
        "consensus": snapshot.consensus,
        "analyst_context": snapshot.analyst_context,
        "valuation_targets": snapshot.valuation_targets,
        "ohlcv_summary": snapshot.ohlcv_summary,
        "notes": snapshot.notes,
        "analysis_note_content": snapshot.analysis_note_content,
        "portfolio_holding": snapshot.portfolio_holding,
        "holding_advisory": snapshot.holding_advisory,
        "watchlist_item": snapshot.watchlist_item,
        "active_thesis": snapshot.active_thesis,
        "thesis_pending_exceptions": snapshot.thesis_pending_exceptions,
        "position_review": snapshot.position_review,
        "promise_scores": snapshot.promise_scores,
        "cyclical_business": snapshot.cyclical_business,
        "put_call_ratios": snapshot.put_call_ratios,
        "portfolio_overview": snapshot.portfolio_overview,
        "investor_essence_context": snapshot.investor_essence_context,
        "macro_context": snapshot.macro_context,
        "daily_digest": snapshot.daily_digest,
        "weekly_digest": snapshot.weekly_digest,
        "thesis_history": snapshot.thesis_history,
        "pit_ledger": snapshot.pit_ledger,
        "dcf_evaluations": snapshot.dcf_evaluations,
        "estimate_records": snapshot.estimate_records,
        "catalyst_ledger": snapshot.catalyst_ledger,
        "roundtable_sessions": snapshot.roundtable_sessions,
        "earnings_call_runs": snapshot.earnings_call_runs,
        "raw_transcripts": snapshot.raw_transcripts,
        "finra_shortvol": snapshot.finra_shortvol,
    }
    return semantic_payload


def _corpus_data(snapshot: EquityCorpusSnapshot, content_hash: str) -> Dict[str, Any]:
    """Everything of the snapshot, for corpus.json."""
    corpus_data = {
        "ticker": snapshot.ticker,
        "market": snapshot.market,
        "snapshot_at": snapshot.snapshot_at,
        "content_hash": content_hash,
        "latest_analysis": snapshot.latest_analysis,
        "historical_analyses": snapshot.historical_analyses,
        "financials": snapshot.financials,
        "sec_financials": snapshot.sec_financials,
        "sec_insider_trades": snapshot.sec_insider_trades,
        "insider_filings": snapshot.insider_filings,
        "insider_db": snapshot.insider_db,
        "earnings_calls": snapshot.earnings_calls,
        "news": snapshot.news,
        "youtube_mentions": snapshot.youtube_mentions,
        "options_chain": snapshot.options_chain,
        "max_pain": snapshot.max_pain,
        "consensus": snapshot.consensus,
        "analyst_context": snapshot.analyst_context,
        "valuation_targets": snapshot.valuation_targets,
        "ohlcv_summary": snapshot.ohlcv_summary,
        "notes": snapshot.notes,
        "analysis_note_content": snapshot.analysis_note_content,
        "portfolio_holding": snapshot.portfolio_holding,
        "holding_advisory": snapshot.holding_advisory,
        "watchlist_item": snapshot.watchlist_item,
        "active_thesis": snapshot.active_thesis,
        "thesis_pending_exceptions": snapshot.thesis_pending_exceptions,
        "position_review": snapshot.position_review,
        "promise_scores": snapshot.promise_scores,
        "cyclical_business": snapshot.cyclical_business,
        "put_call_ratios": snapshot.put_call_ratios,
        "portfolio_overview": snapshot.portfolio_overview,
        "investor_essence_context": snapshot.investor_essence_context,
        "macro_context": snapshot.macro_context,
        "daily_digest": snapshot.daily_digest,
        "weekly_digest": snapshot.weekly_digest,
        "thesis_history": snapshot.thesis_history,
        "pit_ledger": snapshot.pit_ledger,
        "dcf_evaluations": snapshot.dcf_evaluations,
        "estimate_records": snapshot.estimate_records,
        "catalyst_ledger": snapshot.catalyst_ledger,
        "roundtable_sessions": snapshot.roundtable_sessions,
        "earnings_call_runs": snapshot.earnings_call_runs,
        "raw_transcripts": snapshot.raw_transcripts,
        "finra_shortvol": snapshot.finra_shortvol,
        "metadata": snapshot.metadata,
    }
    return corpus_data


def _inventory(
    export_id: str, snapshot: EquityCorpusSnapshot, source_inventory: List[Dict[str, Any]], bundle_files_hash: str,
    content_hash: str,
) -> Dict[str, Any]:
    """What the bundle holds, for inventory.json."""
    inventory: Dict[str, Any] = {
        "export_id": export_id,
        "ticker": snapshot.ticker,
        "market": snapshot.market,
        "snapshot_at": snapshot.snapshot_at,
        "content_hash": content_hash,
        "bundle_files_hash": bundle_files_hash,
        "export_format_version": EXPORT_FORMAT_VERSION,
        "total_sources": len(source_inventory),
        "sources": source_inventory,
        "counts": snapshot.metadata.get("counts", {}),
        "warnings": snapshot.metadata.get("warnings", []),
        "has_latest_analysis": snapshot.metadata.get(
            "has_latest_analysis", bool(snapshot.latest_analysis)
        ),
        "has_financials": snapshot.metadata.get(
            "has_financials",
            bool(snapshot.financials or snapshot.sec_financials),
        ),
        "has_sec_filings": snapshot.metadata.get(
            "has_sec_filings",
            bool(snapshot.sec_financials or snapshot.metadata.get("has_sec_data")),
        ),
        "has_insider_trades": snapshot.metadata.get(
            "has_insider_trades",
            bool(
                snapshot.sec_insider_trades
                or snapshot.insider_db
                or snapshot.metadata.get("has_sec_data")
            ),
        ),
        "has_sec_data": snapshot.metadata.get("has_sec_data", False),
        "has_options_data": snapshot.metadata.get("has_options_data", False),
        "has_portfolio_holding": snapshot.metadata.get("has_portfolio_holding", False),
        "has_active_thesis": snapshot.metadata.get(
            "has_active_thesis", bool(snapshot.active_thesis)
        ),
        "has_position_review": snapshot.metadata.get(
            "has_position_review", bool(snapshot.position_review)
        ),
        "has_promise_scores": snapshot.metadata.get(
            "has_promise_scores", bool(snapshot.promise_scores)
        ),
        "has_put_call_ratios": snapshot.metadata.get(
            "has_put_call_ratios", bool(snapshot.put_call_ratios)
        ),
        "has_consensus": snapshot.metadata.get(
            "has_consensus", bool(snapshot.consensus)
        ),
        "has_portfolio_overview": snapshot.metadata.get(
            "has_portfolio_overview", bool(snapshot.portfolio_overview)
        ),
        "has_investor_essence": snapshot.metadata.get(
            "has_investor_essence", bool(snapshot.investor_essence_context)
        ),
        "has_macro_context": snapshot.metadata.get(
            "has_macro_context", bool(snapshot.macro_context)
        ),
        "has_daily_digest": snapshot.metadata.get(
            "has_daily_digest", bool(snapshot.daily_digest)
        ),
        "has_weekly_digest": snapshot.metadata.get(
            "has_weekly_digest", bool(snapshot.weekly_digest)
        ),
        "has_pit_ledger": snapshot.metadata.get(
            "has_pit_ledger", bool(snapshot.pit_ledger)
        ),
        "has_roundtable_sessions": snapshot.metadata.get(
            "has_roundtable_sessions", bool(snapshot.roundtable_sessions)
        ),
        "has_finra_shortvol": snapshot.metadata.get(
            "has_finra_shortvol", bool(snapshot.finra_shortvol)
        ),
        "has_raw_transcripts": snapshot.metadata.get(
            "has_raw_transcripts", bool(snapshot.raw_transcripts)
        ),
        "has_catalyst_ledger": snapshot.metadata.get(
            "has_catalyst_ledger", bool(snapshot.catalyst_ledger)
        ),
        "has_thesis_history": snapshot.metadata.get(
            "has_thesis_history", bool(snapshot.thesis_history)
        ),
        "has_dcf_evaluations": snapshot.metadata.get(
            "has_dcf_evaluations", bool(snapshot.dcf_evaluations)
        ),
        "has_estimate_records": snapshot.metadata.get(
            "has_estimate_records", bool(snapshot.estimate_records)
        ),
        "has_earnings_call_runs": snapshot.metadata.get(
            "has_earnings_call_runs", bool(snapshot.earnings_call_runs)
        ),
        "has_analyst_context": snapshot.metadata.get(
            "has_analyst_context", bool(snapshot.analyst_context)
        ),
        "has_holding_advisory": snapshot.metadata.get(
            "has_holding_advisory", bool(snapshot.holding_advisory)
        ),
        "has_watchlist_item": snapshot.metadata.get(
            "has_watchlist_item", bool(snapshot.watchlist_item)
        ),
    }
    return inventory


class EquityExportBundleBuilder(EquityExportBundlePort):
    """Builds and seals a deterministic frozen equity export bundle on disk."""

    def __init__(self, export_root: Optional[Path] = None) -> None:
        configured = (
            export_root
            or os.getenv("EQUITY_NOTEBOOKLM_EXPORT_DIR")
            or "data/notebooklm_equity_exports"
        )
        self._export_root = Path(configured).resolve()

    @property
    def export_root(self) -> Path:
        return self._export_root

    def build_bundle(
        self, export_id: str, snapshot: EquityCorpusSnapshot
    ) -> Tuple[Path, str, Dict[str, Any]]:
        bundle_dir = self._export_root / export_id
        sources_dir = bundle_dir / "sources"
        sources_dir.mkdir(parents=True, exist_ok=True)

        # 1. Generate text for each part
        parts: List[Tuple[str, str, str]] = [
            ("00-research-guide.md", "Research Guide & Inventory", format_research_guide(snapshot)),
            ("01-latest-analysis.md", f"{snapshot.ticker} Investment Thesis & Scorecard", format_latest_analysis(snapshot)),
            ("02-analysis-history.md", f"{snapshot.ticker} Historical Analyses", format_historical_analyses(snapshot)),
            ("03-financials.md", f"{snapshot.ticker} Financials & Filings", format_financials(snapshot)),
            ("04-insider-ownership.md", f"{snapshot.ticker} Insider & Ownership", format_insider_ownership(snapshot)),
            ("05-earnings-calls.md", f"{snapshot.ticker} Earnings Calls", format_earnings_calls(snapshot)),
            ("06-news.md", f"{snapshot.ticker} Curated News", format_news_and_references(snapshot)),
            ("07-market-derivatives.md", f"{snapshot.ticker} Options & Derivatives", format_market_derivatives(snapshot)),
            ("08-price-and-notes.md", f"{snapshot.ticker} Market Price & User Notes", format_price_and_notes(snapshot)),
            ("09-structured-appendix.md", f"{snapshot.ticker} Structured Appendix", format_structured_appendix(snapshot)),
        ]

        source_inventory: List[Dict[str, Any]] = []

        # 2. Write markdown files and compute cumulative rendered files hash
        files_hasher = hashlib.sha256()
        for filename, title, content in partition_sources(parts):
            file_path = sources_dir / filename
            content_bytes = content.encode("utf-8")
            _atomic_write_to(file_path, content)

            file_hash = _compute_sha256(content_bytes)
            files_hasher.update(filename.encode("utf-8"))
            files_hasher.update(file_hash.encode("utf-8"))

            source_inventory.append({
                "file_name": filename,
                "relative_path": f"sources/{filename}",
                "title": title,
                "size_bytes": len(content_bytes),
                "word_count": len(content.split()),
                "sha256": file_hash,
            })

        bundle_files_hash = files_hasher.hexdigest()

        # Semantic data hash independent of fleeting snapshot timestamp
        semantic_payload = _semantic_payload(snapshot)
        content_hash = hashlib.sha256(
            json.dumps(semantic_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        # 3. Write corpus.json
        corpus_data = _corpus_data(snapshot, content_hash)
        corpus_path = bundle_dir / "corpus.json"
        _atomic_write_to(corpus_path, json.dumps(corpus_data, indent=2, default=str))

        # 4. Write inventory.json
        inventory = _inventory(export_id, snapshot, source_inventory, bundle_files_hash, content_hash)
        inventory_path = bundle_dir / "inventory.json"
        _atomic_write_to(inventory_path, json.dumps(inventory, indent=2, default=str))

        return bundle_dir, content_hash, inventory

    def cleanup_bundle(
        self, bundle_dir: Path, keep_manifest_path: Optional[str] = None
    ) -> None:
        """Delete a duplicate provisional bundle directory unless it matches keep_manifest_path."""
        import shutil

        try:
            existing_dir = Path(keep_manifest_path).parent if keep_manifest_path else None
            if bundle_dir and bundle_dir.is_dir() and existing_dir != bundle_dir:
                shutil.rmtree(bundle_dir, ignore_errors=True)
        except Exception:
            pass

    def read_manifest(self, manifest_path: str) -> Optional[Dict[str, Any]]:
        """Read and parse manifest.json from disk, returning None if unavailable."""
        if not manifest_path:
            return None
        manifest_file = Path(manifest_path)
        if not manifest_file.is_file():
            return None
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def resolve_bundle_dir(self, manifest_path: Optional[str]) -> Optional[Path]:
        """Verify and return the bundle directory for manifest_path, or None if missing."""
        if not manifest_path:
            return None
        bundle_dir = Path(manifest_path).parent
        return bundle_dir if bundle_dir.is_dir() else None
