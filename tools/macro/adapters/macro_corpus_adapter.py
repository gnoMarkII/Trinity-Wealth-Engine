"""Macro Corpus Adapter — Concrete reader for all retained Macro knowledge and observables.

Hexagonal Architecture Invariant:
Implements MacroCorpusReaderPort. Operates as a driven adapter in tools/ reading
from the Obsidian Vault, sqlite note catalog, in-memory terminal cache, and runtime files.
Does NOT invoke upstream network providers or trigger background jobs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

from application.knowledge.ports import NoteCatalogPort
from application.macro.notebooklm_export_ports import (
    MacroCorpusReaderPort,
    MacroCorpusSnapshot,
)
from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter, resolve_catalog_path
from tools.archivist.vault_paths import VaultPaths
from tools.macro.adapters.strategy_vault_adapter import StrategyVaultAdapter
from tools.macro.adapters.news_funnel_store_adapter import NewsFunnelStoreAdapter
from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache, serialize_cache_object
from tools.market.terminal_v2.bootstrap import get_shared_market_cache


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class MacroCorpusAdapter(MacroCorpusReaderPort):
    """Gathers the comprehensive Macro dataset from vault, catalog, and caches."""

    def __init__(
        self,
        vault_path: Optional[Path] = None,
        hard_data_path: Optional[Path] = None,
        sector_dir: Optional[Path] = None,
        shared_cache: Optional[ThreadSafeTTLCache] = None,
        catalog: Optional[NoteCatalogPort] = None,
        digest_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        weekly_digest_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        digest_history_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        cache_warmer: Optional[Callable[[], None]] = None,
        hard_data_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        configured_vault = vault_path or os.getenv("OBSIDIAN_VAULT_PATH") or "./memories"
        self._vault_path = Path(configured_vault).resolve()
        self._hard_data_path = (
            Path(hard_data_path).resolve()
            if hard_data_path
            else Path("data/macro/thailand/official_hard_data.json").resolve()
        )
        if sector_dir:
            self._sector_dir = Path(sector_dir).resolve()
        elif os.getenv("SECTOR_ROTATION_RUNTIME_DIR"):
            self._sector_dir = Path(os.environ["SECTOR_ROTATION_RUNTIME_DIR"]).resolve()
        else:
            from tools.archivist.runtime_layout import runtime_root_for

            vault_rt_sector = (runtime_root_for(self._vault_path, create=False) / "sector_rotation").resolve()
            self._sector_dir = vault_rt_sector
        self._shared_cache = shared_cache or get_shared_market_cache()
        self._catalog = catalog
        self._digest_provider = digest_provider
        self._weekly_digest_provider = weekly_digest_provider
        self._digest_history_provider = digest_history_provider
        self._cache_warmer = cache_warmer
        self._hard_data_provider = hard_data_provider

    @property
    def vault_path(self) -> Path:
        return self._vault_path

    def _get_catalog(self) -> Optional[NoteCatalogPort]:
        if self._catalog is not None:
            return self._catalog
        try:
            cat_path = resolve_catalog_path(self._vault_path, require_exists=True)
            if cat_path.is_file():
                self._catalog = SqliteNoteCatalogAdapter(db_path=cat_path, vault_root=self._vault_path, read_only=True)
                return self._catalog
        except Exception:
            pass
        return None

    def capture_snapshot(self) -> MacroCorpusSnapshot:
        snapshot_at = _utc_now_iso()
        warnings: List[str] = []

        # 1. Latest Strategy Report & Evidence
        strategy_adapter = StrategyVaultAdapter(self._vault_path, v2_only=True)
        latest_report: Optional[Dict[str, Any]] = None
        strategy_report_id: Optional[str] = None
        try:
            latest_report = strategy_adapter.latest()
            strategy_report_id = str(
                latest_report.get("strategy_report_id")
                or latest_report.get("report_id")
                or latest_report.get("snapshot_id")
                or ""
            )
        except FileNotFoundError:
            warnings.append("No active Macro Strategy report found in vault")
        except Exception as exc:
            warnings.append(f"Failed to read latest Macro Strategy report: {exc}")

        # 2. Historical Macro Strategy Reports (retained sidecars)
        historical_reports = self._read_historical_reports(latest_report_id=strategy_report_id, warnings=warnings)

        # 3. Knowledge Catalog Notes (regional snapshots, country notes, global analysis)
        catalog_notes = self._read_catalog_macro_notes(warnings=warnings)

        # 4. Indicator Series (all series referenced in dashboard or latest report + catalog on disk)
        indicator_series = self._read_indicator_series(strategy_adapter, latest_report, historical_reports, warnings=warnings)

        # 5. Market Observables (warm live feeds into shared cache when warmer is wired, then snapshot)
        if callable(self._cache_warmer):
            try:
                self._cache_warmer()
            except Exception as exc:
                warnings.append(f"Live market observables warm-up encountered an error: {exc}")
        market_observables = self._capture_market_observables()

        # 6. Thailand Hard Data
        thailand_hard_data = self._read_thailand_hard_data(warnings=warnings)

        # 7. Sector Rotation Snapshots
        sector_rotation = self._read_sector_rotation(warnings=warnings)

        # 8. Macro News Funnel
        news_funnel = self._read_news_funnel(warnings=warnings)

        # 9. Daily & Weekly Intelligence Digests (@Digest)
        daily_digest = self._read_digest_payload(self._digest_provider, "daily digest", warnings)
        weekly_digest = self._read_digest_payload(self._weekly_digest_provider, "weekly digest", warnings)
        digest_history = (
            self._read_digest_payload(self._digest_history_provider, "digest history", warnings)
            if self._digest_history_provider is not None
            else self._read_digest_history_from_store(warnings=warnings)
        )

        # 10. Additional Vault Contexts (NarrativeContext, Strategy Markdown Reports, Vault Observables Archive)
        narrative_contexts = self._read_narrative_contexts(warnings=warnings)
        strategy_markdown_reports = self._read_strategy_markdown_reports(warnings=warnings)
        vault_observables_snapshots = self._read_vault_observables_snapshots(warnings=warnings)

        # Metadata & Inventory summary
        metadata = {
            "snapshot_at": snapshot_at,
            "vault_path": str(self._vault_path),
            "counts": {
                "latest_report_present": latest_report is not None,
                "historical_reports": len(historical_reports),
                "catalog_notes": len(catalog_notes),
                "indicator_series": len(indicator_series),
                "market_observables_cached": sum(
                    1
                    for v in market_observables.values()
                    if isinstance(v, dict) and str(v.get("status", "")).startswith("cached")
                ),
                "market_observables_total": len(market_observables),
                "thailand_hard_data_present": thailand_hard_data is not None,
                "sector_rotation_present": sector_rotation is not None,
                "news_pending": len(news_funnel.get("pending", [])),
                "news_filtered": len(news_funnel.get("filtered", [])),
                "news_synthesized": len(news_funnel.get("synthesized", [])),
                "news_raw_candidates": len(news_funnel.get("raw_candidates", [])),
                "daily_digest_present": daily_digest is not None,
                "daily_digest_items": len((daily_digest or {}).get("items") or []),
                "daily_digest_youtube": len((daily_digest or {}).get("youtube_highlights") or []),
                "weekly_digest_present": weekly_digest is not None,
                "weekly_digest_items": len((weekly_digest or {}).get("items") or []),
                "weekly_digest_youtube": len((weekly_digest or {}).get("youtube_highlights") or []),
                "narrative_contexts": len(narrative_contexts),
                "strategy_markdown_reports": len(strategy_markdown_reports),
                "vault_observables_snapshots": len(vault_observables_snapshots),
            },
            "warnings": warnings,
        }

        return MacroCorpusSnapshot(
            snapshot_at=snapshot_at,
            strategy_report_id=strategy_report_id,
            latest_report=latest_report,
            historical_reports=historical_reports,
            catalog_notes=catalog_notes,
            indicator_series=indicator_series,
            market_observables=market_observables,
            thailand_hard_data=thailand_hard_data,
            sector_rotation=sector_rotation,
            news_funnel=news_funnel,
            daily_digest=daily_digest,
            weekly_digest=weekly_digest,
            narrative_contexts=narrative_contexts,
            strategy_markdown_reports=strategy_markdown_reports,
            digest_history=digest_history,
            vault_observables_snapshots=vault_observables_snapshots,
            metadata=metadata,
        )

    @staticmethod
    def _read_digest_payload(
        provider: Optional[Callable[[], Optional[Dict[str, Any]]]],
        label: str,
        warnings: List[str],
    ) -> Optional[Dict[str, Any]]:
        if provider is None:
            return None
        try:
            raw = provider()
            return raw if isinstance(raw, dict) else None
        except Exception as exc:
            warnings.append(f"Failed to read {label}: {exc}")
            return None

    def _read_historical_reports(
        self,
        latest_report_id: Optional[str],
        warnings: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        if latest_report_id:
            seen_ids.add(latest_report_id)

        candidate_dirs = [
            self._vault_path / "30_Knowledge_Base" / "Macroeconomics" / "Strategies",
        ]
        candidates: List[Path] = []
        for cdir in candidate_dirs:
            if cdir.exists():
                # C02: Use rglob to discover partitioned reports (e.g. Strategies/YYYY/MM/)
                candidates.extend(
                    p for p in cdir.rglob("Macro_Strategy_Direction_*.json")
                    if "Revisions" not in p.parts and ".trash" not in p.parts
                )

        def _sort_key(p: Path) -> tuple[str, str]:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return (str(data.get("evaluated_at", ""))[:10], p.name)
            except Exception:
                return ("", p.name)

        candidates.sort(key=_sort_key, reverse=True)
        for path in candidates:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                rid = str(data.get("strategy_report_id") or data.get("report_id") or path.stem)
                snap_id = str(data.get("snapshot_id") or "")
                if rid in seen_ids or path.stem in seen_ids or (snap_id and snap_id in seen_ids):
                    continue
                seen_ids.add(rid)
                seen_ids.add(path.stem)
                if snap_id:
                    seen_ids.add(snap_id)
                data["_file_origin"] = path.name
                data["_file_relative"] = path.relative_to(self._vault_path).as_posix()
                if not data.get("strategy_report_id"):
                    data["strategy_report_id"] = rid
                if not data.get("report_id"):
                    data["report_id"] = rid
                results.append(data)
            except Exception as exc:
                if warnings is not None:
                    warnings.append(f"Failed to read historical macro report {path.name}: {exc}")
                continue
        return results

    def _read_catalog_macro_notes(self, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        catalog = self._get_catalog()
        notes: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()

        if catalog is not None:
            entity_types = [
                "macro_snapshot",
                "macro_country",
                "macro_global",
                "macro_regional",
                "macro_event",
                "macro_strategy",
            ]
            for etype in entity_types:
                offset = 0
                page_size = 100
                while True:
                    batch = catalog.find_notes(entity_type=etype, limit=page_size, offset=offset)
                    if not batch:
                        break
                    for entry in batch:
                        relative = Path(entry.relative_path)
                        macro_root = self._vault_path / "30_Knowledge_Base" / "Macroeconomics"
                        candidate = (self._vault_path / relative).resolve()
                        if not candidate.is_relative_to(macro_root) or any(part in {"Revisions", ".trash"} for part in relative.parts):
                            continue
                        if entry.relative_path in seen_paths:
                            continue
                        seen_paths.add(entry.relative_path)
                        note_dict: Dict[str, Any] = {
                            "note_id": entry.note_id,
                            "title": entry.title,
                            "entity_type": entry.entity_type,
                            "relative_path": entry.relative_path,
                            "date": entry.date,
                            "content_sha256": entry.content_sha256,
                        }
                        abs_path = self._vault_path / entry.relative_path
                        if abs_path.is_file():
                            try:
                                content = abs_path.read_text(encoding="utf-8")
                                note_dict["body_snippet"] = content[:3000]
                                note_dict["full_body"] = content
                            except Exception as exc:
                                if warnings is not None:
                                    warnings.append(f"Failed to read catalog note {entry.relative_path}: {exc}")
                                note_dict["body_snippet"] = ""
                                note_dict["full_body"] = ""
                        notes.append(note_dict)
                    if len(batch) < page_size:
                        break
                    offset += len(batch)

        # Merge filesystem macro markdown files (catches stub baselines & unindexed/post-index files)
        for disk_note in self._scan_vault_macro_notes_fallback(warnings=warnings):
            rel = disk_note.get("relative_path")
            if rel and rel not in seen_paths:
                seen_paths.add(rel)
                notes.append(disk_note)

        return notes

    @staticmethod
    def _parse_frontmatter(content: str) -> Dict[str, Any]:
        fm_match = re.match(r"\A\ufeff?---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|\Z)", content)
        if not fm_match or yaml is None:
            return {}
        try:
            parsed = yaml.safe_load(fm_match.group(1))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _scan_vault_macro_notes_fallback(self, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        notes: List[Dict[str, Any]] = []
        scan_dirs = [
            self._vault_path / "30_Knowledge_Base" / "Macroeconomics",
        ]
        seen_rel: set[str] = set()

        for base_dir in scan_dirs:
            if not base_dir.exists():
                continue
            for md_file in sorted(base_dir.rglob("*.md")):
                if "Revisions" in md_file.parts or ".trash" in md_file.parts:
                    continue
                try:
                    rel = md_file.relative_to(self._vault_path).as_posix()
                    if rel in seen_rel:
                        continue
                    seen_rel.add(rel)
                    content = md_file.read_text(encoding="utf-8")
                    fm = self._parse_frontmatter(content)
                    sha = fm.get("content_sha256") or hashlib.sha256(content.encode("utf-8")).hexdigest()
                    note_date = fm.get("date")
                    notes.append({
                        "note_id": str(fm.get("note_id") or md_file.stem),
                        "title": str(fm.get("title") or md_file.stem),
                        "entity_type": str(fm.get("entity_type") or fm.get("document_role") or "macro_note"),
                        "relative_path": rel,
                        "date": str(note_date)[:10] if note_date else None,
                        "content_sha256": str(sha),
                        "body_snippet": content[:3000],
                        "full_body": content,
                    })
                except Exception as exc:
                    if warnings is not None:
                        warnings.append(f"Failed to scan macro note {md_file.name}: {exc}")
                    continue
        return notes

    def _read_indicator_series(
        self,
        strategy_adapter: StrategyVaultAdapter,
        latest_report: Optional[Dict[str, Any]],
        historical_reports: Optional[List[Dict[str, Any]]] = None,
        warnings: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Read all retained V2 points, including partitioned files and vintages.

        V1 is deliberately excluded. Identical points are deduplicated; different
        values on the same observation date remain separate retained vintages.
        """
        series_dir = self._vault_path / "30_Knowledge_Base" / "Macroeconomics" / "Indicator_Series"
        indexed: Dict[str, Dict[str, Any]] = {}
        point_keys: Dict[str, set[str]] = {}
        for path in sorted(series_dir.rglob("*.json")):
            if any(part in {"Revisions", ".trash"} for part in path.parts):
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("points", []), list):
                    raise ValueError("Expected an indicator object with a points list")
                key = str(payload.get("series_key") or path.stem).strip().lower()
                if not key:
                    raise ValueError("Missing indicator series key")
                entry = indexed.setdefault(key, {
                    "indicator_id": payload.get("indicator_id") or key,
                    "series_key": key, "label": payload.get("label") or key,
                    "unit": payload.get("unit") or "", "points": [], "retained_sources": [],
                })
                entry["retained_sources"].append({
                    "relative_path": path.relative_to(self._vault_path).as_posix(),
                    "payload": payload,
                })
                seen_points = point_keys.setdefault(key, set())
                for point in payload.get("points", []):
                    fingerprint = json.dumps(point, sort_keys=True, ensure_ascii=False)
                    if fingerprint not in seen_points:
                        seen_points.add(fingerprint)
                        entry["points"].append(point)
            except Exception as exc:
                if warnings is not None:
                    warnings.append(f"Failed to read V2 indicator series {path.name}: {exc}")

        results: List[Dict[str, Any]] = []
        seen_series: set[str] = set()
        report_entries: List[tuple[Dict[str, Any], bool]] = []
        if latest_report:
            report_entries.append((latest_report, True))
        for hist_report in historical_reports or []:
            report_entries.append((hist_report, False))

        for report, is_latest in report_entries:
            for item in report.get("dashboard_indicators", []) or []:
                if not isinstance(item, dict):
                    continue
                key = str(item.get("series_key") or "").strip().lower()
                if not key or key in seen_series:
                    continue
                entry = indexed.get(key)
                if entry is None:
                    if not is_latest:
                        # Retired/pre-V2 indicator keys present only in older historical reports
                        # should not emit false-positive warnings when the current report is healthy.
                        continue
                    message = f"No retained Vault V2 indicator series found: {key}"
                    if warnings is not None:
                        warnings.append(message)
                    entry = {"series_key": key, "points": [], "error": message}
                seen_series.add(key)
                entry = dict(entry)
                for field in ("indicator_id", "label", "unit"):
                    entry[field] = item.get(field) or entry.get(field) or ("" if field == "unit" else key)
                results.append(entry)
        results.extend(entry for key, entry in indexed.items() if key not in seen_series)
        return results

    def _capture_market_observables(self) -> Dict[str, Any]:
        """C01: Capture read-only frozen snapshots of the 13 macro observables using actual provider cache keys."""
        # Maps logical name to priority list of cache keys used by terminal_v2 providers
        observable_key_candidates = {
            "us_yield_curve": ["treasury:yield_curve:latest"],
            "ofr_financial_stress": ["ofr:fsi:latest", "ofr:financial_stress"],
            "gold_cot": ["cftc:cot:disagg:088691", "cftc:cot:metals:gold"],
            "silver_cot": ["cftc:cot:disagg:084691", "cftc:cot:metals:silver"],
            "nyfed_rates": ["nyfed:rates:latest"],
            "finra_shortvol": ["finra:shortvol:latest"],
            "global_policy_rates": ["bis:policy_rates:latest", "bis:policy_rates"],
            "commodity_volatility": [
                "cboe:commodity_vol:OVX",
                "cboe:commodity_vol:GVZ",
                "cboe:commodity_vol:VXSLV",
                "cboe:volatility:OVX",
            ],
            "treasury_auction_10y": [
                "treasury:auction_history:Note:10-Year:15",
                "treasury:auction:Note:10-Year",
            ],
            "treasury_auction_13w": [
                "treasury:auction_history:Bill:13-Week:15",
                "treasury:auction:Bill:13-Week",
            ],
            "treasury_recent_auctions": ["treasury:auctions:10"],
            "us_national_debt": [
                "treasury:debt:30",
                "treasury:debt:5",
                "treasury:debt:1",
                "treasury:debt:limit_30",
            ],
            "thai_investor_flow": ["settrade:flow:SET", "settrade:investor_flow:SET"],
            "thai_retail_gold": ["goldtraders:retail:quote", "goldtraders:retail_gold"],
            "thai_market_valuation": ["settrade:stats:SET", "settrade:valuation:SET"],
            "thai_market_breadth": ["settrade:breadth:SET"],
            "thaibma_gov_curve": ["thaibma:gov_curve:latest"],
            "mof_th_public_debt": ["mof_th:public_debt:latest"],
            "sec_th_mf_port": ["sec_th:mf_port:latest"],
            "sec_th_bond_stats": ["sec_th:bond_stats:latest"],
            "sec_th_bond_issuance": ["sec_th:bond_issuance:latest"],
            "sec_th_industry_cap_set": ["sec_th:industry_market_cap:SET:latest"],
            "crypto_macro_liquidity": [
                "macro:crypto_liquidity",
                "crypto:benchmark:btc",
                "defillama:stablecoin:supply",
                "farside:etf:BTC",
                "sosovalue:etf:BTC",
                "farside:etf:btc",
                "sosovalue:etf:btc",
            ],
            "btc_spot_etf_flows": [
                "farside:etf:BTC",
                "sosovalue:etf:BTC",
                "farside:etf:btc",
                "sosovalue:etf:btc",
            ],
            "eth_spot_etf_flows": [
                "farside:etf:ETH",
                "sosovalue:etf:ETH",
                "farside:etf:eth",
                "sosovalue:etf:eth",
            ],
        }

        cache_keys: List[str] = []
        if hasattr(self._shared_cache, "snapshot_entries"):
            try:
                cache_keys = sorted(self._shared_cache.snapshot_entries().keys())
            except Exception:
                cache_keys = []

        results: Dict[str, Any] = {}
        for logical_name, candidates in observable_key_candidates.items():
            eff_candidates = list(candidates)
            if logical_name == "us_national_debt":
                for ck in cache_keys:
                    if ck.startswith("treasury:debt:") and ck not in eff_candidates:
                        eff_candidates.append(ck)
            found_entries = self._peek_cache_entries(eff_candidates)
            if not found_entries:
                results[logical_name] = {
                    "cache_key": candidates[0],
                    "status": "missing",
                    "reason": f"No cache entries found for candidate keys: {eff_candidates}",
                }
            else:
                results[logical_name] = self._build_cached_observable(found_entries, default_key=candidates[0])

        # Additional optional observables included when cached (extended CFTC metals, Thai MAI venue)
        optional_key_candidates = {
            "copper_cot": ["cftc:cot:disagg:085692"],
            "platinum_cot": ["cftc:cot:disagg:076651"],
            "thai_investor_flow_mai": ["settrade:flow:MAI", "settrade:investor_flow:MAI"],
            "thai_market_valuation_mai": ["settrade:stats:MAI", "settrade:valuation:MAI"],
            "thai_market_breadth_mai": ["settrade:breadth:MAI"],
            "sec_th_industry_cap_mai": ["sec_th:industry_market_cap:MAI:latest"],
        }
        for logical_name, candidates in optional_key_candidates.items():
            found_entries = self._peek_cache_entries(candidates)
            if found_entries:
                results[logical_name] = self._build_cached_observable(found_entries, default_key=candidates[0])

        # Dynamic prefix observables (Polymarket predictions, FRED CSV macro series, Hyperliquid perps/mids)
        prefix_groups = {
            "polymarket_markets": ("polymarket:markets:",),
            "fred_macro_series": ("fred:csv:",),
            "hyperliquid_perps": ("hyperliquid:perps:", "hyperliquid:all_mids"),
        }

        for logical_name, prefixes in prefix_groups.items():
            matched_keys = [
                k for k in cache_keys if any(k == p or k.startswith(p) for p in prefixes)
            ]
            if not matched_keys:
                continue
            found_entries = self._peek_cache_entries(matched_keys)
            if found_entries:
                results[logical_name] = self._build_cached_observable(found_entries)

        return results

    def _peek_cache_entries(self, keys: List[str]) -> List[Dict[str, Any]]:
        found_entries: List[Dict[str, Any]] = []
        for cache_key in keys:
            peek_res = self._shared_cache.peek(cache_key)
            if peek_res is not None:
                found_entries.append({
                    "cache_key": cache_key,
                    "data": serialize_cache_object(copy.deepcopy(peek_res["data"])),
                    "cached_at": peek_res["cached_at"],
                    "is_expired": peek_res["is_expired"],
                })
        return found_entries

    @staticmethod
    def _build_cached_observable(
        found_entries: List[Dict[str, Any]],
        default_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        if len(found_entries) == 1:
            entry = found_entries[0]
            return {
                "cache_key": entry["cache_key"],
                "status": "cached",
                "data": entry["data"],
                "cached_at": entry["cached_at"],
                "is_expired": entry["is_expired"],
            }
        return {
            "cache_key": default_key or found_entries[0]["cache_key"],
            "status": "cached",
            "data": {entry["cache_key"]: entry["data"] for entry in found_entries},
            "cached_at": max(entry["cached_at"] for entry in found_entries),
            "is_expired": any(entry["is_expired"] for entry in found_entries),
            "components": [entry["cache_key"] for entry in found_entries],
        }

    def _read_thailand_hard_data(self, warnings: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        if callable(self._hard_data_provider):
            try:
                snap = self._hard_data_provider()
                if isinstance(snap, dict) and snap:
                    return snap
            except Exception as exc:
                if warnings is not None:
                    warnings.append(f"Failed to read Thailand hard data via service provider: {exc}")
        if not self._hard_data_path.is_file():
            return None
        try:
            return json.loads(self._hard_data_path.read_text(encoding="utf-8"))
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"Failed to read Thailand hard data: {exc}")
            return None

    def _read_sector_rotation(self, warnings: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        """Capture retained V2 runtime snapshots even when the state pointer is lost.

        This reader does not repair or write the original state or snapshot files.
        """
        state: Dict[str, Any] = {}
        state_error = "Sector rotation state file is missing"
        state_path = self._sector_dir / "state.json"
        if state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if not isinstance(state, dict):
                    raise ValueError("Expected a state object")
                state_error = "Sector rotation state has no valid latest snapshot pointer"
            except Exception as exc:
                state = {}
                state_error = f"Sector rotation state could not be read: {exc}"

        retained: List[Dict[str, Any]] = []
        for path in sorted((self._sector_dir / "snapshots").rglob("*.json")):
            if any(part in {"Revisions", ".trash"} for part in path.parts):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or not isinstance(raw.get("snapshot"), dict):
                    raise ValueError("Expected a sector snapshot envelope")
                retained.append({"snapshot_id": path.stem, "snapshot": raw["snapshot"],
                                 "evidence_ref": raw.get("evidence_ref"),
                                 "source_path": str(path.relative_to(self._sector_dir)).replace("\\", "/")})
            except Exception as exc:
                if warnings is not None:
                    warnings.append(f"Failed to read sector snapshot {path.name}: {exc}")
        retained.sort(key=lambda item: (str(item["snapshot"].get("as_of_date") or ""), item["snapshot_id"]), reverse=True)
        latest_id = state.get("latest_snapshot_id")
        latest = next((item for item in retained if item["snapshot_id"] == latest_id), None)
        recovered = bool(retained and latest is None)
        if recovered:
            latest = retained[0]
            if warnings is not None:
                warnings.append(f"{state_error}; recovered latest sector snapshot {latest['snapshot_id']} from retained V2 history")
        elif latest_id and latest is None and warnings is not None:
            warnings.append(f"Sector rotation latest snapshot is missing: {latest_id}")
        data: Dict[str, Any] = {"state": state, "historical_snapshots": retained,
                                "latest_snapshot_recovered": recovered}
        if latest:
            data.update(latest_snapshot=latest["snapshot"], snapshot=latest["snapshot"], evidence_ref=latest["evidence_ref"])
        return data if state or retained else None

    def _read_news_funnel(self, warnings: Optional[List[str]] = None) -> Dict[str, List[Dict[str, Any]]]:
        try:
            adapter = NewsFunnelStoreAdapter()
            synthesized = adapter.synthesized() if hasattr(adapter, "synthesized") else []
            raw_candidates = adapter.raw_candidates() if hasattr(adapter, "raw_candidates") else []
            return {
                "pending": adapter.pending(),
                "filtered": adapter.filtered(),
                "synthesized": synthesized,
                "raw_candidates": raw_candidates,
            }
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"Failed to read Macro news funnel: {exc}")
            return {"pending": [], "filtered": [], "synthesized": [], "raw_candidates": []}

    def _read_narrative_contexts(self, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Read saved NarrativeContext JSON snapshots under Macroeconomics/."""
        macro_dir = self._vault_path / "30_Knowledge_Base" / "Macroeconomics"
        if not macro_dir.exists():
            return []
        results: List[Dict[str, Any]] = []
        for jfile in sorted(macro_dir.rglob("NarrativeContext_*.json"), reverse=True):
            if "Revisions" in jfile.parts or ".trash" in jfile.parts:
                continue
            try:
                payload = json.loads(jfile.read_text(encoding="utf-8"))
                results.append({
                    "relative_path": jfile.relative_to(self._vault_path).as_posix(),
                    "file_name": jfile.name,
                    "data": payload,
                })
            except Exception as exc:
                if warnings is not None:
                    warnings.append(f"Failed to read narrative context {jfile.name}: {exc}")
                continue
        return results

    def _read_strategy_markdown_reports(self, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Read human-readable Macro Strategy Markdown reports without duplicating plain notes."""
        results: List[Dict[str, Any]] = []
        seen_rel: set[str] = set()
        for cdir in (
            self._vault_path / "30_Knowledge_Base" / "Macroeconomics" / "Strategies",
        ):
            if not cdir.exists():
                continue
            for md_file in sorted(cdir.rglob("*.md"), reverse=True):
                if "Revisions" in md_file.parts or ".trash" in md_file.parts:
                    continue
                try:
                    rel = md_file.relative_to(self._vault_path).as_posix()
                    if rel in seen_rel:
                        continue
                    seen_rel.add(rel)
                    content = md_file.read_text(encoding="utf-8")
                    results.append({
                        "file_name": md_file.name,
                        "relative_path": rel,
                        "content": content,
                    })
                except Exception as exc:
                    if warnings is not None:
                        warnings.append(f"Failed to read strategy markdown {md_file.name}: {exc}")
                    continue
        return results

    def _read_vault_observables_snapshots(self, warnings: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Read persisted Macro_Observables_Snapshot_*.json files from Daily_Snapshots."""
        snap_dir = self._vault_path / "30_Knowledge_Base" / "Macroeconomics" / "Daily_Snapshots"
        if not snap_dir.exists():
            return []
        results: List[Dict[str, Any]] = []
        for sfile in sorted(snap_dir.rglob("Macro_Observables_Snapshot_*.json"), reverse=True):
            if "Revisions" in sfile.parts or ".trash" in sfile.parts:
                continue
            try:
                raw = json.loads(sfile.read_text(encoding="utf-8"))
                results.append({
                    "file_name": sfile.name,
                    "relative_path": sfile.relative_to(self._vault_path).as_posix(),
                    "observables": raw,
                })
            except Exception as exc:
                if warnings is not None:
                    warnings.append(f"Failed to read observables snapshot {sfile.name}: {exc}")
                continue
        return results

    def _read_digest_history_from_store(self, warnings: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        """Read daily/weekly digest history and pre-LLM candidates from disk if store exists."""
        try:
            from tools.macro.digest_store import load_digest_store, resolve_digest_store_path

            candidate_paths: List[Path] = []
            env_digest = os.getenv("DIGEST_STORE_PATH")
            if env_digest:
                candidate_paths.append(Path(env_digest))
            candidate_paths.append(self._vault_path / "digest_store.json")
            candidate_paths.append(Path(resolve_digest_store_path()))

            seen_resolved: set[Path] = set()
            for candidate in candidate_paths:
                resolved = candidate.resolve()
                if resolved in seen_resolved or not resolved.is_file():
                    continue
                seen_resolved.add(resolved)
                state = load_digest_store(str(resolved))
                if not isinstance(state, dict):
                    continue
                daily_hist = state.get("daily_history") or {}
                weekly_hist = state.get("weekly_history") or {}
                news_cands = state.get("cached_news_candidates") or []
                yt_cands = state.get("cached_youtube_candidates") or []
                daily_news_cands = state.get("cached_daily_news_candidates") or []
                weekly_news_cands = state.get("cached_weekly_news_candidates") or []
                daily_yt_cands = state.get("cached_daily_youtube_candidates") or []
                weekly_yt_cands = state.get("cached_weekly_youtube_candidates") or []
                latest_daily = state.get("latest_daily")
                latest_weekly = state.get("latest_weekly")
                ticker_idx = state.get("ticker_intelligence_index") or {}
                if not any((
                    daily_hist, weekly_hist, news_cands, yt_cands,
                    daily_news_cands, weekly_news_cands, daily_yt_cands,
                    weekly_yt_cands, latest_daily, latest_weekly, ticker_idx,
                )):
                    continue
                return {
                    "store_path": str(resolved),
                    "latest_daily": latest_daily,
                    "daily_history_dates": sorted(daily_hist.keys(), reverse=True),
                    "daily_history": daily_hist,
                    "latest_weekly": latest_weekly,
                    "weekly_history_keys": sorted(weekly_hist.keys(), reverse=True),
                    "weekly_history": weekly_hist,
                    "cached_news_candidates": news_cands,
                    "cached_youtube_candidates": yt_cands,
                    "cached_daily_news_candidates": daily_news_cands,
                    "cached_weekly_news_candidates": weekly_news_cands,
                    "cached_daily_youtube_candidates": daily_yt_cands,
                    "cached_weekly_youtube_candidates": weekly_yt_cands,
                    "ticker_intelligence_index": ticker_idx,
                    "stale_dropped_count": state.get("stale_dropped_count", 0),
                    "last_candidates_fetched_at": state.get("last_candidates_fetched_at"),
                }
            return None
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"Failed to read digest history store: {exc}")
            return None
