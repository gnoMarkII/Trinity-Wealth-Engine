"""Everything stored about one stock that its NotebookLM export carries: holding, theses, valuations, calls."""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, List, Optional

from api.composition.entrance import wiring
from core.logger import get_logger

logger = get_logger(__name__)


def _get_portfolio_holding(sym: str):
    try:
        svc = wiring().get_portfolio_service()
        state = svc.get_structured_portfolio_state(refresh_prices=False)
        if not state or not getattr(state, "holdings", None):
            return None

        target_holding = None
        for h in state.holdings:
            if wiring()._match_ticker_symbol(str(getattr(h, "symbol", "")), sym):
                target_holding = h
                break

        if not target_holding or getattr(target_holding, "units", 0) <= 0:
            return wiring()._floatify({
                "is_held": False,
                "units": 0.0,
                "avg_cost": None,
                "current_price_thb": getattr(target_holding, "current_price_thb", None) if target_holding else None,
                "current_price_usd": getattr(target_holding, "current_price_usd", None) if target_holding else None,
                "unrealized_pnl_pct": None,
                "current_weight_pct": 0.0,
                "bucket_id": getattr(target_holding, "bucket_id", None) if target_holding else None,
                "company_name": getattr(target_holding, "company_name", None) if target_holding else None,
                "market_value_thb": 0.0,
                "position_action_hint": getattr(target_holding, "position_action_hint", None) if target_holding else None,
            })

        total_val = float(getattr(state.summary, "total_value_thb", 0.0) or 0.0) if state.summary else 0.0
        market_val = float(getattr(target_holding, "market_value_thb", 0.0) or 0.0)
        weight_pct = round((market_val / total_val * 100.0), 2) if total_val > 0 else 0.0
        avg_cost = getattr(target_holding, "avg_cost_usd", None) or getattr(target_holding, "avg_cost_thb", None)
        pnl_pct = getattr(target_holding, "unrealized_pnl_percent", None)

        return wiring()._floatify({
            "is_held": True,
            "units": float(getattr(target_holding, "units", 0.0)),
            "avg_cost": float(avg_cost) if avg_cost is not None else None,
            "current_price_thb": getattr(target_holding, "current_price_thb", None),
            "current_price_usd": getattr(target_holding, "current_price_usd", None),
            "fx_rate": getattr(target_holding, "fx_rate", None),
            "unrealized_pnl_pct": float(pnl_pct) if pnl_pct is not None else None,
            "current_weight_pct": float(weight_pct),
            "bucket_id": getattr(target_holding, "bucket_id", None),
            "company_name": getattr(target_holding, "company_name", None),
            "market_value_thb": float(market_val or 0.0),
            "accumulated_dividend_thb": getattr(target_holding, "accumulated_dividend_thb", None),
            "accumulated_dividend_native": getattr(target_holding, "accumulated_dividend_native", None),
            "upcoming_dividend_thb": getattr(target_holding, "upcoming_dividend_thb", None),
            "upcoming_dividend_native": getattr(target_holding, "upcoming_dividend_native", None),
            "dividend_rounds": [
                r.model_dump() if hasattr(r, "model_dump") else r
                for r in (getattr(target_holding, "dividend_rounds", None) or [])
            ],
            "dividend_source": getattr(target_holding, "dividend_source", None),
            "pe_ratio": getattr(target_holding, "pe_ratio", None),
            "eps": getattr(target_holding, "eps", None),
            "payout_ratio": getattr(target_holding, "payout_ratio", None),
            "market_cap_value": getattr(target_holding, "market_cap_value", None),
            "dividend_per_share": getattr(target_holding, "dividend_per_share", None),
            "dividend_yield": getattr(target_holding, "dividend_yield", None),
            "position_action_hint": getattr(target_holding, "position_action_hint", None),
        })
    except Exception as exc:
        logger.debug("Portfolio holding lookup failed for %s: %s", sym, exc)
        return None


def _to_export_dict(val: Any) -> Any:
    from enum import Enum
    if isinstance(val, Enum):
        return val.value
    if dataclasses.is_dataclass(val):
        return {k: _to_export_dict(v) for k, v in dataclasses.asdict(val).items()}
    if isinstance(val, dict):
        return {str(k): _to_export_dict(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_export_dict(v) for v in val]
    return val


def _parse_json_field(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except Exception:
            return raw
    return raw


def _extract_payload(item: Dict[str, Any]) -> Any:
    if item.get("payload") is not None:
        return item["payload"]
    if "payload_json" in item:
        return _parse_json_field(item.get("payload_json"))
    return item.get("payload")


def _read_thesis_history_snapshot(sym: str) -> List[Dict[str, Any]]:
    try:
        from tools.thesis.thesis_file_store import ThesisFileStore
        store = ThesisFileStore()
        out: List[Dict[str, Any]] = []
        seen_keys: set[tuple[str, Any]] = set()
        for cand in wiring()._equity_ticker_candidates(sym):
            if not store._get_ticker_json_path(cand).is_file():
                continue
            claims = store.load_claims(cand) or []
            for c in claims:
                d = _to_export_dict(c)
                k = (str(d.get("claim_id") or ""), d.get("version"))
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                out.append(d)
        return out
    except Exception as exc:
        logger.debug("Thesis history lookup failed for %s: %s", sym, exc)
        return []


def _read_pit_ledger_snapshot(sym: str) -> Any:
    try:
        from tools.market.pit_fundamentals_ledger import get_default_pit_dir
        pit_dir = get_default_pit_dir()
        for cand in wiring()._equity_ticker_candidates(sym):
            p = pit_dir / f"{cand}.json"
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8"))
        return None
    except Exception as exc:
        logger.debug("PIT ledger lookup failed for %s: %s", sym, exc)
        return None


def _read_dcf_evaluations_snapshot(sym: str) -> List[Dict[str, Any]]:
    try:
        from contextlib import closing
        from api.db.connection import get_connection
        from api.db.repositories.dcf_repository import list_dcf_evaluations_by_ticker
        cands = wiring()._equity_ticker_candidates(sym)
        out: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        with closing(get_connection()) as conn:
            for cand in cands:
                rows = list_dcf_evaluations_by_ticker(conn, cand, limit=None)
                for r in rows:
                    d = dict(r)
                    eid = str(d.get("evaluation_id") or "")
                    if eid and eid in seen_ids:
                        continue
                    if eid:
                        seen_ids.add(eid)
                    d["scenarios"] = _parse_json_field(d.get("scenarios_json"))
                    d["corporate_action_evidence"] = _parse_json_field(d.get("corporate_action_evidence_json"))
                    d["input_snapshot"] = _parse_json_field(d.get("input_snapshot_json"))
                    out.append(d)
        out.sort(key=lambda x: (str(x.get("evaluated_at") or ""), float(x.get("created_at") or 0.0)), reverse=True)
        return out
    except Exception as exc:
        logger.debug("DCF evaluations lookup failed for %s: %s", sym, exc)
        return []


def _read_estimate_records_snapshot(sym: str) -> List[Dict[str, Any]]:
    try:
        from contextlib import closing
        from api.db.connection import get_connection
        from api.db.repositories.institutional_ledger_repository import list_estimate_records
        with closing(get_connection()) as conn:
            rows = list_estimate_records(conn)
        out: List[Dict[str, Any]] = []
        for r in rows:
            row_tick = str(r.get("ticker") or "").strip().upper()
            if not row_tick or not wiring()._match_ticker_symbol(row_tick, sym):
                continue
            item = dict(r)
            item["payload"] = _extract_payload(item)
            out.append(item)
        return out
    except Exception as exc:
        logger.debug("Estimate records lookup failed for %s: %s", sym, exc)
        return []


def _read_catalyst_ledger_snapshot(sym: str) -> Optional[Dict[str, Any]]:
    try:
        from contextlib import closing
        from api.db.connection import get_connection
        from api.db.repositories.institutional_ledger_repository import (
            list_catalyst_revisions,
            list_catalyst_assessments,
        )
        cands = wiring()._equity_ticker_candidates(sym)
        with closing(get_connection()) as conn:
            catalysts = list_catalyst_revisions(conn)
            assessments = list_catalyst_assessments(conn)
        matched_ids: set[str] = set()
        for c in catalysts:
            eid = str(c.get("entity_id") or "").strip().upper()
            ctick = str(c.get("ticker") or "").strip().upper()
            lclaim = str(c.get("linked_claim_id") or "").strip().upper()
            if (
                (eid and wiring()._match_ticker_symbol(eid, sym))
                or (ctick and wiring()._match_ticker_symbol(ctick, sym))
                or any(f"-{cand}-" in lclaim for cand in cands)
            ):
                if c.get("catalyst_id"):
                    matched_ids.add(str(c["catalyst_id"]))
        # A catalyst remains one event even if ticker/link metadata changes
        # in later revisions. Retain its entire history once any version matches.
        matched_catalysts: List[Dict[str, Any]] = []
        for catalyst in catalysts:
            if str(catalyst.get("catalyst_id") or "") in matched_ids:
                item = dict(catalyst)
                item["payload"] = _extract_payload(item)
                matched_catalysts.append(item)
        matched_assessments: List[Dict[str, Any]] = []
        for a in assessments:
            if str(a.get("catalyst_id") or "") in matched_ids:
                item = dict(a)
                item["payload"] = _extract_payload(item)
                matched_assessments.append(item)
        if not matched_catalysts and not matched_assessments:
            return None
        return {
            "catalysts": matched_catalysts,
            "assessments": matched_assessments,
        }
    except Exception as exc:
        raise RuntimeError(f"Failed to read retained catalyst ledger for {sym}: {exc}") from exc


def _read_roundtable_sessions_snapshot(sym: str) -> List[Dict[str, Any]]:
    try:
        from contextlib import closing
        from api.db.connection import get_connection
        from api.db.repositories.roundtable_repository import (
            list_roundtable_sessions_by_ticker,
            get_roundtable_turns,
        )
        clean = sym.strip().upper()
        out: List[Dict[str, Any]] = []
        with closing(get_connection()) as conn:
            sessions = list_roundtable_sessions_by_ticker(conn, clean, limit=None)
            for s in sessions:
                s_dict = _to_export_dict(s)
                s_dict["decision_playbook"] = _parse_json_field(s_dict.get("decision_playbook_json"))
                s_dict["frozen_packet"] = _parse_json_field(s_dict.get("frozen_packet_json"))
                s_dict.pop("frozen_packet_json", None)
                turns = get_roundtable_turns(conn, s.session_id)
                s_dict["turns"] = [_to_export_dict(t) for t in turns]
                out.append(s_dict)
        return out
    except Exception as exc:
        logger.debug("Roundtable sessions lookup failed for %s: %s", sym, exc)
        return []


def _read_earnings_call_runs_snapshot(sym: str) -> List[Dict[str, Any]]:
    try:
        from contextlib import closing
        from api.db.connection import get_connection
        from api.db.repositories.earnings_call_repository import list_runs_by_ticker
        cands = wiring()._equity_ticker_candidates(sym)
        out: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        with closing(get_connection()) as conn:
            for cand in cands:
                runs = list_runs_by_ticker(conn, cand, limit=None)
                for r in runs:
                    d = _to_export_dict(r)
                    rid = str(d.get("run_id") or "")
                    if rid and rid in seen_ids:
                        continue
                    if rid:
                        seen_ids.add(rid)
                    out.append(d)
        out.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return out
    except Exception as exc:
        logger.debug("Earnings call runs lookup failed for %s: %s", sym, exc)
        return []
