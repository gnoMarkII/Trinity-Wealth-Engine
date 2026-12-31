"""Deterministic Markdown Formatter for Macro NotebookLM Research Export.

Produces clear, structured Markdown documents optimized for NotebookLM's
grounding, indexing, and citation search engine without losing numeric or lineage precision.
Ensures full coverage of canonical schemas, all historical records, and structured appendices.
"""
from __future__ import annotations

import dataclasses
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import html
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from core.macro.sanitizers import (
    is_false_credit_spread_warning,
    sanitize_macro_markdown_note,
    sanitize_macro_report_copy,
)


def _as_dict(obj: Any) -> Any:
    """Safely convert dataclasses or Pydantic models into plain dicts for formatting."""
    if obj is None:
        return None
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if hasattr(obj, "model_dump") and not isinstance(obj, type):
        try:
            return obj.model_dump(mode="json")
        except TypeError:
            return obj.model_dump()
    return obj


def _extract_obs_payload(obs: Dict[str, Any], *keys: str) -> Tuple[str, str, Any]:
    """Resolve observable status, cache_key, and data across canonical and legacy snapshot shapes."""
    for key in keys:
        raw = obs.get(key)
        if raw is None:
            continue
        item = _as_dict(raw)
        if isinstance(item, dict) and ("status" in item or "data" in item):
            status = str(item.get("status") or ("cached" if item.get("data") is not None else "missing"))
            cache_key = str(item.get("cache_key") or key)
            data = _as_dict(item.get("data"))
            if item.get("is_expired") and status == "cached":
                status = "cached (stale)"
            return status, cache_key, data
        if item:
            return "cached", key, item
    return "missing", (keys[0] if keys else "N/A"), None


def _fmt_num_val(val: Any, precision: int = 2, suffix: str = "", signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    fmt = f"{{:{'+' if signed else ''},.{precision}f}}"
    return f"{fmt.format(num)}{suffix}"


def _fmt_usd_val(val: Any, precision: int = 0) -> str:
    formatted = _fmt_num_val(val, precision)
    return "N/A" if formatted == "N/A" else f"${formatted}"


_POLYMARKET_NOISE_RE = re.compile(
    r"(?:counter-strike|dota\s*2|valorant|league of legends|esports|pgl major|map\s+\d|map handicap|"
    r"game\s+\d+\s+winner|\(bo\d\)|both teams to score|o/u\s+\d|1st half|fc\b|\bvs\.?\b|"
    r"lowest temperature|highest temperature|°c\b|°f\b|grammy|oscars|taylor swift|box office|"
    r"nba\b|nfl\b|nhl\b|mlb\b|premier league|champions league|fifa\b|ufc\b|tennis|golf)",
    re.IGNORECASE,
)
_POLYMARKET_MACRO_RE = re.compile(
    r"(?:\bfed\b|\bfomc\b|federal reserve|interest rate|\bbps\b|\bcpi\b|\bpce\b|inflation|recession|"
    r"\bgdp\b|tariff|trade war|treasury|yield|\becb\b|\bboj\b|\bpboc\b|\brba\b|\bbot\b|central bank|"
    r"unemployment|payroll|oil\b|crude|opec|gold\b|silver\b|copper\b|bitcoin|\bbtc\b|ethereum|\beth\b|"
    r"stablecoin|s&p\s*500|nasdaq|dow jones|dollar|usd/|china|taiwan|iran|israel|russia|ukraine|"
    r"ceasefire|sanctions|prime minister|president|election|senate|congress|debt ceiling|shutdown|regime)",
    re.IGNORECASE,
)


def _is_macro_relevant_prediction_market(question: str) -> bool:
    """Keep macro, central bank, geopolitical, and major asset-class markets; drop sports/weather/entertainment."""
    q = str(question or "").strip()
    if not q or _POLYMARKET_NOISE_RE.search(q):
        return False
    return bool(_POLYMARKET_MACRO_RE.search(q))


def _compact_json(payload: Any) -> str:
    """Serialize large appendix payloads compactly with line breaks so NotebookLM DOM reads stay aligned."""
    return json.dumps(payload, ensure_ascii=False, separators=(",\n", ":"), default=str)


def _wrap_dense_json_lines(text: str) -> str:
    """Re-format multi-kilobyte single-line JSON blobs inside vault notes without dropping data."""
    if len(text) <= 1000:
        return text
    out_lines: List[str] = []
    changed = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if len(stripped) > 1000:
            if stripped[:1] in {"{", "["}:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, (dict, list)):
                        out_lines.append(_compact_json(parsed))
                        changed = True
                        continue
                except Exception:
                    pass
            elif stripped.startswith('"') and (": {" in stripped or ": [" in stripped or ":{" in stripped or ":[" in stripped):
                trailing_comma = stripped.endswith(",")
                candidate = "{" + (stripped[:-1] if trailing_comma else stripped) + "}"
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict) and len(parsed) == 1:
                        key, val = next(iter(parsed.items()))
                        formatted_val = _compact_json(val)
                        indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
                        rebuilt = f"{indent}{json.dumps(key, ensure_ascii=False)}:{formatted_val}" + ("," if trailing_comma else "")
                        out_lines.append(rebuilt)
                        changed = True
                        continue
                except Exception:
                    pass
        out_lines.append(raw_line)
    return "\n".join(out_lines) if changed else text


def _point_dedupe_key(pt: Any) -> str:
    if isinstance(pt, dict):
        date_val = pt.get("as_of") or pt.get("date")
        if date_val is not None:
            return f"d:{date_val}"
        return json.dumps(pt, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    if isinstance(pt, list):
        return json.dumps(pt, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return repr(pt)


def _transition_dedupe_key(ev: Any) -> str:
    if isinstance(ev, dict):
        eid = ev.get("event_id")
        if eid:
            return f"id:{eid}"
        return (
            f"t:{ev.get('timeframe')}|{ev.get('changed_at')}|{ev.get('confirmed_at')}|"
            f"{ev.get('from_quadrant')}>{ev.get('to_quadrant')}|{ev.get('event_type')}"
        )
    return json.dumps(ev, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _summarize_sector_evidence_note_if_raw(body_text: str) -> Optional[str]:
    """Replace multi-megabyte raw sector-rotation-evidence-v* price dumps with a compact provenance summary."""
    raw = str(body_text or "")
    if "sector-rotation-evidence-" not in raw:
        return None
    stripped = re.sub(r"\A\ufeff?---\r?\n[\s\S]*?\r?\n---(?:\r?\n|\Z)", "", raw).strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    schema_name = str(parsed.get("archive_schema") or "").strip()
    if not schema_name.startswith("sector-rotation-evidence-"):
        return None

    tickers: List[str] = []
    all_dates: List[str] = []
    counts: List[int] = []
    norm_prices = parsed.get("normalized_prices")
    if isinstance(norm_prices, dict) and norm_prices:
        tickers = sorted(str(t) for t in norm_prices.keys())
        for series in norm_prices.values():
            if isinstance(series, dict) and series:
                ks = sorted(str(d) for d in series.keys())
                all_dates.append(ks[0])
                all_dates.append(ks[-1])
                counts.append(len(ks))
            elif isinstance(series, list) and series:
                counts.append(len(series))
    elif isinstance(parsed.get("series"), dict):
        tickers = sorted(str(t) for t in parsed["series"].keys())
        for series in parsed["series"].values():
            if isinstance(series, list) and series:
                counts.append(len(series))
    elif isinstance(parsed.get("prices"), dict):
        tickers = sorted(str(t) for t in parsed["prices"].keys())
        for series in parsed["prices"].values():
            if isinstance(series, (list, dict)) and series:
                counts.append(len(series))

    exp_sessions = parsed.get("expected_sessions")
    if not all_dates and isinstance(exp_sessions, list) and exp_sessions:
        all_dates = [str(exp_sessions[0]), str(exp_sessions[-1])]
        if not counts:
            counts = [len(exp_sessions)]

    date_range = f"`{min(all_dates)}` to `{max(all_dates)}`" if all_dates else "N/A"
    pts_desc = f"`{min(counts)}-{max(counts)}`" if counts and min(counts) != max(counts) else (f"`{counts[0]}`" if counts else "`0`")
    ticker_line = f"- **Tickers Covered ({len(tickers)}):** `{', '.join(tickers)}`" if tickers else f"- **Payload Keys:** `{', '.join(sorted(parsed.keys()))}`"
    return "\n".join([
        f"- **Archive Schema:** `{schema_name}` (Raw 5Y daily OHLCV price archive summarized to prevent NotebookLM index bloat)",
        ticker_line,
        f"- **Price History Range:** {date_range} ({pts_desc} trading sessions)",
        "- **Analytical Metrics:** Full 11-sector RRG scores, returns, and quadrant transitions are rendered in `sector-rotation-001.md`.",
    ])


_HTML_ANCHOR_RE = re.compile(r"<a\s+[^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_UNCLOSED_TAIL_RE = re.compile(r"<[a-zA-Z][^>]*$")


def _strip_html_for_markdown(val: Any) -> str:
    """Clean raw RSS HTML tags (including truncated trailing tags) and entities into plain prose."""
    raw = str(val or "")
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _HTML_ANCHOR_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _HTML_UNCLOSED_TAIL_RE.sub("", text)
    text = html.unescape(text)
    return " ".join(text.split())


def _resolve_thailand_fiscal_health(
    fh: Dict[str, Any],
    snapshot: MacroCorpusSnapshot,
) -> Tuple[Dict[str, Any], str]:
    """Backfill Thailand Fiscal Health from live/fallback MOF Debt or Thai Hard Data using Decimal math.

    Prevents `01-current-macro-report.md` from displaying `Debt/GDP N/A` when verified or
    offline-fallback MOF Thailand Public Debt telemetry is present in the same export bundle.
    Returns `(enriched_fh_dict, freshness_suffix)`.
    """
    enriched = dict(fh)
    freshness_suffix = ""
    has_ratio = enriched.get("debt_to_gdp_pct") is not None
    has_total = enriched.get("public_debt_million_thb") is not None

    if not has_ratio or not has_total:
        mof_st, _, mof_data = _extract_obs_payload(snapshot.market_observables or {}, "mof_th_public_debt")
        if mof_st.startswith("cached") and isinstance(mof_data, dict):
            if not has_ratio and mof_data.get("debt_to_gdp_pct") is not None:
                enriched["debt_to_gdp_pct"] = mof_data.get("debt_to_gdp_pct")
                has_ratio = True
            if not has_total and mof_data.get("total_debt_thb") is not None:
                try:
                    total_d = Decimal(str(mof_data["total_debt_thb"]))
                    enriched["public_debt_million_thb"] = float(
                        (total_d / Decimal("1000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    )
                    has_total = True
                except (InvalidOperation, ValueError, TypeError):
                    pass
            rep_month = str(mof_data.get("reporting_month") or "").strip()
            if mof_data.get("is_stale"):
                freshness_suffix = (
                    f" [STALE / OFFLINE VAULT FALLBACK, Month `{rep_month}`]"
                    if rep_month
                    else " [STALE / OFFLINE VAULT FALLBACK]"
                )
            elif rep_month:
                freshness_suffix = f" (MOF Month `{rep_month}`)"

    if not has_ratio and isinstance(snapshot.thailand_hard_data, dict):
        records = snapshot.thailand_hard_data.get("records") or snapshot.thailand_hard_data.get("indicators") or []
        rec_iter = records.values() if isinstance(records, dict) else (records if isinstance(records, list) else [])
        for rec in rec_iter:
            if not isinstance(rec, dict):
                continue
            label_l = str(rec.get("indicator") or rec.get("label") or rec.get("indicator_id") or "").lower()
            if "debt to gdp" in label_l or "debt_to_gdp" in label_l:
                if rec.get("value") is not None:
                    enriched["debt_to_gdp_pct"] = rec.get("value")
                    has_ratio = True
                    rec_per = str(rec.get("period") or rec.get("as_of") or "").strip()
                    rec_st = str(rec.get("status") or "").lower()
                    if not freshness_suffix and rec_per:
                        if rec_st == "stale":
                            freshness_suffix = f" [STALE / OFFLINE VAULT FALLBACK, Period `{rec_per}`]"
                        else:
                            freshness_suffix = f" (Period `{rec_per}`)"
                    break

    if has_ratio and str(enriched.get("status") or "").strip().lower() in ("", "unknown", "n/a"):
        try:
            ratio_d = Decimal(str(enriched["debt_to_gdp_pct"]))
            limit_d = Decimal(str(enriched.get("statutory_limit_pct") or "70.0"))
            enriched["status"] = "within_ceiling" if ratio_d <= limit_d else "exceeds_ceiling"
        except (InvalidOperation, ValueError, TypeError):
            pass

    return enriched, freshness_suffix


def _resolve_observable_region_and_scope(obs: Dict[str, Any]) -> Tuple[str, str]:
    """Classify an observable dict into `(canonical_region_label, file_scope)` where file_scope in {'us','th','global'}."""
    raw_reg = str(obs.get("region") or "").strip()
    reg_low = raw_reg.lower()
    oid = str(obs.get("observable_id") or obs.get("indicator_id") or obs.get("id") or "").strip().lower()
    ind = str(obs.get("indicator") or obs.get("label") or "").strip().lower()
    hay = f"{oid} {ind}"

    # 1. Explicit unambiguous cross-border / regional ETF overrides BEFORE generic region tags
    if "diff_us_th" in oid or "us-thailand" in ind or "us vs thailand" in ind:
        return "US vs Thailand", "global"
    if "_epp_" in oid or oid.endswith("_epp") or "ex-japan" in ind or "asia pacific ex-japan" in ind:
        return "Asia Pacific ex-Japan", "global"
    if "_eem_" in oid or oid.endswith("_eem") or "emerging markets" in ind:
        return "Emerging Markets", "global"
    if "_ilf_" in oid or oid.endswith("_ilf") or "latin america" in ind:
        return "Latin America", "global"

    # 2. Thailand unambiguous observables
    if (
        any(k in oid for k in ("obs_th_", "obs_set_", "obs_gta_", "obs_thai_", "_set_bk_", "_thb_x_"))
        or any(k in ind for k in ("thailand", "thaibma", "set index", "usd/thb", "thai retail gold", "bank of thailand"))
    ):
        return "Thailand", "th"

    # 3. Non-US country observables (must check before raw_reg fallback)
    if any(k in oid for k in ("cp0000ez", "clvmnacscab1gqea19", "ecbdfr", "obs_xm_", "_vgk_")) or "euro area" in ind or "european central bank" in ind or "ecb" in ind:
        if "spy_vgk" not in oid and "us vs europe" not in ind:
            return "Euro Area", "global"
    if (
        any(k in oid for k in ("jpnrgdp", "jpncpi", "intdsrjpm", "obs_jp_", "_ewj_"))
        or "bank of japan" in ind
        or ("japan" in ind and "ex-japan" not in ind and "usd/jpy" not in ind)
    ):
        return "Japan", "global"
    if (
        any(k in oid for k in ("ngdprxdccna", "chncpi", "intdsrcnm", "obs_cn_", "_mchi_"))
        or "pboc" in ind
        or ("china" in ind and "usd/cny" not in ind)
    ):
        return "China", "global"
    if any(k in oid for k in ("ngdprnsaxdcinq", "indcpi", "intdsrinm", "obs_in_", "_inda_")) or "india" in ind or "reserve bank of india" in ind:
        return "India", "global"
    if any(k in oid for k in ("ngdprsaxdcbrq", "bracpi", "intdsrbrm")) or "brazil" in ind:
        return "Brazil", "global"
    for cc_tok, cc_name in (
        ("obs_gb_", "United Kingdom"),
        ("obs_au_", "Australia"),
        ("obs_kr_", "South Korea"),
        ("obs_id_", "Indonesia"),
        ("obs_my_", "Malaysia"),
        ("obs_ph_", "Philippines"),
    ):
        if cc_tok in oid:
            return cc_name, "global"

    # 4. Cross-border FX pairs, global commodities, crypto benchmarks, and multi-country ratios
    if any(
        k in hay
        for k in (
            "_eurusd_",
            "_usdjpy_",
            "_usdcny_",
            "eur/usd",
            "usd/jpy",
            "usd/cny",
            "obs_pair_spy_vgk",
            "us vs europe",
            "obs_pair_gld_",
            "gold vs us",
            "obs_corr_spy_",
            "obs_crypto_btc",
            "obs_crypto_stablecoin",
            "_btc_usd_",
            "obs_cftc_",
            "obs_cboe_",
            "_gc_f_",
            "_cl_f_",
            "_hg_f_",
            "_ng_f_",
            "_dx_y_nyb_",
            "_dtwexbgs_",
            "gold futures",
            "wti crude",
            "copper futures",
            "natural gas",
            "bitcoin (",
            "bitcoin to gold",
            "stablecoin",
            "us dollar index",
        )
    ):
        return "Global / Cross-Border", "global"

    # 5. Explicit United States equity, Treasury, credit, and money-market observables
    if any(
        k in hay
        for k in (
            "_gspc",
            "_ndx",
            "_rut",
            "_vix",
            "_irx",
            "_fvx",
            "_tnx",
            "_tyx",
            "_hyg",
            "_lqd",
            "obs_ratio_hyg_lqd",
            "obs_pair_qqq_spy",
            "obs_ey_gspc",
            "obs_erp_gspc",
            "obs_ofr_",
            "obs_ust_",
            "obs_fred_",
            "obs_us_",
            "obs_treasury_",
            "obs_spread_us_",
            "obs_crypto_etf_",
            "us_10y",
            "s&p 500",
            "nasdaq 100",
            "russell 2000",
            "vix fear",
            "13-week t-bill",
            "treasury yield",
            "fed funds",
            "high yield bond etf",
            "investment grade bond etf",
            "hyg/lqd",
            "us tech vs us market",
            "ofr financial stress",
            "us spot bitcoin etf",
            "us spot eth etf",
        )
    ):
        return "United States", "us"

    # 6. Fallback to normalized raw region field
    if reg_low in ("united states", "us", "usa", "u.s."):
        return "United States", "us"
    if reg_low in ("thailand", "th"):
        return "Thailand", "th"
    if reg_low in ("euro area", "eu", "europe", "eurozone", "xm"):
        return "Euro Area", "global"
    if reg_low in ("japan", "jp"):
        return "Japan", "global"
    if reg_low in ("china", "cn"):
        return "China", "global"
    if reg_low in ("india", "in"):
        return "India", "global"
    if reg_low in ("brazil", "br"):
        return "Brazil", "global"
    if reg_low in ("united kingdom", "uk", "gb"):
        return "United Kingdom", "global"
    if reg_low in ("australia", "au"):
        return "Australia", "global"
    if reg_low in ("south korea", "korea", "kr"):
        return "South Korea", "global"
    if reg_low in ("indonesia", "id"):
        return "Indonesia", "global"
    if reg_low in ("malaysia", "my"):
        return "Malaysia", "global"
    if reg_low in ("philippines", "ph"):
        return "Philippines", "global"
    if reg_low in ("global", "cross-border", "global / cross-border", "emerging markets", "latin america", "asia pacific", "asia pacific ex-japan", "asia"):
        return "Global / Cross-Border" if reg_low in ("global", "cross-border") else raw_reg, "global"

    return raw_reg or "United States", "us"


def _compact_sector_rotation(sec: Any, max_points: Optional[int] = None) -> Any:
    """Serialize Sector Rotation payload cleanly without duplicating identical curves 32x.

    Preserves full untruncated `latest_snapshot` curves (unless `max_points` is set)
    and deduplicates redundant `history` / `relative_price_history` points across
    `historical_snapshots` against `latest_snapshot`, retaining every unique point,
    quadrant transition, return metric, and `evidence_ref`.
    """
    sec_dict = _as_dict(sec)
    if not isinstance(sec_dict, dict):
        return sec_dict

    def _serialize_snap(snap_obj: Any) -> Any:
        snap_d = _as_dict(snap_obj)
        if not isinstance(snap_d, dict) or not isinstance(snap_d.get("rows"), list):
            return snap_d
        out_snap = dict(snap_d)
        if max_points is None:
            out_snap["rows"] = [
                _as_dict(row) if not isinstance(row, dict) else dict(row)
                for row in snap_d["rows"]
            ]
            return out_snap
        trimmed_rows = []
        for row in snap_d["rows"]:
            row_d = _as_dict(row) if not isinstance(row, dict) else row
            if not isinstance(row_d, dict):
                trimmed_rows.append(row_d)
                continue
            r_copy = dict(row_d)
            for hist_key in ("history", "relative_price_history"):
                hist = r_copy.get(hist_key)
                if isinstance(hist, dict):
                    new_hist = {}
                    for tf, pts in hist.items():
                        if isinstance(pts, list) and len(pts) > max_points:
                            new_hist[tf] = pts[-max_points:]
                        else:
                            new_hist[tf] = pts
                    r_copy[hist_key] = new_hist
                elif isinstance(hist, list) and len(hist) > max_points:
                    r_copy[hist_key] = hist[-max_points:]
            trimmed_rows.append(r_copy)
        out_snap["rows"] = trimmed_rows
        return out_snap

    out = dict(sec_dict)
    if isinstance(out.get("rows"), list):
        out = _serialize_snap(out)
    for k in ("latest_snapshot", "snapshot"):
        if k in out and out[k] is not None:
            out[k] = _serialize_snap(out[k])
    # Avoid repeating the identical latest snapshot twice under both keys.
    if (
        out.get("latest_snapshot") is not None
        and out.get("snapshot") is not None
        and out["snapshot"] == out["latest_snapshot"]
    ):
        out.pop("snapshot", None)

    latest_snap = out.get("latest_snapshot") or out.get("snapshot")
    latest_id = str(latest_snap.get("snapshot_id") or "") if isinstance(latest_snap, dict) else ""
    latest_curves: Dict[tuple[str, str], Any] = {}
    latest_transitions: Dict[str, set[str]] = {}

    def _row_curve_key(row_obj: Dict[str, Any]) -> str:
        return str(row_obj.get("ticker") or row_obj.get("sector_key") or row_obj.get("name") or "").strip().upper()

    if max_points is None and isinstance(latest_snap, dict) and isinstance(latest_snap.get("rows"), list):
        for row in latest_snap["rows"]:
            if not isinstance(row, dict):
                continue
            ticker_key = _row_curve_key(row)
            if not ticker_key:
                continue
            for hist_key in ("history", "relative_price_history"):
                hist = row.get(hist_key)
                if isinstance(hist, dict):
                    tf_map: Dict[str, Any] = {}
                    for tf, pts in hist.items():
                        if isinstance(pts, list):
                            tf_map[tf] = {_point_dedupe_key(p) for p in pts}
                        else:
                            tf_map[tf] = pts
                    latest_curves[(ticker_key, hist_key)] = tf_map
                elif isinstance(hist, list):
                    latest_curves[(ticker_key, hist_key)] = {_point_dedupe_key(p) for p in hist}
            q_trans = row.get("quadrant_transitions")
            if isinstance(q_trans, list) and q_trans:
                latest_transitions[ticker_key] = {_transition_dedupe_key(ev) for ev in q_trans}

    def _dedupe_hist_row(row_d: Dict[str, Any]) -> Dict[str, Any]:
        ticker_key = _row_curve_key(row_d)
        r_copy = dict(row_d)
        deduped_any = False
        for hist_key in ("history", "relative_price_history"):
            hist = r_copy.get(hist_key)
            ref = latest_curves.get((ticker_key, hist_key))
            if hist is None or ref is None:
                continue
            if isinstance(hist, dict) and isinstance(ref, dict):
                delta_dict: Dict[str, Any] = {}
                for tf, pts in hist.items():
                    ref_pts = ref.get(tf)
                    if isinstance(pts, list) and isinstance(ref_pts, set):
                        extra = [p for p in pts if _point_dedupe_key(p) not in ref_pts]
                        if extra:
                            delta_dict[tf] = extra
                    elif pts != ref_pts:
                        delta_dict[tf] = pts
                r_copy.pop(hist_key, None)
                if delta_dict:
                    r_copy[f"{hist_key}_delta"] = delta_dict
                deduped_any = True
            elif isinstance(hist, list) and isinstance(ref, set):
                extra = [p for p in hist if _point_dedupe_key(p) not in ref]
                r_copy.pop(hist_key, None)
                if extra:
                    r_copy[f"{hist_key}_delta"] = extra
                deduped_any = True
        q_trans = r_copy.get("quadrant_transitions")
        ref_trans = latest_transitions.get(ticker_key)
        if isinstance(q_trans, list) and ref_trans is not None:
            extra_trans = [ev for ev in q_trans if _transition_dedupe_key(ev) not in ref_trans]
            r_copy.pop("quadrant_transitions", None)
            if extra_trans:
                r_copy["quadrant_transitions_delta"] = extra_trans
            r_copy["quadrant_transitions_deduped_against_latest"] = True
        if deduped_any:
            r_copy["history_deduped_against_latest"] = True
        return r_copy

    if isinstance(out.get("historical_snapshots"), list):
        serialized_hist = []
        has_latest_refs = bool(latest_curves or latest_transitions)
        for h in out["historical_snapshots"]:
            if isinstance(h, dict) and h.get("snapshot") is not None:
                hc = dict(h)
                snap_val = _serialize_snap(hc["snapshot"])
                hist_sid = str(hc.get("snapshot_id") or (snap_val.get("snapshot_id") if isinstance(snap_val, dict) else "") or "")
                if max_points is None and has_latest_refs and isinstance(snap_val, dict):
                    if latest_id and hist_sid == latest_id:
                        snap_copy = {sk: sv for sk, sv in snap_val.items() if sk != "rows"}
                        snap_copy["rows_rendered_in_latest_snapshot"] = True
                        hc["snapshot"] = snap_copy
                    elif isinstance(snap_val.get("rows"), list):
                        snap_copy = dict(snap_val)
                        snap_copy["rows"] = [
                            _dedupe_hist_row(r) if isinstance(r, dict) else r
                            for r in snap_val["rows"]
                        ]
                        hc["snapshot"] = snap_copy
                    else:
                        hc["snapshot"] = snap_val
                else:
                    hc["snapshot"] = snap_val
                serialized_hist.append(hc)
            elif isinstance(h, dict) and isinstance(h.get("rows"), list):
                flat_snap = _serialize_snap(h)
                if max_points is None and has_latest_refs and isinstance(flat_snap, dict) and isinstance(flat_snap.get("rows"), list):
                    flat_snap["rows"] = [
                        _dedupe_hist_row(r) if isinstance(r, dict) else r
                        for r in flat_snap["rows"]
                    ]
                serialized_hist.append(flat_snap)
            else:
                serialized_hist.append(h)
        out["historical_snapshots"] = serialized_hist
    return out


def format_research_guide(snapshot: MacroCorpusSnapshot) -> str:
    """Part 00: Research Guide, Corpus Inventory, and Citation Handbook."""
    counts = snapshot.metadata.get("counts", {})
    warnings = snapshot.metadata.get("warnings", [])
    obs_total = len(snapshot.market_observables) or int(counts.get("market_observables_total") or 0)
    obs_cached = sum(
        1
        for v in snapshot.market_observables.values()
        if (isinstance(v, dict) and (str(v.get("status") or "").startswith("cached") or ("status" not in v and bool(v))))
        or (not isinstance(v, dict) and v is not None)
    ) or int(counts.get("market_observables_cached") or 0)
    obs_status = f"{obs_cached}/{obs_total} Cached" if obs_total else "Empty"

    lines = [
        "# Macro Research Companion Guide & Evidence Catalog",
        "",
        f"- **Snapshot Timestamp (UTC):** `{snapshot.snapshot_at}`",
        f"- **Active Strategy Report ID:** `{snapshot.strategy_report_id or 'None'}`",
        f"- **Historical Reports Retained:** `{counts.get('historical_reports', len(snapshot.historical_reports))}`",
        f"- **Regional / Global Notes:** `{counts.get('catalog_notes', len(snapshot.catalog_notes))}`",
        f"- **Market Observables Cached:** `{obs_cached} / {obs_total}`",
        "",
        "---",
        "",
        "Large source families are split into numbered `-part-` files; read all parts in order for the complete text.",
        "",
        "## 1. System Role & Scope Invariant",
        "This Notebook serves exclusively as a **Research Companion** for the user.",
        "- **What this Notebook does:** Answers questions, explains macro indicators, tracks conflicting data points, audits assumptions, and provides grounded citations against official sources.",
        "- **What this Notebook NEVER does:** It does not trigger portfolio rebalancing, generate automated podcasts/audio, execute trades, or modify the live conviction scoring of the Trinity Wealth Engine.",
        "- **Strict Country Isolation & Freshness Rule:** NEVER mix macroeconomic metrics across countries (e.g., never cite Euro Area CPI as US CPI, never mix US Treasury yields/debt with ThaiBMA/MOF Thailand data). Live market telemetry in `observables-us-001.md`, `observables-th-001.md`, and `observables-global-001.md` supersedes older strategy report snapshot prose when observation dates are newer. Always disclose `stale` / offline vault fallback / unavailable upstream feed status when citing affected metrics.",
        "",
        "## 2. Recommended Research Questions",
        "1. *'What are the core contradictions between the current US Treasury yield curve and the OFR Financial Stress Index?'*",
        "2. *'How has foreign investor flow in Thailand (SET) shifted over the last 30 days relative to the US-TH policy rate spread?'*",
        "3. *'Are the macroeconomic assumptions in the latest strategy report fully substantiated by the official hard data?'*",
        "4. *'What tail risk scenarios are highlighted in the report, and what is our hedging stance?'*",
        "5. *'What are the primary divergence points between quantitative signals and narrative themes?'*",
        "",
        "## 3. Data Integrity & Provenance Index",
        "| Source Family | Description | Record Count | Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Strategy Report** | Latest committed macro stance & allocation | {1 if snapshot.latest_report else 0} | {'Active' if snapshot.latest_report else 'Missing'} |",
        f"| **Historical Reports** | Retained broker-committed strategy directions | {len(snapshot.historical_reports)} | Available |",
        f"| **Knowledge Catalog** | Regional snapshots (US, TH, Euro, Asia, Global) | {len(snapshot.catalog_notes)} | Available |",
        f"| **Indicator Series** | Historical series points for dashboard indicators | {len(snapshot.indicator_series)} | Loaded |",
        f"| **Market Observables** | {obs_total} Institutional market telemetry feeds | {len(snapshot.market_observables)} | {obs_status} |",
        f"| **Thailand Hard Data** | NESDC, BOT, TPSO, and MOF official data | {1 if snapshot.thailand_hard_data else 0} | {'Loaded' if snapshot.thailand_hard_data else 'Missing'} |",
        f"| **Sector Rotation** | Sector momentum & relative strength metrics | {1 if snapshot.sector_rotation else 0} | {'Loaded' if snapshot.sector_rotation else 'Missing'} |",
        f"| **News & References** | High-impact events (pending + synthesized), filtered & raw candidates | {len(snapshot.news_funnel.get('pending', [])) + len(snapshot.news_funnel.get('synthesized', [])) + len(snapshot.news_funnel.get('filtered', [])) + len(snapshot.news_funnel.get('raw_candidates', []))} | Available |",
        f"| **Daily Digest (@Digest)** | Market mood, transmission chain, daily news & YouTube synthesis | {len((snapshot.daily_digest or {}).get('items') or [])} | {'Loaded' if snapshot.daily_digest else 'Not Cached'} |",
        f"| **Weekly Digest (@Digest)** | 7-day macro evolution, portfolio matrix & contrarian pitches | {len((snapshot.weekly_digest or {}).get('items') or [])} | {'Loaded' if snapshot.weekly_digest else 'Not Cached'} |",
        f"| **Narrative & Strategy Archive** | NarrativeContext JSONs ({len(snapshot.narrative_contexts)}), Strategy MDs ({len(snapshot.strategy_markdown_reports)}), Vault Obs ({len(snapshot.vault_observables_snapshots)}) | {len(snapshot.narrative_contexts) + len(snapshot.strategy_markdown_reports) + len(snapshot.vault_observables_snapshots)} | {'Loaded' if (snapshot.narrative_contexts or snapshot.strategy_markdown_reports or snapshot.vault_observables_snapshots) else 'Empty'} |",
        "",
    ]

    if warnings:
        lines.append("## 4. Warnings & Data Gaps")
        for w in warnings:
            lines.append(f"- ⚠️ {w}")
        lines.append("")

    return "\n".join(lines)


def _format_sector_analysis_lines(sector_analysis: Any) -> List[str]:
    """Render Sector Strategy Breakdown for both canonical dict and legacy list schemas."""
    if not sector_analysis:
        return []
    lines = ["## 11. Sector Strategy Breakdown"]
    if isinstance(sector_analysis, dict):
        status = sector_analysis.get("analysis_status") or "unavailable"
        snap_id = sector_analysis.get("snapshot_id") or "unavailable"
        as_of = sector_analysis.get("as_of_date") or "unavailable"
        lines.append(
            f"- **Analysis Status:** `{status}` | **Snapshot:** `{snap_id}` (as of `{as_of}`)"
        )
        if sector_analysis.get("unavailable_reason"):
            lines.append(f"- **Unavailable Reason:** `{sector_analysis['unavailable_reason']}`")
        summary = sector_analysis.get("summary_th") or sector_analysis.get("summary")
        if summary:
            lines.append(f"- **Summary:** {summary}")
        resolved_metrics = sector_analysis.get("resolved_metrics")
        if isinstance(resolved_metrics, list) and resolved_metrics:
            lines.append("### Sector Resolved Metrics")
            for rm in resolved_metrics:
                if isinstance(rm, dict):
                    tkr = rm.get("ticker", "")
                    mref = rm.get("metric_ref") or rm.get("metric_name") or rm.get("key") or "metric"
                    if rm.get("numeric_value") is not None:
                        val_str = f"{rm['numeric_value']} {rm.get('unit', '')}".strip()
                    elif rm.get("categorical_value") is not None:
                        val_str = str(rm["categorical_value"])
                    else:
                        val_str = f"{rm.get('value', 'N/A')} {rm.get('unit', '')}".strip()
                    hz = f" | Horizon: `{rm['horizon']}`" if rm.get("horizon") else ""
                    as_of_m = f" | As of `{rm['metric_as_of']}`" if rm.get("metric_as_of") else ""
                    prefix = f"**{tkr}** " if tkr else ""
                    lines.append(f"- {prefix}`{mref}` = `{val_str}`{hz}{as_of_m}")
                else:
                    lines.append(f"- {rm}")
        elif isinstance(resolved_metrics, dict) and resolved_metrics:
            lines.append("### Sector Resolved Metrics")
            for k, v in resolved_metrics.items():
                lines.append(f"- `{k}` = `{v}`")
        fact_claims = sector_analysis.get("fact_claims") or []
        if fact_claims:
            lines.append("### Sector Fact Claims")
            for fc in fact_claims:
                if isinstance(fc, dict):
                    tkr = fc.get("ticker", "")
                    ckind = fc.get("claim_kind", "")
                    mref = fc.get("metric_ref", "")
                    interp = fc.get("interpretation_th") or json.dumps(fc, default=str)
                    tag = " ".join(x for x in (tkr, ckind, mref) if x).strip()
                    lines.append(f"- **{tag or 'Claim'}:** {interp}")
                else:
                    lines.append(f"- {fc}")
        watch_conditions = sector_analysis.get("watch_conditions") or []
        if watch_conditions:
            lines.append("### Sector Watch Conditions")
            for wc in watch_conditions:
                if isinstance(wc, dict):
                    mref = str(wc.get("metric_ref") or wc.get("metric") or "").strip()
                    op = str(wc.get("operator") or "").strip()
                    thresh = wc.get("future_threshold")
                    unit = f" {wc.get('unit')}" if wc.get("unit") else ""
                    tkr = f"{wc['ticker']} " if wc.get("ticker") else ""
                    reason = f" — {wc['reason']}" if wc.get("reason") else ""
                    head = f"{tkr}{mref} {op} {thresh}{unit}".strip()
                    lines.append(f"- `{head}`{reason}" if head else f"- {json.dumps(wc, default=str)}")
                else:
                    lines.append(f"- {wc}")
        val_warns = sector_analysis.get("validation_warnings") or []
        if val_warns:
            lines.append("### Sector Validation Warnings")
            for sw in val_warns:
                lines.append(f"- ⚠️ {sw}")
    elif isinstance(sector_analysis, list):
        for sec in sector_analysis:
            if isinstance(sec, dict):
                sec_name = sec.get("sector_name") or sec.get("sector") or "Unknown Sector"
                sec_stance = sec.get("stance", "N/A")
                if hasattr(sec_stance, "value"):
                    sec_stance = sec_stance.value
                lines.append(f"### {sec_name} ({sec_stance})")
                if sec.get("summary_th") or sec.get("rationale"):
                    lines.append(f"- **Thesis:** {sec.get('summary_th') or sec.get('rationale')}")
                if sec.get("watch_conditions"):
                    wc = sec.get("watch_conditions")
                    wc_str = ", ".join(str(x) for x in wc) if isinstance(wc, list) else str(wc)
                    lines.append(f"- **Watch Conditions:** {wc_str}")
                if sec.get("supporting_data"):
                    lines.append(f"- **Supporting Data:** {', '.join(str(sd) for sd in sec['supporting_data'])}")
    lines.append("")
    return lines


def _format_strategy_evidence_lines(strategy_evidence: Any) -> List[str]:
    """Render Strategy Report Evidence supporting both Vault provenance dict and list[dict] entries."""
    if not strategy_evidence:
        return []
    lines = ["### Strategy Report Evidence"]
    if isinstance(strategy_evidence, dict):
        if any(k in strategy_evidence for k in ("note_id", "revision_id", "relative_path", "content_hash", "idempotency_key")):
            parts = []
            for label, key in (
                ("Note ID", "note_id"),
                ("Revision ID", "revision_id"),
                ("Path", "relative_path"),
                ("Content Hash", "content_hash"),
                ("Idempotency Key", "idempotency_key"),
            ):
                if strategy_evidence.get(key):
                    parts.append(f"**{label}:** `{strategy_evidence[key]}`")
            lines.append("- " + " | ".join(parts))
        elif "claim" in strategy_evidence or "evidence" in strategy_evidence:
            lines.append(
                f"- **{strategy_evidence.get('claim', strategy_evidence.get('dimension', 'Evidence'))}:** "
                f"{strategy_evidence.get('evidence', strategy_evidence.get('detail', json.dumps(strategy_evidence, default=str)))}"
            )
        else:
            for k, v in strategy_evidence.items():
                lines.append(f"- **{k}:** `{v}`")
    elif isinstance(strategy_evidence, list):
        for ev in strategy_evidence:
            if isinstance(ev, dict):
                lines.append(
                    f"- **{ev.get('claim', ev.get('dimension', 'Evidence'))}:** "
                    f"{ev.get('evidence', ev.get('detail', json.dumps(ev, default=str)))}"
                )
            else:
                lines.append(f"- {ev}")
    return lines


def _regime_and_confidence(rep: Dict[str, Any], conviction: str) -> Tuple[str, str]:
    regime = rep.get("regime", {})
    regime_probs_raw = rep.get("regime_probabilities") or {}
    if isinstance(regime, str):
        regime_label = regime
        conf = rep.get("confidence")
    elif isinstance(regime, dict):
        regime_label = regime.get("current_regime") or rep.get("overall_regime") or "Unknown"
        conf = regime.get("confidence") if regime.get("confidence") is not None else rep.get("confidence")
    else:
        regime_label = str(rep.get("overall_regime") or "Unknown")
        conf = rep.get("confidence")

    if conf is None and isinstance(regime_probs_raw, dict) and regime_label in regime_probs_raw:
        prob_val = regime_probs_raw.get(regime_label)
        if isinstance(prob_val, (int, float)):
            conf = float(prob_val) / 100.0 if float(prob_val) > 1.0 else float(prob_val)

    if isinstance(conf, (int, float)):
        confidence_str = f"{float(conf):.0%}" if abs(float(conf)) <= 1.0 else f"{float(conf):.0f}%"
    elif conviction:
        confidence_str = f"Conviction: {conviction}"
    else:
        confidence_str = "N/A"
    return regime_label, confidence_str


def _report_sources(rep: Dict[str, Any]) -> List[Any]:
    """Every report and file once."""
    raw_refs = rep.get("report_references") or []
    raw_srcs = rep.get("source_files") or []
    report_references: List[Any] = []
    seen_ref_keys: set[str] = set()
    for item in [*(raw_refs if isinstance(raw_refs, list) else [raw_refs]), *(raw_srcs if isinstance(raw_srcs, list) else [raw_srcs])]:
        if item is None:
            continue
        k = json.dumps(item, sort_keys=True, default=str) if isinstance(item, (dict, list)) else str(item)
        if k not in seen_ref_keys:
            seen_ref_keys.add(k)
            report_references.append(item)
    return report_references


def _add_summary(rep: Dict[str, Any], lines: List[str]) -> None:
    summary_text = (
        rep.get("summary")
        or rep.get("executive_summary")
        or rep.get("conviction_rationale")
        or "No summary provided."
    )
    lines.extend([
        "## 1. Executive Summary & Regime Stance",
        str(summary_text),
        "",
    ])
    conv_rationale = rep.get("conviction_rationale")
    if conv_rationale and str(conv_rationale) != str(summary_text):
        lines.extend([
            "### Conviction Rationale",
            str(conv_rationale),
            "",
        ])


def _add_regime_evidence(regime_probs: Any, regime_evidences: Any, lines: List[str]) -> None:
    if regime_probs or regime_evidences:
        lines.append("## 3. Regime Probabilities & 5-Dimensional Evidence")
        if regime_probs and isinstance(regime_probs, dict):
            lines.extend([
                "### Regime Probabilities",
                "| Regime | Probability |",
                "| :--- | :--- |",
            ])
            for r_name, r_prob in regime_probs.items():
                lines.append(f"| **{r_name}** | {r_prob} |")
            lines.append("")

        if regime_evidences and isinstance(regime_evidences, list):
            lines.extend([
                "### Multi-Dimensional Evidence",
                "| Dimension | Signal | Hard Data Evidence | Conflict | Confidence |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for ev in regime_evidences:
                if isinstance(ev, dict):
                    dim = ev.get("dimension", "N/A")
                    sig = ev.get("signal", "N/A")
                    ev_txt = ev.get("evidence", "N/A")
                    conf = ev.get("conflict", "-") or "-"
                    c_level = str(ev.get("confidence", "N/A")).upper()
                    lines.append(f"| **{dim}** | {sig} | {ev_txt} | {conf} | {c_level} |")
            lines.append("")


def _add_allocations(time_horizon: str, allocations: Any, lines: List[str]) -> None:
    lines.extend([
        "## 4. Cross-Asset Allocation Stance",
        "| Asset Class | Stance | Delta vs Benchmark | Region / Bucket | Time Horizon | Confidence | Key Rationale |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for alloc in allocations:
        if isinstance(alloc, dict):
            a_class = alloc.get("asset_class", "N/A")
            a_stance = alloc.get("stance", "N/A")
            if hasattr(a_stance, "value"):
                a_stance = a_stance.value
            a_delta = (
                alloc.get("allocation_delta")
                or alloc.get("delta")
                or alloc.get("weight_pct")
                or alloc.get("target_pct")
                or "-"
            )
            a_region = alloc.get("region", "-")
            a_bucket = alloc.get("asset_bucket") or "-"
            a_horiz = alloc.get("time_horizon", time_horizon)
            a_conf = str(alloc.get("confidence", "medium")).upper()
            a_rat = str(alloc.get("rationale", "-")).replace("\n", " ")
            lines.append(
                f"| **{a_class}** | {a_stance} | {a_delta} | {a_region} / {a_bucket} | {a_horiz} | {a_conf} | {a_rat} |"
            )
    lines.append("")

    # Detailed allocation breakdowns
    lines.append("### Detailed Allocation Rationale & Observables")
    for alloc in allocations:
        if isinstance(alloc, dict):
            a_class = alloc.get("asset_class", "N/A")
            a_stance = alloc.get("stance", "N/A")
            if hasattr(a_stance, "value"):
                a_stance = a_stance.value
            a_delta = (
                alloc.get("allocation_delta")
                or alloc.get("delta")
                or alloc.get("weight_pct")
                or alloc.get("target_pct")
                or "-"
            )
            obs_refs = ", ".join(str(r) for r in (alloc.get("observable_refs") or [])) or "None"
            lines.extend([
                f"#### {a_class} — {a_stance}",
                f"- **Region / Bucket:** `{alloc.get('region', '-')}` / `{alloc.get('asset_bucket') or '-'}`",
                f"- **Allocation Delta:** `{a_delta}` (Horizon: `{alloc.get('time_horizon', time_horizon)}`)",
                f"- **Confidence:** `{str(alloc.get('confidence', 'medium')).upper()}`"
                + (f" — **Why Not High:** {alloc.get('why_not_high')}" if alloc.get("why_not_high") else ""),
                f"- **Rationale:** {alloc.get('rationale', 'N/A')}",
                f"- **Supporting Data:** {', '.join(str(sd) for sd in alloc.get('supporting_data', [])) or 'None'}",
                f"- **Observable Refs:** {obs_refs}",
                f"- **Benchmark Ref:** {alloc.get('benchmark_ref', 'N/A')}",
                f"- **Source Refs:** {', '.join(str(sr) for sr in alloc.get('source_refs', [])) or 'N/A'}",
            ])
            invals = alloc.get("invalidation_conditions", [])
            if invals:
                lines.append(f"- **Invalidation Conditions:** {', '.join(str(iv) for iv in invals)}")
            warns = alloc.get("validation_warnings", [])
            if warns:
                lines.append(f"- ⚠️ **Warnings:** {', '.join(str(w) for w in warns)}")
            lines.append("")


def _add_themes_and_pairs(themes: Any, pair_trades: Any, lines: List[str]) -> None:
    if themes:
        lines.append("## 5. Key Investment Themes")
        for th in themes:
            if isinstance(th, dict):
                lines.append(f"### {th.get('title', 'Theme')}")
                lines.append(f"- **Horizon:** {th.get('horizon', 'N/A')}")
                lines.append(f"- **Thesis:** {th.get('thesis', 'N/A')}")
            elif isinstance(th, str):
                lines.append(f"- **{th}**")
        lines.append("")

    # 6. Pair Trades (Canonical PairTradeStrategy + legacy field fallbacks)
    if pair_trades:
        lines.extend([
            "## 6. Recommended Tactical Pair Trades",
            "| Long Leg | Short Leg | Sizing / Confidence | Thesis | Risk / Stop-Loss |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for pt in pair_trades:
            if isinstance(pt, dict):
                l_asset = pt.get("long_leg") or pt.get("long_asset") or pt.get("long", "N/A")
                s_asset = pt.get("short_leg") or pt.get("short_asset") or pt.get("short", "N/A")
                pt_size = pt.get("sizing_guidance") or "-"
                pt_conf = str(pt.get("confidence", "-")).upper()
                pt_thesis = str(pt.get("thesis", "N/A")).replace("\n", " ")
                pt_rm = (
                    pt.get("stop_loss_trigger")
                    or pt.get("max_drawdown_limit")
                    or pt.get("risk_management")
                    or pt.get("risk_budget")
                    or "-"
                )
                lines.append(f"| **{l_asset}** | **{s_asset}** | {pt_size} ({pt_conf}) | {pt_thesis} | {pt_rm} |")
        lines.append("")
        lines.append("### Detailed Pair Trade Execution Playbooks")
        for idx, pt in enumerate(pair_trades, 1):
            if isinstance(pt, dict):
                l_asset = pt.get("long_leg") or pt.get("long_asset") or pt.get("long", "N/A")
                s_asset = pt.get("short_leg") or pt.get("short_asset") or pt.get("short", "N/A")
                lines.extend([
                    f"#### Pair {idx}: Long `{l_asset}` / Short `{s_asset}`",
                    f"- **Thesis:** {pt.get('thesis', 'N/A')}",
                    f"- **Catalyst:** {pt.get('catalyst', 'N/A')}",
                    f"- **Key Risk:** {pt.get('risk', 'N/A')}",
                    f"- **Instrument Proxy:** {pt.get('instrument_proxy', 'N/A')} | **Hedge Ratio:** `{pt.get('hedge_ratio', 'N/A')}` | **FX Handling:** `{pt.get('fx_handling', 'N/A')}`",
                    f"- **Sizing:** `{pt.get('sizing_guidance', 'N/A')}` | **Horizon:** `{pt.get('time_horizon', 'N/A')}` | **Confidence:** `{str(pt.get('confidence', 'medium')).upper()}`",
                    f"- **Entry Trigger:** {pt.get('entry_trigger', 'N/A')}",
                    f"- **Stop-Loss Trigger:** {pt.get('stop_loss_trigger', 'N/A')} | **Target Gain / Rebalance:** {pt.get('target_gain_or_rebalance', 'N/A')}",
                    f"- **Max Drawdown Limit:** `{pt.get('max_drawdown_limit', 'N/A')}` | **Review Frequency:** `{pt.get('review_frequency', 'N/A')}`",
                    f"- **Supporting Data:** {', '.join(str(sd) for sd in (pt.get('supporting_data') or [])) or 'None'}",
                    f"- **Observable Refs:** {', '.join(str(r) for r in (pt.get('observable_refs') or [])) or 'None'}",
                ])
                if pt.get("validation_warnings"):
                    lines.append(f"- ⚠️ **Warnings:** {', '.join(str(w) for w in pt['validation_warnings'])}")
                lines.append("")


def _add_risk_scenarios(risk_scenarios: Any, lines: List[str]) -> None:
    if risk_scenarios:
        lines.extend([
            "## 7. Tail Risk Mitigation Scenarios",
            "| Tail Risk / Scenario | Probability | Impact | Hedge Instruments / Action | Trigger Condition |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for sc in risk_scenarios:
            if isinstance(sc, dict):
                s_name = sc.get("tail_risk") or sc.get("scenario", "N/A")
                s_prob = sc.get("probability", "-")
                s_imp = sc.get("impact", sc.get("impact_severity", "-"))
                hedge_insts = sc.get("hedge_instruments")
                if isinstance(hedge_insts, list) and hedge_insts:
                    s_hedge = ", ".join(str(h) for h in hedge_insts)
                else:
                    s_hedge = sc.get("hedging_action", "-")
                s_trig = sc.get("trigger_to_activate") or sc.get("trigger_condition", "-")
                lines.append(f"| **{s_name}** | {s_prob} | {s_imp} | {s_hedge} | {s_trig} |")
        lines.append("")
        lines.append("### Detailed Tail Risk & Hedging Playbooks")
        for idx, sc in enumerate(risk_scenarios, 1):
            if isinstance(sc, dict):
                s_name = sc.get("tail_risk") or sc.get("scenario", "N/A")
                hedge_insts = ", ".join(str(h) for h in (sc.get("hedge_instruments") or [])) or sc.get("hedging_action", "N/A")
                ewi = ", ".join(str(e) for e in (sc.get("early_warning_indicators") or [])) or "None"
                lines.extend([
                    f"#### Risk {idx}: {s_name}",
                    f"- **Probability:** `{sc.get('probability', 'N/A')}` | **Impact:** `{sc.get('impact', sc.get('impact_severity', 'N/A'))}`",
                    f"- **Trigger to Activate:** {sc.get('trigger_to_activate') or sc.get('trigger_condition', 'N/A')}",
                    f"- **Hedge Instruments:** {hedge_insts} | **Hedge Size:** `{sc.get('hedge_size', 'N/A')}`",
                    f"- **Mitigation Strategy:** {sc.get('mitigation_strategy', 'N/A')}",
                    f"- **Cost / Tradeoff:** {sc.get('cost_or_tradeoff', 'N/A')}",
                    f"- **Volume Threshold:** `{sc.get('volume_threshold', 'N/A')}` | **Unwind / Cover Condition:** {sc.get('unwind_or_cover_condition', 'N/A')}",
                    f"- **Early Warning Indicators:** {ewi}",
                    f"- **Supporting Data:** {', '.join(str(sd) for sd in (sc.get('supporting_data') or [])) or 'None'}",
                ])
                if sc.get("validation_warnings"):
                    lines.append(f"- ⚠️ **Warnings:** {', '.join(str(w) for w in sc['validation_warnings'])}")
                lines.append("")


def _add_thai_stance(thailand_stance: Any, lines: List[str]) -> None:
    if thailand_stance and isinstance(thailand_stance, dict):
        lines.extend([
            "## 8. Thailand Market Stance & Microstructure",
            f"- **Rationale:** {thailand_stance.get('rationale', 'N/A')}",
        ])
        flow = thailand_stance.get("investor_flow", {})
        if flow:
            lines.append(
                f"- **SET Investor Flows (Net):** Foreign `{flow.get('foreign_net_mb', 'N/A')} MB` | "
                f"Institution `{flow.get('institution_net_mb', 'N/A')} MB` | "
                f"Proprietary `{flow.get('prop_net_mb', 'N/A')} MB` | "
                f"Retail `{flow.get('retail_net_mb', 'N/A')} MB`"
            )
        breadth = thailand_stance.get("market_breadth", {})
        if breadth:
            lines.append(
                f"- **SET Advance/Decline Ratio:** `{breadth.get('advance_decline_ratio', 'N/A')}x` "
                f"(Sentiment: `{breadth.get('sentiment', 'N/A')}`)"
            )
        val = thailand_stance.get("valuation", {})
        if val:
            lines.append(
                f"- **SET Valuation:** Trailing P/E `{val.get('pe_ratio', 'N/A')}x` | "
                f"P/BV `{val.get('pbv_ratio', 'N/A')}x` | "
                f"Dividend Yield `{val.get('dividend_yield', 'N/A')}%`"
            )
        gold = thailand_stance.get("physical_gold", {})
        if gold:
            unit = gold.get("unit", "THB")
            lines.append(f"- **GTA Bar Sell:** `{gold.get('bar_sell_thb', 'N/A')} {unit}`")
        if "policy_spread_bps" in thailand_stance:
            lines.append(f"- **Policy Rate Spread (Fed - BOT):** `{thailand_stance.get('policy_spread_bps')} bps`")
        if "yield_curve_spread_10y_2y_bps" in thailand_stance:
            lines.append(f"- **Thai Bond Yield Spread (10Y - 2Y):** `{thailand_stance.get('yield_curve_spread_10y_2y_bps')} bps`")
        lines.append("")


def _add_observable_registry(observables_raw: Any, lines: List[str]) -> None:
    obs_list = []
    if isinstance(observables_raw, dict):
        for k, v in observables_raw.items():
            if isinstance(v, dict):
                v_copy = dict(v)
                v_copy.setdefault("observable_id", k)
                obs_list.append(v_copy)
            elif hasattr(v, "model_dump"):
                d = v.model_dump(mode="json")
                d.setdefault("observable_id", k)
                obs_list.append(d)
            else:
                obs_list.append({"observable_id": k, "value": str(v)})
    elif isinstance(observables_raw, list):
        obs_list = [o if isinstance(o, dict) else (o.model_dump(mode="json") if hasattr(o, "model_dump") else {"value": str(o)}) for o in observables_raw]

    if obs_list:
        enriched_obs = []
        for obs in obs_list:
            reg_label, _ = _resolve_observable_region_and_scope(obs)
            enriched_obs.append((reg_label, str(obs.get("observable_id") or obs.get("id") or "N/A"), obs))
        enriched_obs.sort(key=lambda item: (item[0], item[1]))
        lines.extend([
            "## 9. Observable Registry & Primary Evidence Citations (Grouped by Country / Region)",
            f"Total referenced observables: `{len(obs_list)}` — **DO NOT MIX METRICS ACROSS COUNTRIES.**",
            "",
            "| Country / Region | Observable ID | Provider | Indicator | Value | Unit | Observed Date | Status |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for reg_label, o_id, obs in enriched_obs:
            o_prov = obs.get("provider", "N/A")
            o_ind = obs.get("indicator", "N/A")
            o_val = obs.get("value", "N/A")
            o_unit = obs.get("unit", "")
            o_date = obs.get("observed_at", obs.get("date", "N/A"))
            o_stat = obs.get("status", "ok")
            lines.append(f"| **{reg_label}** | `{o_id}` | {o_prov} | {o_ind} | {o_val} | {o_unit} | {o_date} | {o_stat} |")
        lines.append("")


def _add_references(report_references: List[Any], strategy_evidence: Any, lines: List[str]) -> None:
    if report_references or strategy_evidence:
        lines.append("## 12. Report Citations & Strategy Evidence")
        if report_references:
            lines.append("### Source Files & Report References")
            for ref in report_references:
                if isinstance(ref, dict):
                    label = ref.get("title") or ref.get("file_name") or ref.get("note_id") or ref.get("relative_path") or ref.get("path") or "Reference"
                    loc = ref.get("relative_path") or ref.get("path") or ref.get("url") or ""
                    sha = f" | sha256=`{ref['content_sha256']}`" if ref.get("content_sha256") else ""
                    extras = f" ({loc}{sha})" if loc else (f" ({sha.lstrip(' | ')})" if sha else "")
                    lines.append(f"- **{label}**{extras}: `{json.dumps(ref, ensure_ascii=False, default=str)}`")
                else:
                    lines.append(f"- `{ref}`")
        lines.extend(_format_strategy_evidence_lines(strategy_evidence))
        lines.append("")


def _add_regions(snapshot: MacroCorpusSnapshot, regional_assessments: Any, lines: List[str]) -> None:
    if isinstance(regional_assessments, dict) and regional_assessments:
        active_regions: List[Tuple[str, Dict[str, Any]]] = []
        empty_regions: List[str] = []
        for reg_name, reg_val in regional_assessments.items():
            if not isinstance(reg_val, dict):
                continue
            st_low = str(reg_val.get("economic_state") or "").strip().lower()
            has_score = any(reg_val.get(k) is not None for k in ("growth_score", "inflation_score", "monetary_score"))
            if (st_low and st_low not in ("unknown", "n/a")) or has_score or reg_val.get("fiscal_health"):
                active_regions.append((reg_name, reg_val))
            else:
                empty_regions.append(reg_name)
        lines.extend([
            "## 13. Regional Macroeconomic Assessments",
            "| Region | Economic State | Growth Score | Inflation Score | Monetary Score | Confidence | Coverage | Data Gaps |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for reg_name, reg_val in active_regions:
            gaps = reg_val.get("data_gaps") or []
            gap_str = ", ".join(str(g) for g in gaps) if gaps else "None"
            conf_raw = reg_val.get("confidence")
            cov_raw = reg_val.get("coverage")
            conf_txt = f"{float(conf_raw):.0%}" if isinstance(conf_raw, (int, float)) else "N/A"
            cov_txt = f"{float(cov_raw):.0%}" if isinstance(cov_raw, (int, float)) else "N/A"
            lines.append(
                f"| **{reg_name}** | `{reg_val.get('economic_state', 'Unknown')}` | "
                f"{_fmt_num_val(reg_val.get('growth_score'), 2, signed=True)} | "
                f"{_fmt_num_val(reg_val.get('inflation_score'), 2, signed=True)} | "
                f"{_fmt_num_val(reg_val.get('monetary_score'), 2, signed=True)} | "
                f"{conf_txt} | {cov_txt} | {gap_str} |"
            )
        lines.append("")
        if empty_regions:
            lines.append(
                f"- **Regions Without Verified Quantitative Regime Scores Yet:** `{', '.join(empty_regions)}`"
            )
        for reg_name, reg_val in active_regions:
            if reg_val.get("fiscal_health"):
                fh = reg_val["fiscal_health"]
                if isinstance(fh, dict):
                    freshness_suffix = ""
                    if reg_name.strip().lower() in ("thailand", "th"):
                        fh, freshness_suffix = _resolve_thailand_fiscal_health(fh, snapshot)
                    lines.append(
                        f"- **{reg_name} Fiscal Health:** Debt/GDP `{_fmt_num_val(fh.get('debt_to_gdp_pct'), 2, '%')}` "
                        f"(Limit `{_fmt_num_val(fh.get('statutory_limit_pct'), 1, '%')}`, "
                        f"Status `{fh.get('status', 'N/A')}`, Total Debt `{_fmt_num_val(fh.get('public_debt_million_thb'), 2, ' MB')}`){freshness_suffix}"
                    )
        lines.append("")


def _add_dashboard_indicators(dashboard_indicators: Any, lines: List[str]) -> None:
    if dashboard_indicators:
        lines.append("## 14. Current Quantitative Dashboard Indicators")
        if isinstance(dashboard_indicators, list):
            enriched_di: List[Tuple[str, str, Dict[str, Any]]] = []
            for di in dashboard_indicators:
                if not isinstance(di, dict):
                    continue
                canon_reg, _ = _resolve_observable_region_and_scope(di)
                enriched_di.append((canon_reg, str(di.get("indicator_id") or "N/A"), di))
            enriched_di.sort(key=lambda item: (item[0], item[1]))
            lines.extend([
                f"Total current indicators in snapshot: `{len(enriched_di)}`",
                "",
                "| Indicator | ID | Country / Region | Value | Unit | Observed At | Provider | Status |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for canon_reg, ind_id, di in enriched_di:
                val_txt = di.get("display_value") if di.get("display_value") not in (None, "") else di.get("value", "N/A")
                lines.append(
                    f"| {di.get('label', ind_id)} | `{ind_id}` | "
                    f"**{canon_reg}** | `{val_txt}` | {di.get('unit', '')} | "
                    f"`{di.get('observed_at', 'N/A')}` | {di.get('provider', 'N/A')} | `{di.get('status', 'ok')}` |"
                )
        elif isinstance(dashboard_indicators, dict):
            lines.extend([
                "| Indicator ID | Value | Unit | Observed At | Provider |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for dk, dv in dashboard_indicators.items():
                if isinstance(dv, dict):
                    lines.append(
                        f"| `{dk}` | `{dv.get('display_value', dv.get('value', 'N/A'))}` | {dv.get('unit', '')} | "
                        f"`{dv.get('observed_at', dv.get('date', 'N/A'))}` | {dv.get('provider', 'N/A')} |"
                    )
                else:
                    lines.append(f"| `{dk}` | `{dv}` | | | |")
        lines.append("")


def format_current_macro_report(snapshot: MacroCorpusSnapshot) -> str:
    """Part 01: Full text and structured metrics of the latest Macro Strategy Report.

    Fixes C05: Supports canonical asset_allocation, focus_themes, dict/list observable_registry,
    and all risk/evidence/probabilities fields.
    """
    raw_rep = snapshot.latest_report
    if not raw_rep:
        return "# Current Macro Strategy Report\n\n*No active Macro Strategy report is available in the vault.*"
    rep = sanitize_macro_report_copy(raw_rep)

    report_id = rep.get("strategy_report_id") or rep.get("report_id") or "Unknown"
    evaluated_at = rep.get("evaluated_at", "Unknown")
    time_horizon = rep.get("time_horizon", "3-6 Months")
    conviction = rep.get("conviction_level", "medium")
    alignment = rep.get("quant_narrative_alignment", "aligned")
    divergence_note = rep.get("divergence_note", "")

    regime_label, confidence_str = _regime_and_confidence(rep, conviction)

    allocations = rep.get("asset_allocation") or rep.get("allocations") or []
    themes = rep.get("focus_themes") or rep.get("themes") or []
    pair_trades = rep.get("pair_trades") or []
    risk_scenarios = rep.get("risk_scenarios") or []
    regime_probs = rep.get("regime_probabilities") or {}
    regime_evidences = rep.get("regime_evidence") or []
    thailand_stance = rep.get("thailand_market_stance") or {}
    sector_analysis = rep.get("sector_analysis")
    assumptions = rep.get("key_assumptions") or []
    val_warnings = rep.get("validation_warnings") or []
    stale_warnings = rep.get("stale_data_warnings") or []
    data_timestamp_notes = rep.get("data_timestamp_notes") or []
    report_references = _report_sources(rep)
    strategy_evidence = rep.get("strategy_report_evidence")
    observables_raw = rep.get("observable_registry") or {}
    regional_assessments = rep.get("regional_assessments") or {}
    dashboard_indicators = rep.get("dashboard_indicators") or []

    lines = [
        f"# Current Macro Strategy Report ({report_id})",
        "",
        f"- **Evaluated At:** `{evaluated_at}`",
        f"- **Strategy Report ID:** `{report_id}`",
        f"- **Overall Regime:** `{regime_label}` (Confidence: `{confidence_str}`)",
        f"- **Time Horizon:** `{time_horizon}`",
        f"- **Conviction Level:** `{str(conviction).upper()}`",
        f"- **Quant-Narrative Alignment:** `{alignment}`",
    ]
    if rep.get("generated_by"):
        lines.append(f"- **Generated By:** `{rep.get('generated_by')}`")
    if divergence_note:
        lines.append(f"- **Divergence Note:** {divergence_note}")
    lines.append("")

    # 1. Executive Summary
    _add_summary(rep, lines)

    # 2. Key Assumptions
    if assumptions:
        lines.extend([
            "## 2. Key Macroeconomic Assumptions",
        ])
        for asm in assumptions:
            lines.append(f"- {asm}")
        lines.append("")

    # 3. Regime Evidence & Probabilities
    _add_regime_evidence(regime_probs, regime_evidences, lines)

    # 4. Asset Allocation Table & Detailed Rationale
    _add_allocations(time_horizon, allocations, lines)

    # 5. Key Themes
    _add_themes_and_pairs(themes, pair_trades, lines)

    # 7. Risk Scenarios (Canonical RiskMitigationScenario + legacy field fallbacks)
    _add_risk_scenarios(risk_scenarios, lines)

    # 8. Thailand Market Stance
    _add_thai_stance(thailand_stance, lines)

    # 9. Complete Observable Registry (C05: Dict or List handled)
    _add_observable_registry(observables_raw, lines)

    # 10. Audit Warnings & Data Timestamp Notes (always rendered to preserve sequential numbering)
    lines.append("## 10. Integrity Warnings & Guardrail Flags")
    if val_warnings or stale_warnings or data_timestamp_notes:
        for w in val_warnings:
            lines.append(f"- ⚠️ **Validation:** {w}")
        for sw in stale_warnings:
            lines.append(f"- ⏳ **Stale Data:** {sw}")
        for note in data_timestamp_notes:
            lines.append(f"- 🕒 **Data Timestamp Note:** {note}")
    else:
        lines.append("- No active validation or stale data warnings.")
    lines.append("")

    # 11. Sector Analysis (Strategy Report View — supports canonical dict and legacy list)
    lines.extend(_format_sector_analysis_lines(sector_analysis))

    # 12. Report References & Strategy Report Evidence
    _add_references(report_references, strategy_evidence, lines)

    # 13. Regional Macroeconomic Assessments (Multi-Region Quantitative Regime Grid)
    _add_regions(snapshot, regional_assessments, lines)

    # 14. Current Quantitative Dashboard Indicators (All Regions)
    _add_dashboard_indicators(dashboard_indicators, lines)

    # Embedded raw markdown narrative if present
    raw_md = rep.get("raw_markdown") or rep.get("markdown_content") or rep.get("content_md")
    if raw_md:
        lines.extend([
            "## 15. Full Analyst Narrative (Markdown)",
            "",
            str(raw_md),
            "",
        ])

    return "\n".join(lines)


def format_historical_reports(snapshot: MacroCorpusSnapshot) -> str:
    """Part 02: Historical Strategy Reports retained in the vault.

    Fixes C06: Formats ALL retained reports without arbitrary truncation.
    """
    history = snapshot.historical_reports
    if not history:
        return "# Historical Macro Strategy Reports\n\n*No historical strategy reports retained in archive.*"

    lines = [
        "# Historical Macro Strategy Reports Archive",
        "",
        f"Total retained reports in scope: `{len(history)}`",
        "",
        "| Report ID | Evaluated At | Regime | Conviction | Time Horizon | Asset Stances |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for item in history:
        rid = item.get("strategy_report_id") or item.get("report_id") or item.get("_file_origin", "Unknown")
        ev_at = str(item.get("evaluated_at", "N/A"))[:10]
        regime = item.get("regime", {})
        if isinstance(regime, dict):
            reg_name = regime.get("current_regime") or item.get("overall_regime", "N/A")
        else:
            reg_name = item.get("overall_regime") or str(regime)
        conv = str(item.get("conviction_level", "N/A")).upper()
        horiz = item.get("time_horizon", "-")
        allocs = item.get("asset_allocation") or item.get("allocations") or []
        alloc_summary = ", ".join(
            f"{a.get('asset_class')}:{a.get('stance')}" for a in allocs if isinstance(a, dict)
        ) or "None"
        lines.append(f"| `{rid}` | `{ev_at}` | `{reg_name}` | `{conv}` | `{horiz}` | {alloc_summary} |")

    lines.append("")
    lines.append("## Detailed Records for All Retained Historical Reports")
    lines.append("")

    latest_hy_safe = is_false_credit_spread_warning(
        (snapshot.latest_report or {}).get("observable_registry") if isinstance(snapshot.latest_report, dict) else None
    )
    for idx, raw_item in enumerate(history, start=1):
        item = (
            sanitize_macro_report_copy(
                raw_item,
                suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                strip_legacy_missing_spread_disclaimer=True,
            )
            if isinstance(raw_item, dict)
            else raw_item
        )
        rid = item.get("strategy_report_id") or item.get("report_id") or item.get("_file_origin", "Unknown")
        summary_text = (
            item.get("summary")
            or item.get("executive_summary")
            or item.get("conviction_rationale")
            or "N/A"
        )
        h_regime = item.get("overall_regime")
        if not h_regime:
            raw_reg = item.get("regime")
            h_regime = raw_reg.get("current_regime") if isinstance(raw_reg, dict) else raw_reg
        file_orig = item.get("_file_relative") or item.get("_file_origin") or "Vault"
        lines.extend([
            f"### {idx}. Report: {rid}",
            f"- **Evaluated At:** `{item.get('evaluated_at', 'N/A')}`",
            f"- **Source File:** `{file_orig}`",
            f"- **Overall Regime:** `{h_regime or 'N/A'}`",
            f"- **Conviction:** `{item.get('conviction_level', 'N/A')}`",
            f"- **Executive Summary:** {summary_text}",
            "",
        ])
        h_allocs = item.get("asset_allocation") or item.get("allocations") or []
        if h_allocs and isinstance(h_allocs, list):
            lines.extend([
                "| Asset Class | Stance | Delta | Rationale |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for ha in h_allocs:
                if isinstance(ha, dict):
                    h_delta = (
                        ha.get("allocation_delta")
                        or ha.get("delta")
                        or ha.get("weight_pct")
                        or ha.get("target_pct")
                        or "-"
                    )
                    lines.append(f"| {ha.get('asset_class', 'N/A')} | {ha.get('stance', 'N/A')} | {h_delta} | {str(ha.get('rationale', '-')).replace(chr(10), ' ')} |")
            lines.append("")

        h_assumptions = item.get("key_assumptions") or []
        if h_assumptions:
            lines.append("**Key Assumptions:**")
            for asm in h_assumptions:
                lines.append(f"- {asm}")
            lines.append("")

        h_themes = item.get("focus_themes") or item.get("themes") or []
        if h_themes:
            lines.append("**Key Themes:**")
            for th in h_themes:
                if isinstance(th, dict):
                    lines.append(f"- **{th.get('title', 'Theme')}** ({th.get('horizon', 'N/A')}): {th.get('thesis', 'N/A')}")
                else:
                    lines.append(f"- {th}")
            lines.append("")

        h_pairs = item.get("pair_trades") or []
        if h_pairs:
            lines.append("**Pair Trades:**")
            for pt in h_pairs:
                if isinstance(pt, dict):
                    l_leg = pt.get("long_leg") or pt.get("long_asset") or pt.get("long", "N/A")
                    s_leg = pt.get("short_leg") or pt.get("short_asset") or pt.get("short", "N/A")
                    lines.append(
                        f"- **Long `{l_leg}` / Short `{s_leg}`** ({pt.get('sizing_guidance', '-')}, {str(pt.get('confidence', '-')).upper()}): {pt.get('thesis', 'N/A')}"
                    )
                else:
                    lines.append(f"- {pt}")
            lines.append("")

        h_risks = item.get("risk_scenarios") or []
        if h_risks:
            lines.append("**Tail Risk Scenarios:**")
            for sc in h_risks:
                if isinstance(sc, dict):
                    s_name = sc.get("tail_risk") or sc.get("scenario", "N/A")
                    hedges = sc.get("hedge_instruments")
                    hedge_txt = ", ".join(str(h) for h in hedges) if isinstance(hedges, list) and hedges else sc.get("hedging_action", "-")
                    trig = sc.get("trigger_to_activate") or sc.get("trigger_condition", "-")
                    lines.append(
                        f"- **{s_name}** (Prob: `{sc.get('probability', '-')}`, Impact: `{sc.get('impact', sc.get('impact_severity', '-'))}`): Hedge={hedge_txt} | Trigger={trig}"
                    )
                else:
                    lines.append(f"- {sc}")
            lines.append("")

    return "\n".join(lines)


def _add_yield_curve(obs: Dict[str, Any], lines: List[str]) -> None:
    yc_status, yc_key, yc_raw = _extract_obs_payload(obs, "us_yield_curve", "yield_curve")
    lines.extend([
        "## 1. US Treasury Yield Curve",
        f"- **Status:** `{yc_status}`",
        f"- **Cache Key:** `{yc_key if yc_status != 'missing' else 'treasury:yield_curve:latest'}`",
    ])
    if yc_status.startswith("cached") and yc_raw:
        data = yc_raw
        obs_dt = data.get("observation_date") or data.get("as_of_date") or data.get("date") or "N/A"
        lines.append(f"- **Observation Date:** `{obs_dt}`")
        if data.get("spread_10y_2y_bps") is not None:
            lines.append(f"- **10Y - 2Y Spread:** `{_fmt_num_val(data.get('spread_10y_2y_bps'), 1, ' bps', signed=True)}`")
        if data.get("spread_10y_3m_bps") is not None:
            lines.append(f"- **10Y - 3M Spread:** `{_fmt_num_val(data.get('spread_10y_3m_bps'), 1, ' bps', signed=True)}`")

        rates_raw = data.get("yields") if data.get("yields") is not None else data.get("rates")
        tenor_pairs: List[Tuple[str, Any]] = []
        if isinstance(rates_raw, list):
            for pt in rates_raw:
                if isinstance(pt, dict):
                    mat = str(pt.get("maturity") or pt.get("tenor") or "N/A")
                    tenor_pairs.append((mat, pt.get("yield_percent", pt.get("value"))))
        elif isinstance(rates_raw, dict):
            tenor_pairs = [(str(k), v) for k, v in rates_raw.items()]

        if tenor_pairs:
            rate_lookup = {str(k).upper().replace(" ", "").replace("-", ""): v for k, v in tenor_pairs}
            r_3m = rate_lookup.get("3M") or rate_lookup.get("3MO") or rate_lookup.get("3MONTH")
            r_2y = rate_lookup.get("2Y") or rate_lookup.get("2YR") or rate_lookup.get("2YEAR")
            lines.extend([
                "",
                "| Tenor | Yield (%) | Spread vs 3M (bps) | Spread vs 2Y (bps) |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for tenor, y_val in tenor_pairs:
                y_str = f"{float(y_val):.3f}%" if isinstance(y_val, (int, float)) else "N/A"
                sp_3m = (
                    f"{(float(y_val) - float(r_3m)) * 100:+.1f}"
                    if isinstance(r_3m, (int, float)) and isinstance(y_val, (int, float))
                    else "-"
                )
                sp_2y = (
                    f"{(float(y_val) - float(r_2y)) * 100:+.1f}"
                    if isinstance(r_2y, (int, float)) and isinstance(y_val, (int, float))
                    else "-"
                )
                lines.append(f"| **{tenor}** | {y_str} | {sp_3m} | {sp_2y} |")
        elif isinstance(data, dict):
            lines.append(f"```json\n{json.dumps(data, ensure_ascii=False, indent=2, default=str)}\n```")
        lines.append("")
    else:
        lines.append("*US Treasury Yield Curve data is not cached.*")
        lines.append("")


def _add_financial_stress(obs: Dict[str, Any], lines: List[str]) -> None:
    fsi_status, fsi_key, f_data = _extract_obs_payload(obs, "ofr_financial_stress", "financial_stress")
    lines.extend([
        "## 2. OFR Financial Stress Index (FSI)",
        f"- **Status:** `{fsi_status}`",
        f"- **Cache Key:** `{fsi_key if fsi_status != 'missing' else 'ofr:fsi:latest'}`",
    ])
    if fsi_status.startswith("cached") and isinstance(f_data, dict) and f_data:
        fsi_val = f_data.get("fsi_value", f_data.get("latest_value", f_data.get("value", "N/A")))
        fsi_dt = f_data.get("as_of_date", f_data.get("latest_date", f_data.get("date", "N/A")))
        lines.append(f"- **Index Value:** `{fsi_val}`")
        lines.append(f"- **As of Date:** `{fsi_dt}`")
        if f_data.get("regime_label"):
            lines.append(f"- **Regime Label:** `{f_data.get('regime_label')}`")
        if f_data.get("published_at"):
            lines.append(f"- **Published At:** `{f_data.get('published_at')}`")
        cats = f_data.get("categories") or f_data.get("components") or []
        cat_rows: List[Tuple[str, Any]] = []
        if isinstance(cats, list):
            for c in cats:
                if isinstance(c, dict):
                    cat_rows.append((str(c.get("label") or c.get("name") or "Component"), c.get("value")))
        elif isinstance(cats, dict):
            cat_rows = [(str(k), v) for k, v in cats.items()]
        if cat_rows:
            lines.extend([
                "",
                "| Category Component | Contribution Value |",
                "| :--- | :--- |",
            ])
            for c_name, c_val in cat_rows:
                lines.append(f"| **{c_name}** | `{_fmt_num_val(c_val, 3, signed=True) if isinstance(c_val, (int, float)) else c_val}` |")
        trend = f_data.get("trend_90d") or []
        if isinstance(trend, list) and trend:
            vals = [float(p["value"]) for p in trend if isinstance(p, dict) and isinstance(p.get("value"), (int, float))]
            dates = [str(p.get("date", "")) for p in trend if isinstance(p, dict) and p.get("date")]
            if vals:
                lines.append(
                    f"- **90D Trend ({dates[0] if dates else 'N/A'} -> {dates[-1] if dates else 'N/A'}, {len(trend)} obs):** "
                    f"Min `{min(vals):+.3f}`, Max `{max(vals):+.3f}`, Start `{vals[0]:+.3f}`, End `{vals[-1]:+.3f}`"
                )
            lines.extend(["", "| Trend Date | FSI Value |", "| :--- | :--- |"])
            for p in trend:
                if isinstance(p, dict):
                    pv = p.get("value")
                    pv_str = _fmt_num_val(pv, 3, signed=True) if isinstance(pv, (int, float)) else str(pv or "N/A")
                    lines.append(f"| `{p.get('date', 'N/A')}` | `{pv_str}` |")
        lines.append("")
    else:
        lines.append("*OFR Financial Stress Index data is not cached.*")
        lines.append("")


def _add_futures_positions(obs: Dict[str, Any], lines: List[str]) -> None:
    lines.append("## 3. CFTC Commitments of Traders (COT) — Metals Positioning")
    for cot_obs_key, metal_label, default_ck, optional_if_missing in [
        ("gold_cot", "Gold (COMEX #088691)", "cftc:cot:disagg:088691", False),
        ("silver_cot", "Silver (COMEX #084691)", "cftc:cot:disagg:084691", True),
        ("copper_cot", "Copper (COMEX #085692)", "cftc:cot:disagg:085692", True),
        ("platinum_cot", "Platinum (COMEX #076651)", "cftc:cot:disagg:076651", True),
    ]:
        cot_status, cot_ck, cot_data = _extract_obs_payload(obs, cot_obs_key)
        if optional_if_missing and cot_status == "missing":
            continue
        lines.extend([
            f"### {metal_label}",
            f"- **Status:** `{cot_status}`",
            f"- **Cache Key:** `{cot_ck if cot_status != 'missing' else default_ck}`",
        ])
        if cot_status.startswith("cached") and isinstance(cot_data, dict) and cot_data:
            rpt_dt = cot_data.get("as_of_date") or cot_data.get("report_date") or "N/A"
            oi_val = cot_data.get("open_interest")
            lines.append(f"- **Report Date:** `{rpt_dt}` (Published: `{cot_data.get('published_at', 'N/A')}`, Type: `{cot_data.get('report_type', 'Disaggregated')}`)")
            lines.append(f"- **Open Interest:** `{_fmt_num_val(oi_val, 0)}`")
            if cot_data.get("net_managed_money") is not None:
                lines.append(f"- **Managed Money Net:** `{_fmt_num_val(cot_data.get('net_managed_money'), 0, signed=True)}` contracts")
            if cot_data.get("percentile_52w") is not None or cot_data.get("non_commercial_percentile") is not None:
                pct_val = cot_data.get("percentile_52w", cot_data.get("non_commercial_percentile"))
                pct_lbl = "52W" if cot_data.get("percentile_52w") is not None else "3Y"
                lines.append(f"- **Net Positioning Percentile ({pct_lbl}):** `{_fmt_num_val(pct_val, 1, '%')}`")
            # Legacy fields fallback if present
            if cot_data.get("commercial_net") is not None or cot_data.get("non_commercial_net") is not None:
                lines.append(f"- **Commercial Net:** `{cot_data.get('commercial_net', 'N/A')}` | **Non-Commercial Net:** `{cot_data.get('non_commercial_net', 'N/A')}`")

            trader_classes = [
                ("Managed Money", cot_data.get("managed_money")),
                ("Swap Dealers", cot_data.get("swap_dealers")),
                ("Producer/Merchant", cot_data.get("producer_merchant")),
                ("Other Reportables", cot_data.get("other_reportables")),
                ("Non-Reportables", cot_data.get("non_reportables")),
            ]
            has_classes = any(isinstance(_as_dict(tc_val), dict) for _, tc_val in trader_classes)
            if has_classes:
                lines.extend([
                    "",
                    "| Trader Category | Long Contracts | Short Contracts | Spread Contracts | Net Contracts | % OI Long | % OI Short | 1W Long Chg | 1W Short Chg | 1W Net Change |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                try:
                    oi_num = float(oi_val) if oi_val is not None else 0.0
                except (TypeError, ValueError):
                    oi_num = 0.0
                for tc_name, raw_tc_val in trader_classes:
                    tc_val = _as_dict(raw_tc_val)
                    if not isinstance(tc_val, dict):
                        continue
                    long_c = tc_val.get("long_contracts")
                    short_c = tc_val.get("short_contracts")
                    spread_c = tc_val.get("spread_contracts")
                    net_c = tc_val.get("net_contracts")
                    if net_c is None and isinstance(long_c, (int, float)) and isinstance(short_c, (int, float)):
                        net_c = long_c - short_c
                    pct_l = tc_val.get("pct_of_oi_long")
                    if pct_l is None and oi_num > 0 and isinstance(long_c, (int, float)):
                        pct_l = (float(long_c) / oi_num) * 100.0
                    pct_s = tc_val.get("pct_of_oi_short")
                    if pct_s is None and oi_num > 0 and isinstance(short_c, (int, float)):
                        pct_s = (float(short_c) / oi_num) * 100.0
                    chg_l = tc_val.get("change_long")
                    chg_s = tc_val.get("change_short")
                    chg_net = tc_val.get("change_1w_net")
                    if chg_net is None and isinstance(chg_l, (int, float)) and isinstance(chg_s, (int, float)):
                        chg_net = chg_l - chg_s
                    lines.append(
                        f"| **{tc_name}** | {_fmt_num_val(long_c, 0)} | "
                        f"{_fmt_num_val(short_c, 0)} | "
                        f"{_fmt_num_val(spread_c, 0)} | "
                        f"{_fmt_num_val(net_c, 0, signed=True)} | "
                        f"{_fmt_num_val(pct_l, 1, '%')} | "
                        f"{_fmt_num_val(pct_s, 1, '%')} | "
                        f"{_fmt_num_val(chg_l, 0, signed=True)} | "
                        f"{_fmt_num_val(chg_s, 0, signed=True)} | "
                        f"{_fmt_num_val(chg_net, 0, signed=True)} |"
                    )
            lines.append("")
        else:
            lines.append(f"*CFTC {metal_label} COT data is not cached.*")
            lines.append("")


def _add_volatility(lines: List[str], vol_data: Any, vol_status: str) -> None:
    if vol_status.startswith("cached") and vol_data:
        vol_items: List[Dict[str, Any]] = []
        if isinstance(vol_data, dict) and ("index_symbol" in vol_data or "implied_volatility" in vol_data or "value" in vol_data):
            vol_items.append(vol_data)
        elif isinstance(vol_data, dict):
            for ck_k, ck_v in vol_data.items():
                cv = _as_dict(ck_v)
                if isinstance(cv, dict):
                    vol_items.append({"_key": ck_k, **cv})
        if vol_items:
            lines.extend([
                "### Commodity Volatility Breakdown (OVX / GVZ / VXSLV)",
                "| Index | Underlying | Close Date | Implied Vol | 1D Change | 52W Percentile | Regime |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for vi in vol_items:
                idx = vi.get("index_symbol") or vi.get("symbol") or vi.get("_key", "N/A")
                iv_val = vi.get("implied_volatility", vi.get("value"))
                lines.append(
                    f"| **{idx}** | {vi.get('underlying_instrument', '-')} | `{vi.get('close_date', vi.get('as_of_date', 'N/A'))}` | "
                    f"`{_fmt_num_val(iv_val, 2)}` | `{_fmt_num_val(vi.get('change_1d_points'), 2, signed=True)}` | "
                    f"`{_fmt_num_val(vi.get('percentile_52w'), 1, '%')}` | {vi.get('regime_label', '-')} |"
                )
            lines.append("")


def _add_treasury_auctions(
    lines: List[str], a10_status: str, a10_data: Any, a13_data: Any, a13_status: str, recent_auc_data: Any,
    recent_auc_status: str,
) -> None:
    demand_rows: List[Tuple[str, Dict[str, Any]]] = []
    auction_history_rows: List[Tuple[str, Dict[str, Any]]] = []

    def _collect_auction_payload(label: str, payload: Any) -> None:
        if isinstance(payload, dict):
            if "latest_auction_date" in payload:
                demand_rows.append((label, payload))
            elif "auction_date" in payload:
                auction_history_rows.append((label, payload))
            else:
                for sub_k, sub_v in payload.items():
                    _collect_auction_payload(f"{label} ({sub_k})", sub_v)
        elif isinstance(payload, list):
            for row in payload:
                rd = _as_dict(row)
                if isinstance(rd, dict):
                    if "latest_auction_date" in rd:
                        demand_rows.append((label, rd))
                    else:
                        row_term = f"{rd.get('security_term', '')} {rd.get('security_type', '')}".strip() or label
                        auction_history_rows.append((row_term, rd))

    for a_st, ad, term_label in [
        (a10_status, a10_data, "10-Year Note"),
        (a13_status, a13_data, "13-Week Bill"),
        (recent_auc_status, recent_auc_data, "Recent Auctions"),
    ]:
        if a_st.startswith("cached") and ad:
            _collect_auction_payload(term_label, ad)

    if demand_rows:
        lines.extend([
            "### US Treasury Auction Demand Metrics",
            "| Security Term | Latest Auction Date | High Yield/Rate | Bid-to-Cover | Prior Mean BTC | Demand Delta |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for term_label, ad in demand_rows:
            rate_val = ad.get("latest_high_yield")
            if rate_val is None:
                rate_val = ad.get("latest_high_investment_rate")
            if rate_val is None:
                rate_val = ad.get("latest_high_discount_rate")
            lines.append(
                f"| **{term_label}** | {ad.get('latest_auction_date', 'N/A')} | "
                f"{rate_val if rate_val is not None else 'N/A'} | "
                f"{ad.get('latest_bid_to_cover_ratio', 'N/A')} | "
                f"{ad.get('prior_mean_bid_to_cover', 'N/A')} | "
                f"{ad.get('demand_delta', 'N/A')} |"
            )
        lines.append("")

    if auction_history_rows:
        lines.extend([
            "### US Treasury Completed Auction History",
            "| Security | Auction Date | Issue Date | High Yield/Rate | Bid-to-Cover | Offering (USD) | Accepted (USD) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for term_label, row in auction_history_rows:
            rate_val = row.get("high_yield")
            if rate_val is None:
                rate_val = row.get("high_investment_rate")
            if rate_val is None:
                rate_val = row.get("high_discount_rate")
            sec_desc = f"{row.get('security_term', '')} {row.get('security_type', '')}".strip() or term_label
            lines.append(
                f"| **{sec_desc}** | `{row.get('auction_date', 'N/A')}` | `{row.get('issue_date', 'N/A')}` | "
                f"`{_fmt_num_val(rate_val, 3, '%')}` | `{_fmt_num_val(row.get('bid_to_cover_ratio'), 2)}` | "
                f"`{_fmt_num_val(row.get('offering_amount_usd'), 0)}` | `{_fmt_num_val(row.get('total_accepted_usd'), 0)}` |"
            )
        lines.append("")


def _add_national_debt(lines: List[str], debt_status: str, debt_data: Any) -> None:
    if debt_status.startswith("cached") and debt_data:
        lines.append("### US National Debt Public Accounting")
        debt_rows: List[Dict[str, Any]] = []
        if isinstance(debt_data, list):
            debt_rows = [_as_dict(r) for r in debt_data if isinstance(_as_dict(r), dict)]
        elif isinstance(debt_data, dict):
            if any(k in debt_data for k in ("record_date", "total_public_debt_usd", "total_public_debt_mil")):
                debt_rows = [debt_data]
            else:
                seen_dates: set[str] = set()
                for sub_val in debt_data.values():
                    sub_items = sub_val if isinstance(sub_val, list) else [sub_val]
                    for item in sub_items:
                        d_item = _as_dict(item)
                        if isinstance(d_item, dict) and any(
                            k in d_item for k in ("record_date", "total_public_debt_usd", "total_public_debt_mil")
                        ):
                            rdate = str(d_item.get("record_date") or "")
                            if rdate and rdate in seen_dates:
                                continue
                            if rdate:
                                seen_dates.add(rdate)
                            debt_rows.append(d_item)
                debt_rows.sort(key=lambda r: str(r.get("record_date") or ""), reverse=True)

        if len(debt_rows) == 1:
            dr0 = debt_rows[0]
            lines.extend([
                f"- **Record Date:** `{dr0.get('record_date', 'N/A')}`",
                f"- **Total Public Debt:** `{_fmt_usd_val(dr0.get('total_public_debt_usd', dr0.get('total_public_debt_mil')), 2)}`",
                f"- **Debt Held by Public:** `{_fmt_usd_val(dr0.get('debt_held_by_public_usd'), 2)}`",
                f"- **Intragovernmental Holdings:** `{_fmt_usd_val(dr0.get('intragovernmental_holdings_usd'), 2)}`",
                "",
            ])
        elif len(debt_rows) > 1:
            latest_d = debt_rows[0]
            lines.extend([
                f"- **Latest Record Date:** `{latest_d.get('record_date', 'N/A')}` | **Total Public Debt:** `{_fmt_usd_val(latest_d.get('total_public_debt_usd', latest_d.get('total_public_debt_mil')), 2)}` | **Observations:** `{len(debt_rows)}`",
                "",
                "| Record Date | Total Public Debt (USD) | Debt Held by Public (USD) | Intragovernmental Holdings (USD) |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for dr in debt_rows:
                lines.append(
                    f"| `{dr.get('record_date', 'N/A')}` | "
                    f"`{_fmt_usd_val(dr.get('total_public_debt_usd', dr.get('total_public_debt_mil')), 2)}` | "
                    f"`{_fmt_usd_val(dr.get('debt_held_by_public_usd'), 2)}` | "
                    f"`{_fmt_usd_val(dr.get('intragovernmental_holdings_usd'), 2)}` |"
                )
            lines.append("")
        else:
            lines.append(f"```json\n{json.dumps(debt_data, ensure_ascii=False, indent=2, default=str)}\n```")
            lines.append("")


def _add_funding_and_margin(
    lines: List[str], nyfed_status: str, nyfed_data: Any, finra_data: Any, finra_status: str,
) -> None:
    if nyfed_status.startswith("cached") and isinstance(nyfed_data, dict):
        lines.append(f"### NY Fed Reference Rates (As of `{nyfed_data.get('as_of', 'N/A')}`)")
        ny_rates = nyfed_data.get("rates") or []
        if isinstance(ny_rates, list) and ny_rates:
            lines.extend([
                "| Rate | Label | Effective Date | Rate (%) | Volume ($B) | Target Range |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for rr in ny_rates:
                if not isinstance(rr, dict):
                    continue
                t_from, t_to = rr.get("target_rate_from"), rr.get("target_rate_to")
                tgt = f"{t_from:.2f}%-{t_to:.2f}%" if t_from is not None and t_to is not None else "-"
                lines.append(
                    f"| **{rr.get('code', 'N/A')}** | {rr.get('label', '')} | `{rr.get('effective_date', 'N/A')}` | "
                    f"`{_fmt_num_val(rr.get('rate_percent'), 2, '%')}` | `{_fmt_num_val(rr.get('volume_in_billions'), 1)}` | {tgt} |"
                )
        spreads = nyfed_data.get("spreads_bps") or {}
        if isinstance(spreads, dict) and spreads:
            sp_txt = ", ".join(f"{k}: `{v:+.1f} bps`" if isinstance(v, (int, float)) else f"{k}: `{v}`" for k, v in spreads.items())
            lines.append(f"- **Money Market Spreads:** {sp_txt}")
        lines.append("")

    if finra_status.startswith("cached") and isinstance(finra_data, dict):
        if "short_pct" in finra_data or "short_volume" in finra_data:
            lines.extend([
                f"### FINRA Consolidated Short Volume (`{finra_data.get('symbol', 'Market')}` | Report Date: `{finra_data.get('report_date', 'N/A')}`)",
                f"- **Short Ratio:** `{_fmt_num_val(finra_data.get('short_pct'), 2, '%')}` "
                f"(Short Vol: `{_fmt_num_val(finra_data.get('short_volume'), 0)}` / Total FINRA Vol: `{_fmt_num_val(finra_data.get('finra_reported_total_volume'), 0)}`)",
                "",
            ])
        else:
            finra_rows = [
                (sym, _as_dict(entry))
                for sym, entry in sorted(finra_data.items())
                if isinstance(_as_dict(entry), dict)
            ]
            if finra_rows:
                lines.extend([
                    f"### FINRA Consolidated Short Volume Multi-Symbol Snapshot (`{len(finra_rows)}` Symbols)",
                    "| Symbol | Report Date | Short Vol | Exempt Vol | FINRA Total Vol | Short % |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for sym, fd in finra_rows:
                    lines.append(
                        f"| `{fd.get('symbol', sym)}` | `{fd.get('report_date', 'N/A')}` | "
                        f"{_fmt_num_val(fd.get('short_volume'), 0)} | {_fmt_num_val(fd.get('short_exempt_volume'), 0)} | "
                        f"{_fmt_num_val(fd.get('finra_reported_total_volume'), 0)} | `{_fmt_num_val(fd.get('short_pct'), 2, '%')}` |"
                    )
                lines.append("")


def _add_fred_series(lines: List[str], fred_data: Any, fred_status: str) -> None:
    if fred_status.startswith("cached") and fred_data:
        fred_items: List[Dict[str, Any]] = []
        if isinstance(fred_data, dict) and "series_id" in fred_data:
            fred_items.append(fred_data)
        elif isinstance(fred_data, dict):
            for fk, fv in fred_data.items():
                fd = _as_dict(fv)
                if isinstance(fd, dict):
                    fred_items.append(fd)
        if fred_items:
            lines.append("### FRED Official Macroeconomic Time Series")
            for fs in fred_items:
                pts = fs.get("points") or fs.get("observations") or []
                latest_pt = pts[-1] if isinstance(pts, list) and pts else None
                latest_str = (
                    f"`{latest_pt.get('value')}` on `{latest_pt.get('date')}`"
                    if isinstance(latest_pt, dict)
                    else "N/A"
                )
                lines.append(
                    f"#### `{fs.get('series_id', 'FRED')}` — {fs.get('label', 'Series')} "
                    f"(Source: `{fs.get('source', 'FRED')}` | Freq: `{fs.get('frequency', '-')}` | Unit: `{fs.get('unit', '-')}` | Latest: {latest_str})"
                )
                if isinstance(pts, list) and pts:
                    lines.extend(["| Date | Value |", "| :--- | :--- |"])
                    for pt in pts:
                        if isinstance(pt, dict):
                            lines.append(f"| `{pt.get('date', 'N/A')}` | `{pt.get('value', 'N/A')}` |")
                lines.append("")


def _add_us_snapshots(snapshot: MacroCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.vault_observables_snapshots:
        for v_idx, v_snap in enumerate(snapshot.vault_observables_snapshots):
            raw_v_obs = v_snap.get("observables") or []
            us_v_obs = [
                vo for vo in raw_v_obs
                if isinstance(vo, dict) and _resolve_observable_region_and_scope(vo)[1] == "us"
            ]
            if us_v_obs:
                heading_prefix = (
                    "### Vault Archived Macro Observables (United States Only)"
                    if v_idx == 0
                    else "#### Archived Macro Observables Snapshot (United States Only)"
                )
                lines.extend([
                    f"{heading_prefix} (`{v_snap.get('file_name', 'Snapshot')}` | `{len(us_v_obs)}` US Observables — Thailand & Global/Non-US routed to `observables-th` / `observables-global`)",
                    "| Region | Observable ID | Provider | Indicator | Value | Unit | Observed Date |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for vo in us_v_obs:
                    reg_lbl, _ = _resolve_observable_region_and_scope(vo)
                    lines.append(
                        f"| **{reg_lbl}** | `{vo.get('observable_id', 'N/A')}` | {vo.get('provider', 'N/A')} | {vo.get('indicator', 'N/A')} | "
                        f"`{vo.get('value', 'N/A')}` | {vo.get('unit', '')} | `{vo.get('observed_at', 'N/A')}` |"
                    )
                lines.append("")


def format_us_market_observables(snapshot: MacroCorpusSnapshot) -> str:
    """Part 03: US Market Telemetry (Yield Curve, Stress, COT, Commodity, Auctions, Debt).

    Fixes C01 & C06: Renders complete field payloads for all cached items.
    """
    obs = snapshot.market_observables
    lines = [
        "# US Macro Market Observables",
        "",
        "Real-time institutional telemetry captured from Federal Reserve, Treasury, OFR, and CFTC.",
        "",
    ]

    # 1. US Treasury Yield Curve
    _add_yield_curve(obs, lines)

    # 2. OFR Financial Stress Index
    _add_financial_stress(obs, lines)

    # 3. CFTC Commitments of Traders (COT) — Metals Positioning
    _add_futures_positions(obs, lines)

    # 4. Commodity Volatility, Auctions, Debt, NYFed Rates & FINRA Short Volume
    vol_status, _, vol_data = _extract_obs_payload(obs, "commodity_volatility")
    a10_status, _, a10_data = _extract_obs_payload(obs, "treasury_auction_10y")
    a13_status, _, a13_data = _extract_obs_payload(obs, "treasury_auction_13w")
    recent_auc_status, _, recent_auc_data = _extract_obs_payload(obs, "treasury_recent_auctions")
    debt_status, _, debt_data = _extract_obs_payload(obs, "us_national_debt")
    nyfed_status, _, nyfed_data = _extract_obs_payload(obs, "nyfed_rates")
    finra_status, _, finra_data = _extract_obs_payload(obs, "finra_shortvol")
    fred_status, _, fred_data = _extract_obs_payload(obs, "fred_macro_series")

    lines.extend([
        "## 4. Commodity Volatility, US Fiscal & Money Market Telemetry",
        f"- **Commodity Volatility Status:** `{vol_status}`",
        f"- **Treasury 10Y Auction Demand Status:** `{a10_status}`",
        f"- **Treasury 13W Auction Demand Status:** `{a13_status}`",
        f"- **Recent Completed Treasury Auctions Status:** `{recent_auc_status}`",
        f"- **US National Debt Status:** `{debt_status}`",
        f"- **NY Fed Reference Rates (SOFR/EFFR) Status:** `{nyfed_status}`",
        f"- **FINRA Short Volume Status:** `{finra_status}`",
        f"- **FRED Macro CSV Series Status:** `{fred_status}`",
        "",
    ])

    _add_volatility(lines, vol_data, vol_status)

    # Support AuctionDemandSnapshot dict, list of TreasuryAuctionResult dicts, and composite dicts
    _add_treasury_auctions(lines, a10_status, a10_data, a13_data, a13_status, recent_auc_data, recent_auc_status)
    _add_national_debt(lines, debt_status, debt_data)
    _add_funding_and_margin(lines, nyfed_status, nyfed_data, finra_data, finra_status)
    _add_fred_series(lines, fred_data, fred_status)
    _add_us_snapshots(snapshot, lines)

    return "\n".join(lines)


def _add_thai_flows(flow_data: Any, flow_st: str, lines: List[str]) -> None:
    if flow_st.startswith("cached") and isinstance(flow_data, dict):
        investors = flow_data.get("investors")
        lines.append(f"### SET Investor Flow Breakdown (As of `{flow_data.get('as_of', flow_data.get('as_of_date', 'N/A'))}`)")
        if isinstance(investors, list) and investors:
            lines.extend([
                "| Investor Group | Buy (THB) | Sell (THB) | Net Value (THB) |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for inv in investors:
                if not isinstance(inv, dict):
                    continue
                grp = inv.get("name_en") or inv.get("investor_type") or "N/A"
                lines.append(
                    f"| **{grp}** | {_fmt_num_val(inv.get('buy_value'), 0)} | "
                    f"{_fmt_num_val(inv.get('sell_value'), 0)} | {_fmt_num_val(inv.get('net_value'), 0, signed=True)} |"
                )
        else:
            lines.append(f"```json\n{json.dumps(flow_data, ensure_ascii=False, indent=2, default=str)}\n```")
        lines.append("")


def _add_thai_government_debt(tbma_st: str, tbma_data: Any, mof_data: Any, mof_st: str, lines: List[str]) -> None:
    if tbma_st.startswith("cached") and isinstance(tbma_data, dict):
        lines.extend([
            f"### ThaiBMA Government Yield Curve (Observation Date: `{tbma_data.get('observation_date', 'N/A')}`)",
            f"- **10Y - 2Y Spread:** `{_fmt_num_val(tbma_data.get('spread_10y_2y_bps'), 1, ' bps', signed=True)}` | "
            f"**10Y - 1Y Spread:** `{_fmt_num_val(tbma_data.get('spread_10y_1y_bps'), 1, ' bps', signed=True)}`",
        ])
        y_pts = tbma_data.get("yields") or []
        if isinstance(y_pts, list) and y_pts:
            lines.extend(["", "| Tenor | TTM (Years) | Yield (%) |", "| :--- | :--- | :--- |"])
            for yp in y_pts:
                if isinstance(yp, dict):
                    lines.append(
                        f"| **{yp.get('tenor', 'N/A')}** | {_fmt_num_val(yp.get('ttm_years'), 2)} | `{_fmt_num_val(yp.get('yield_percent'), 3, '%')}` |"
                    )
        lines.append("")

    if mof_st.startswith("cached") and isinstance(mof_data, dict):
        mof_stale_flag = bool(mof_data.get("is_stale"))
        mof_stale_reason = str(mof_data.get("stale_reason") or "").strip()
        mof_hdr_tag = " [STALE / OFFLINE VAULT FALLBACK]" if mof_stale_flag else ""
        lines.extend([
            f"### MOF Thailand Public Debt (Month: `{mof_data.get('reporting_month', 'N/A')}`){mof_hdr_tag}",
            f"- **Total Public Debt:** `{_fmt_num_val(mof_data.get('total_debt_thb'), 0, ' THB')}` | "
            f"**Debt / GDP:** `{_fmt_num_val(mof_data.get('debt_to_gdp_pct'), 2, '%')}` | "
            f"**USD/THB:** `{_fmt_num_val(mof_data.get('fx_rate_usd_thb'), 2)}`",
        ])
        if mof_stale_flag:
            lines.append(
                f"- ⚠️ **Freshness Warning:** Serving offline/vault fallback (`is_stale=True`{f' — {mof_stale_reason}' if mof_stale_reason else ''})."
            )
        comps = mof_data.get("components") or []
        if isinstance(comps, list) and comps:
            lines.extend(["", "| Component | Label | Amount (THB) |", "| :--- | :--- | :--- |"])
            for comp in comps:
                if isinstance(comp, dict):
                    lines.append(
                        f"| #{comp.get('component_number', '-')} | {comp.get('label_en') or comp.get('label_th', '')} | "
                        f"{_fmt_num_val(comp.get('amount_thb'), 0)} |"
                    )
        lines.append("")


def _add_thai_extra_sources(
    mf_data: Any, mf_st: str, bstat_st: str, bstat_data: Any, biss_data: Any, biss_st: str, icap_st: str,
    icap_data: Any, lines: List[str],
) -> None:
    if any(st.startswith("cached") for st in (mf_st, bstat_st, biss_st, icap_st)):
        lines.append("### SEC Thailand Market Structure & Bond Registry")
        if mf_st.startswith("cached") and isinstance(mf_data, dict):
            allocs = mf_data.get("allocations") or []
            lines.append(
                f"- **Mutual Fund Industry NAV (`{mf_data.get('reporting_period', 'N/A')}`):** "
                f"`{_fmt_num_val(mf_data.get('total_nav_thb'), 0, ' THB')}` across `{len(allocs)}` asset rows"
            )
            if isinstance(allocs, list) and allocs:
                lines.extend([
                    "",
                    "| Asset Class | Scope | Value (THB) | Share of NAV (%) |",
                    "| :--- | :--- | :--- | :--- |",
                ])
                for al in allocs:
                    ald = _as_dict(al)
                    if isinstance(ald, dict):
                        lines.append(
                            f"| {ald.get('asset_class', 'N/A')} | {ald.get('domestic_or_foreign', '-')} | "
                            f"{_fmt_num_val(ald.get('value_thb'), 0)} | `{_fmt_num_val(ald.get('share_of_nav_pct'), 2, '%')}` |"
                        )
        if bstat_st.startswith("cached") and isinstance(bstat_data, dict):
            lines.append(
                f"- **Thai Bond Market (`{bstat_data.get('reporting_period', 'N/A')}`):** "
                f"Outstanding `{_fmt_num_val(bstat_data.get('outstanding_thb'), 0, ' THB')}`, "
                f"Trading Value `{_fmt_num_val(bstat_data.get('trading_value_thb'), 0, ' THB')}`, "
                f"Foreign Holding `{_fmt_num_val(bstat_data.get('foreign_holding_thb'), 0, ' THB')}` "
                f"(`{_fmt_num_val(bstat_data.get('foreign_holding_pct'), 2, '%')}`)"
            )
        if biss_st.startswith("cached") and isinstance(biss_data, dict):
            lines.append(
                f"- **Corporate Bond Issuance (`{biss_data.get('reporting_period', 'N/A')}`):** "
                f"Total `{_fmt_num_val(biss_data.get('total_offering_thb'), 0, ' THB')}` "
                f"(LT `{_fmt_num_val(biss_data.get('long_term_thb'), 0)}` / ST `{_fmt_num_val(biss_data.get('short_term_thb'), 0)}`)"
            )
            top_sec = biss_data.get("top_sectors") or []
            if isinstance(top_sec, list) and top_sec:
                lines.extend(["", "| Corporate Issuance Sector | Amount (THB) |", "| :--- | :--- |"])
                for item in top_sec:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        lines.append(f"| {item[0]} | {_fmt_num_val(item[1], 0)} |")
                    elif isinstance(item, dict):
                        lines.append(f"| {item.get('sector', item.get('name', 'N/A'))} | {_fmt_num_val(item.get('amount_thb', item.get('value')), 0)} |")
        if icap_st.startswith("cached") and isinstance(icap_data, dict):
            groups = icap_data.get("groups") or []
            sectors = icap_data.get("sectors") or []
            lines.append(
                f"- **SET Industry & Sector Market Cap (`{icap_data.get('reporting_period', icap_data.get('as_of', 'N/A'))}` | Market `{icap_data.get('market', 'SET')}`):** "
                f"Total Market Cap `{_fmt_num_val(icap_data.get('total_market_cap_thb'), 0, ' THB')}` across `{len(groups)}` groups & `{len(sectors)}` sectors"
            )
            if isinstance(groups, list) and groups:
                lines.extend([
                    "",
                    "| Industry Group | Code | Market Cap (THB) | Market Share (%) |",
                    "| :--- | :--- | :--- | :--- |",
                ])
                for g in groups:
                    gd = _as_dict(g)
                    if isinstance(gd, dict):
                        lines.append(
                            f"| {gd.get('group_name_en') or gd.get('group_name_th', 'N/A')} | `{gd.get('group_code', '-')}` | "
                            f"{_fmt_num_val(gd.get('market_cap_thb'), 0)} | `{_fmt_num_val(gd.get('share_of_market_pct'), 2, '%')}` |"
                        )
            if isinstance(sectors, list) and sectors:
                lines.extend([
                    "",
                    "| Sector | Code | Group | Market Cap (THB) | Market Share (%) |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ])
                for s in sectors:
                    sd = _as_dict(s)
                    if isinstance(sd, dict):
                        lines.append(
                            f"| {sd.get('sector_name_en') or sd.get('sector_name_th', 'N/A')} | `{sd.get('sector_code', '-')}` | "
                            f"`{sd.get('group_code', '-')}` | {_fmt_num_val(sd.get('market_cap_thb'), 0)} | `{_fmt_num_val(sd.get('share_of_market_pct'), 2, '%')}` |"
                        )
        lines.append("")


def _add_thai_official_figures(hard_data: Any, lines: List[str]) -> None:
    if hard_data:
        records = hard_data.get("records") or hard_data.get("indicators") or hard_data
        last_upd = (
            hard_data.get("last_refreshed_at")
            or hard_data.get("updated_at")
            or hard_data.get("as_of")
            or hard_data.get("as_of_period")
            or "N/A"
        )
        lines.extend([
            f"- **Last Updated:** `{last_upd}`",
            "",
            "| Indicator | Authority | Period | Value | Prev / MA | Unit | Status | Notes |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        if isinstance(records, list):
            for rec in records:
                if isinstance(rec, dict):
                    prev_ma = f"{rec.get('prev', '-')} / {rec.get('ma', '-')}" if (rec.get("prev") is not None or rec.get("ma") is not None) else "-"
                    note_txt = str(rec.get("notes") or rec.get("gap_reason") or "-")
                    lines.append(
                        f"| {rec.get('indicator_name', rec.get('series_id', 'N/A'))} | "
                        f"{rec.get('source_authority', rec.get('source', 'N/A'))} | {rec.get('period', 'N/A')} | "
                        f"{rec.get('value', 'N/A')} | {prev_ma} | {rec.get('unit', '')} | {rec.get('status', 'ok')} | "
                        f"{note_txt} |"
                    )
        elif isinstance(records, dict):
            for k, v in records.items():
                if isinstance(v, dict):
                    ind_label = v.get("indicator_name") or v.get("series_id") or k
                    auth = v.get("source_authority") or v.get("source") or "N/A"
                    prev_ma = f"{v.get('prev', '-')} / {v.get('ma', '-')}" if (v.get("prev") is not None or v.get("ma") is not None) else "-"
                    obs_note = v.get("gap_reason") or v.get("notes") or (f"Obs: {v.get('observed_at')}" if v.get("observed_at") else "-")
                    lines.append(
                        f"| {ind_label} | {auth} | {v.get('period', 'N/A')} | "
                        f"{v.get('value', 'N/A')} | {prev_ma} | {v.get('unit', '')} | {v.get('status', 'ok')} | {str(obs_note)} |"
                    )
                else:
                    lines.append(f"| {k} | Official Authority | N/A | {v} | - | N/A | ok | - |")
        lines.append("")
    else:
        lines.append("*No official Thai hard data file found at configured path.*")
        lines.append("")


def _add_thai_snapshots(snapshot: MacroCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.vault_observables_snapshots:
        for v_idx, v_snap in enumerate(snapshot.vault_observables_snapshots):
            raw_v_obs = v_snap.get("observables") or []
            th_v_obs = [
                vo for vo in raw_v_obs
                if isinstance(vo, dict) and _resolve_observable_region_and_scope(vo)[1] == "th"
            ]
            if th_v_obs:
                heading_prefix = (
                    "## 3. Vault Archived Thailand Macro Observables"
                    if v_idx == 0
                    else "### Archived Thailand Macro Observables Snapshot"
                )
                lines.extend([
                    f"{heading_prefix} (`{v_snap.get('file_name', 'Snapshot')}` | `{len(th_v_obs)}` Thailand Observables)",
                    "| Observable ID | Provider | Indicator | Value | Unit | Observed Date |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for vo in th_v_obs:
                    lines.append(
                        f"| `{vo.get('observable_id', 'N/A')}` | {vo.get('provider', 'N/A')} | {vo.get('indicator', 'N/A')} | "
                        f"`{vo.get('value', 'N/A')}` | {vo.get('unit', '')} | `{vo.get('observed_at', 'N/A')}` |"
                    )
                lines.append("")


def format_thailand_market_observables(snapshot: MacroCorpusSnapshot) -> str:
    """Part 04: Thailand Market, Sovereign Debt/Curve, SEC TH & Official Hard Data."""
    obs = snapshot.market_observables
    hard_data = snapshot.thailand_hard_data

    flow_st, _, flow_data = _extract_obs_payload(obs, "thai_investor_flow", "flow_set")
    gold_st, _, gold_data = _extract_obs_payload(obs, "thai_retail_gold")
    val_st, _, val_data = _extract_obs_payload(obs, "thai_market_valuation")
    brd_st, _, brd_data = _extract_obs_payload(obs, "thai_market_breadth")
    tbma_st, _, tbma_data = _extract_obs_payload(obs, "thaibma_gov_curve")
    mof_st, _, mof_data = _extract_obs_payload(obs, "mof_th_public_debt")
    mf_st, _, mf_data = _extract_obs_payload(obs, "sec_th_mf_port")
    bstat_st, _, bstat_data = _extract_obs_payload(obs, "sec_th_bond_stats")
    biss_st, _, biss_data = _extract_obs_payload(obs, "sec_th_bond_issuance")
    icap_st, _, icap_data = _extract_obs_payload(obs, "sec_th_industry_cap_set")
    mai_flow_st, _, mai_flow_data = _extract_obs_payload(obs, "thai_investor_flow_mai")
    mai_val_st, _, mai_val_data = _extract_obs_payload(obs, "thai_market_valuation_mai")
    mai_brd_st, _, mai_brd_data = _extract_obs_payload(obs, "thai_market_breadth_mai")
    mai_cap_st, _, mai_cap_data = _extract_obs_payload(obs, "sec_th_industry_cap_mai")

    lines = [
        "# Thailand Macro & Market Telemetry",
        "",
        "## 1. SET Market & Institutional Observables",
        f"- **Foreign & Retail Fund Flow Status:** `{flow_st}`",
        f"- **Retail Gold (Gold Traders Association) Status:** `{gold_st}`",
        f"- **SET Market Valuation Status:** `{val_st}`",
        f"- **SET Market Breadth Status:** `{brd_st}`",
        f"- **ThaiBMA Government Yield Curve Status:** `{tbma_st}`",
        f"- **MOF Thailand Public Debt Status:** `{mof_st}`",
        f"- **SEC Thailand (Funds / Bonds / Cap) Status:** `MF={mf_st} | BondStats={bstat_st} | Issuance={biss_st} | IndustryCap={icap_st}`",
        "",
    ]
    if flow_st == "missing" and val_st == "missing" and brd_st == "missing":
        lines.append(
            "- ⚠️ **Settrade Live API Notice:** Live SET investor flow, valuation, and breadth feeds are currently unavailable; refer to the latest archived SET snapshot in `01-current-macro-report.md` Section 8 and the Vault Archived Thailand Observables below."
        )
        lines.append("")
    if any(st.startswith("cached") for st in (mai_flow_st, mai_val_st, mai_brd_st, mai_cap_st)):
        lines.extend([
            "### MAI Venue Observables (Market for Alternative Investment)",
            f"```json\n{json.dumps({'flow': mai_flow_data, 'valuation': mai_val_data, 'breadth': mai_brd_data, 'industry_cap': mai_cap_data}, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    _add_thai_flows(flow_data, flow_st, lines)

    if gold_st.startswith("cached") and gold_data:
        lines.extend([
            "### Thai Retail Gold Quotes",
            f"```json\n{json.dumps(gold_data, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    if (val_st.startswith("cached") and val_data) or (brd_st.startswith("cached") and brd_data):
        lines.extend([
            "### SET Valuation & Breadth Metrics",
            f"```json\n{json.dumps({'valuation': val_data, 'breadth': brd_data}, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    _add_thai_government_debt(tbma_st, tbma_data, mof_data, mof_st, lines)
    _add_thai_extra_sources(mf_data, mf_st, bstat_st, bstat_data, biss_data, biss_st, icap_st, icap_data, lines)

    # 2. Official Macro Hard Data (NESDC, BOT, TPSO, MOF)
    lines.append("## 2. Thailand Official Macroeconomic Hard Data")
    _add_thai_official_figures(hard_data, lines)
    _add_thai_snapshots(snapshot, lines)

    return "\n".join(lines)


def _render_spot_etf_flows(lines: List[str], label: str, flow_obj: Dict[str, Any]) -> None:
    if (
        isinstance(flow_obj, dict)
        and "daily_total_usd" not in flow_obj
        and "report_date" not in flow_obj
        and "cumulative_total_usd" not in flow_obj
    ):
        rendered_any = False
        seen_sigs: set[Tuple[Any, ...]] = set()
        for sub_k, sub_v in flow_obj.items():
            sv = _as_dict(sub_v)
            if isinstance(sv, dict) and (
                "daily_total_usd" in sv or "report_date" in sv or "cumulative_total_usd" in sv or "issuers" in sv
            ):
                sig = (
                    sv.get("report_date"),
                    sv.get("source"),
                    sv.get("daily_total_usd"),
                    sv.get("cumulative_total_usd"),
                )
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                _render_spot_etf_flows(lines, f"{label} ({sub_k})", sv)
                rendered_any = True
        if rendered_any:
            return
    issuers = flow_obj.get("issuers") or []
    all_issuers_pending = (
        isinstance(issuers, list)
        and len(issuers) > 0
        and all(isinstance(i, dict) and i.get("daily_net_inflow_usd") is None for i in issuers)
    )
    missing_issuers = [
        str(i.get("ticker") or "?")
        for i in issuers
        if isinstance(i, dict) and i.get("daily_net_inflow_usd") is None
    ] if isinstance(issuers, list) else []
    is_partial_session = bool(flow_obj.get("is_partial")) or (bool(missing_issuers) and not all_issuers_pending)
    daily_val = flow_obj.get("daily_total_usd")
    if all_issuers_pending and daily_val in (None, 0, 0.0):
        pending_note = " *(Pending US market close — issuer flows not yet published)*"
    elif is_partial_session:
        if missing_issuers:
            pending_note = (
                f" *(Partial session — pending issuers not yet reported: {', '.join(missing_issuers)}; "
                f"do NOT treat as final daily total)*"
            )
        else:
            pending_note = " *(Partial session — final daily total not yet complete)*"
    else:
        pending_note = ""
    lines.append(
        f"- **{label} (`{flow_obj.get('report_date', 'N/A')}`, Source: {flow_obj.get('source', 'ETF Feed')}):** "
        f"Daily Net `{_fmt_num_val(daily_val, 0, ' USD', signed=True)}` | "
        f"Cumulative `{_fmt_num_val(flow_obj.get('cumulative_total_usd'), 0, ' USD', signed=True)}`{pending_note}"
    )
    if isinstance(issuers, list) and issuers and not all_issuers_pending:
        top_issuers = [
            f"{i.get('ticker', '?')}: {_fmt_num_val(i.get('daily_net_inflow_usd'), 0, '', signed=True)}"
            for i in issuers
            if isinstance(i, dict)
        ]
        if top_issuers:
            lines.append(f"  - *Issuer Breakdown (USD):* `{' | '.join(top_issuers)}`")


def _add_policy_rates(bis_st: str, bis_data: Any, lines: List[str]) -> None:
    if bis_st.startswith("cached") and bis_data:
        lines.append("### BIS Central Bank Policy Rates")
        if isinstance(bis_data, dict) and isinstance(bis_data.get("rates"), list):
            lines.extend([
                f"- **As of Date:** `{bis_data.get('as_of_date', 'N/A')}`",
                "",
                "| Country | Central Bank | Currency | Current Rate | Previous Rate | Type | Effective Date |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for pr in bis_data["rates"]:
                if isinstance(pr, dict):
                    lines.append(
                        f"| **{pr.get('country', 'N/A')}** | {pr.get('central_bank', '')} | `{pr.get('currency', '')}` | "
                        f"`{_fmt_num_val(pr.get('rate_value'), 2, '%')}` | `{_fmt_num_val(pr.get('previous_rate'), 2, '%')}` | "
                        f"{pr.get('rate_type', '')} | `{pr.get('effective_date', 'N/A')}` |"
                    )
            spreads = bis_data.get("spreads_vs_bot_repo") or {}
            if isinstance(spreads, dict) and spreads:
                sp_str = ", ".join(
                    f"{k}: `{v:+.1f} bps`" if isinstance(v, (int, float)) else f"{k}: `{v}`"
                    for k, v in spreads.items()
                )
                lines.append(f"- **Spreads vs BOT Repo (Country Rate - BOT Rate):** {sp_str}")
        else:
            lines.append(f"```json\n{json.dumps(bis_data, ensure_ascii=False, indent=2, default=str)}\n```")
        lines.append("")


def _add_crypto_liquidity(
    cr_data: Any, cr_st: str, btc_etf_st: str, btc_etf_data: Any, eth_etf_st: str, eth_etf_data: Any,
    lines: List[str],
) -> None:
    if cr_st.startswith("cached") and isinstance(cr_data, dict):
        lines.append("### Crypto Macro Liquidity & Risk Appetite Breakdown")
        has_dedicated_etf_section = (
            (btc_etf_st.startswith("cached") and isinstance(btc_etf_data, dict))
            or (eth_etf_st.startswith("cached") and isinstance(eth_etf_data, dict))
        )

        def _render_crypto_liquidity_summary(obj: Dict[str, Any]) -> None:
            etf_meta_parts: List[str] = []
            if obj.get("etf_report_date"):
                etf_meta_parts.append(f"Report Date: `{obj['etf_report_date']}`")
            if obj.get("etf_source"):
                etf_meta_parts.append(f"Source: {obj['etf_source']}")
            etf_meta_str = f" ({', '.join(etf_meta_parts)})" if etf_meta_parts else ""
            etf_partial_str = " *(Partial — major issuers may still be pending)*" if obj.get("etf_is_partial") else ""
            lines.extend([
                f"- **Liquidity Regime:** `{obj.get('liquidity_regime', 'Unknown')}` (As of: `{obj.get('as_of_date', 'N/A')}`)",
                f"- **BTC Price:** `{_fmt_usd_val(obj.get('btc_price_usd'), 2)}` "
                f"(24h: `{_fmt_num_val(obj.get('btc_change_24h_pct'), 2, '%', signed=True)}`, "
                f"7d: `{_fmt_num_val(obj.get('btc_change_7d_pct'), 2, '%', signed=True)}`) | "
                f"**BTC/Gold Ratio:** `{_fmt_num_val(obj.get('btc_gold_ratio'), 2)}`",
                f"- **Stablecoin Supply:** `{_fmt_usd_val(obj.get('stablecoin_total_usd'), 0)}` "
                f"(7d: `{_fmt_num_val(obj.get('stablecoin_change_7d_pct'), 2, '%', signed=True)}`, "
                f"30d: `{_fmt_num_val(obj.get('stablecoin_change_30d_pct'), 2, '%', signed=True)}`)",
                f"- **Spot ETF Flows{etf_meta_str}:** Daily `{_fmt_num_val(obj.get('etf_daily_net_inflow_usd'), 0, ' USD', signed=True)}` | "
                f"Cumulative `{_fmt_num_val(obj.get('etf_cumulative_total_usd'), 0, ' USD', signed=True)}`{etf_partial_str}",
            ])

        if "btc_price_usd" in cr_data or "liquidity_regime" in cr_data:
            _render_crypto_liquidity_summary(cr_data)
        else:
            # Handle composite key dict returned when multiple sub-keys matched
            seen_etf_sigs: set[Tuple[Any, ...]] = set()
            for sub_key, sub_val in cr_data.items():
                sv = _as_dict(sub_val)
                if isinstance(sv, dict) and ("btc_price_usd" in sv or "liquidity_regime" in sv):
                    _render_crypto_liquidity_summary(sv)
                elif isinstance(sv, dict) and ("daily_total_usd" in sv or "issuers" in sv):
                    if has_dedicated_etf_section:
                        continue
                    sig = (sv.get("report_date"), sv.get("source"), sv.get("daily_total_usd"), sv.get("cumulative_total_usd"))
                    if sig in seen_etf_sigs:
                        continue
                    seen_etf_sigs.add(sig)
                    _render_spot_etf_flows(lines, f"Spot ETF ({sub_key})", sv)
                elif isinstance(sv, dict) and "total_circulating_usd" in sv:
                    top_st = sv.get("top_stablecoins") or []
                    st_str = (
                        ", ".join(
                            f"{x.get('symbol') or x.get('name') or '?'}: {_fmt_usd_val(x.get('circulating_usd') or x.get('market_cap_usd') or x.get('supply_usd'), 0)}"
                            for x in top_st if isinstance(x, dict)
                        )
                        if isinstance(top_st, list)
                        else str(top_st)
                    )
                    lines.append(
                        f"- **Stablecoin Supply (`{sub_key}` | As of `{sv.get('as_of_date', 'N/A')}`):** `{_fmt_usd_val(sv.get('total_circulating_usd'), 0)}` "
                        f"(7d: `{_fmt_num_val(sv.get('change_7d_pct'), 2, '%', signed=True)}`, 30d: `{_fmt_num_val(sv.get('change_30d_pct'), 2, '%', signed=True)}`)"
                    )
                    if st_str:
                        lines.append(f"  - *Top Stablecoins:* `{st_str}`")
                elif isinstance(sv, dict) and "price_usd" in sv:
                    lines.append(
                        f"- **Crypto Benchmark (`{sub_key}` | As of `{sv.get('as_of_date', 'N/A')}`):** `{_fmt_usd_val(sv.get('price_usd'), 2)}` "
                        f"(24h: `{_fmt_num_val(sv.get('change_24h_pct'), 2, '%', signed=True)}`, 7d: `{_fmt_num_val(sv.get('change_7d_pct'), 2, '%', signed=True)}`) | "
                        f"**Gold:** `{_fmt_usd_val(sv.get('gold_price_usd'), 2)}` | **BTC/Gold:** `{_fmt_num_val(sv.get('btc_gold_ratio'), 2)}`"
                    )
                else:
                    lines.append(f"- **{sub_key}:** `{json.dumps(sv, ensure_ascii=False, default=str)}`")
        lines.append("")


def _add_prediction_markets(obs: Dict[str, Any], lines: List[str]) -> None:
    pm_st, _, pm_data = _extract_obs_payload(obs, "polymarket_markets")
    if pm_st.startswith("cached") and pm_data:
        pm_items: List[Dict[str, Any]] = []
        raw_pm_vals = pm_data.values() if isinstance(pm_data, dict) else [pm_data]
        for bucket in raw_pm_vals:
            if isinstance(bucket, list):
                pm_items.extend(_as_dict(x) for x in bucket if isinstance(_as_dict(x), dict))
            elif isinstance(bucket, dict):
                bd = _as_dict(bucket)
                if "question" in bd:
                    pm_items.append(bd)
        macro_pm_items = [
            pm for pm in pm_items
            if _is_macro_relevant_prediction_market(str(pm.get("question") or pm.get("market_id") or ""))
        ]
        if macro_pm_items:
            lines.extend([
                "### Polymarket Prediction Market Implied Probabilities (Macro & Geopolitics Only)",
                "| Question | Implied Outcomes | 24h Volume (USD) | End Date |",
                "| :--- | :--- | :--- | :--- |",
            ])
            seen_q: set[str] = set()
            for pm in macro_pm_items:
                q = str(pm.get("question") or pm.get("market_id") or "N/A")
                if q in seen_q:
                    continue
                seen_q.add(q)
                outcomes = pm.get("outcomes") or []
                out_parts = []
                for o in outcomes:
                    od = _as_dict(o)
                    if isinstance(od, dict) and od.get("price") is not None:
                        out_parts.append(f"{od.get('label', '?')}: {float(od.get('price', 0)):.1%}")
                    else:
                        out_parts.append(str(o))
                out_str = ", ".join(out_parts) or "-"
                lines.append(
                    f"| {_clean_table_cell(q)} | {_clean_table_cell(out_str)} | `{_fmt_usd_val(pm.get('volume_24h_usd'), 0)}` | `{pm.get('end_date', 'N/A')}` |"
                )
            lines.append("")


def _add_perpetuals(obs: Dict[str, Any], lines: List[str]) -> None:
    hl_st, hl_key, hl_data = _extract_obs_payload(obs, "hyperliquid_perps")
    if hl_st.startswith("cached") and hl_data:
        hl_quotes: List[Dict[str, Any]] = []
        hl_mids: Dict[str, Any] = {}
        if isinstance(hl_data, list):
            hl_quotes.extend(_as_dict(x) for x in hl_data if isinstance(_as_dict(x), dict))
        elif isinstance(hl_data, dict):
            if "symbol" in hl_data:
                hl_quotes.append(hl_data)
            elif hl_key == "hyperliquid:all_mids" and not any(str(k).startswith("hyperliquid:") for k in hl_data):
                hl_mids.update(hl_data)
            else:
                for hk, hv in hl_data.items():
                    hd = _as_dict(hv)
                    if hk == "hyperliquid:all_mids" and isinstance(hd, dict):
                        hl_mids.update(hd)
                    elif isinstance(hd, dict) and "symbol" in hd:
                        hl_quotes.append(hd)
                    elif isinstance(hd, list):
                        hl_quotes.extend(_as_dict(x) for x in hd if isinstance(_as_dict(x), dict))
        if hl_quotes:
            lines.extend([
                "### Hyperliquid Perpetual Futures Telemetry",
                "| Symbol | DEX | Mark Price | Funding Rate | Open Interest | 24h Notional Vol |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for hq in hl_quotes:
                lines.append(
                    f"| **{hq.get('symbol', 'N/A')}** | `{hq.get('dex_namespace', '-')}` | `{_fmt_num_val(hq.get('mark_price'), 4)}` | "
                    f"`{hq.get('funding_rate', '-')}` | `{_fmt_num_val(hq.get('open_interest'), 2)}` | `{_fmt_num_val(hq.get('day_ntl_vlm'), 0)}` |"
                )
            lines.append("")
        if hl_mids:
            lines.append(f"### Hyperliquid Mid Prices (`{len(hl_mids)}` Contracts)")
            mid_pairs = [f"`{k}`={v}" for k, v in sorted(hl_mids.items())]
            lines.append(", ".join(mid_pairs))
            lines.append("")


def _add_catalog_snapshots(snapshot: MacroCorpusSnapshot, lines: List[str]) -> None:
    if snapshot.vault_observables_snapshots:
        for v_idx, v_snap in enumerate(snapshot.vault_observables_snapshots):
            raw_v_obs = v_snap.get("observables") or []
            gl_v_obs = [
                (_resolve_observable_region_and_scope(vo)[0], vo)
                for vo in raw_v_obs
                if isinstance(vo, dict) and _resolve_observable_region_and_scope(vo)[1] == "global"
            ]
            if gl_v_obs:
                gl_v_obs.sort(key=lambda pair: (pair[0], str(pair[1].get("observable_id") or "")))
                heading_prefix = (
                    "### Vault Archived Global & Non-US Regional Observables (EU / JP / CN / IN / BR / Cross-Border)"
                    if v_idx == 0
                    else "#### Archived Global & Non-US Regional Observables Snapshot"
                )
                lines.extend([
                    f"{heading_prefix} (`{v_snap.get('file_name', 'Snapshot')}` | `{len(gl_v_obs)}` Observables)",
                    "| Country / Region | Observable ID | Provider | Indicator | Value | Unit | Observed Date |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ])
                for reg_lbl, vo in gl_v_obs:
                    lines.append(
                        f"| **{reg_lbl}** | `{vo.get('observable_id', 'N/A')}` | {vo.get('provider', 'N/A')} | {vo.get('indicator', 'N/A')} | "
                        f"`{vo.get('value', 'N/A')}` | {vo.get('unit', '')} | `{vo.get('observed_at', 'N/A')}` |"
                    )
                lines.append("")


def _add_catalog_notes(catalog_notes: Any, lines: List[str], latest_hy_safe: bool) -> None:
    lines.extend([
        "## 2. Knowledge Catalog Regional Notes",
        f"Total indexed notes in vault: `{len(catalog_notes)}`",
        "",
    ])

    for note in catalog_notes:
        # C04 fix: full_body evaluated before body_snippet; summarize multi-MB raw OHLCV evidence archives
        body_content = note.get("full_body") or note.get("body_snippet") or "*Empty note body*"
        summarized_ev = _summarize_sector_evidence_note_if_raw(str(body_content))
        if summarized_ev is not None:
            rendered_body = summarized_ev
        else:
            cleaned_note = sanitize_macro_markdown_note(
                str(body_content),
                suppress_credit_spread_warning=latest_hy_safe,
                strip_legacy_missing_spread_disclaimer=True,
            )
            rendered_body = _wrap_dense_json_lines(cleaned_note)
        lines.extend([
            f"### {note.get('title', 'Regional Note')}",
            f"- **Note ID:** `{note.get('note_id', 'N/A')}` | **Entity Type:** `{note.get('entity_type', 'N/A')}`",
            f"- **Relative Path:** `{note.get('relative_path', 'N/A')}`",
            f"- **Date:** `{note.get('date', 'N/A')}` | **Content SHA-256:** `{note.get('content_sha256', 'N/A')}`",
            "",
            "#### Note Content:",
            rendered_body,
            "",
            "---",
            "",
        ])


def _add_strategy_reports(snapshot: MacroCorpusSnapshot, lines: List[str], latest_hy_safe: bool) -> None:
    if snapshot.strategy_markdown_reports:
        lines.extend([
            "## 4. Strategy Markdown Reports Archive",
            f"Total strategy markdown reports: `{len(snapshot.strategy_markdown_reports)}`",
            "",
        ])
        for sm in snapshot.strategy_markdown_reports:
            raw_sm = str(sm.get("content") or "")
            stripped_sm = raw_sm.strip()
            if stripped_sm[:1] in {"{", "["}:
                try:
                    parsed_sm = json.loads(stripped_sm)
                    if isinstance(parsed_sm, dict):
                        parsed_sm = sanitize_macro_report_copy(
                            parsed_sm,
                            suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                            strip_legacy_missing_spread_disclaimer=True,
                        )
                        rendered_sm = f"```json\n{_compact_json(parsed_sm)}\n```"
                    elif isinstance(parsed_sm, list):
                        rendered_sm = f"```json\n{_compact_json(parsed_sm)}\n```"
                    else:
                        rendered_sm = _wrap_dense_json_lines(
                            sanitize_macro_markdown_note(
                                raw_sm,
                                suppress_credit_spread_warning=latest_hy_safe,
                                strip_legacy_missing_spread_disclaimer=True,
                            )
                        )
                except Exception:
                    rendered_sm = _wrap_dense_json_lines(
                        sanitize_macro_markdown_note(
                            raw_sm,
                            suppress_credit_spread_warning=latest_hy_safe,
                            strip_legacy_missing_spread_disclaimer=True,
                        )
                    )
            else:
                rendered_sm = _wrap_dense_json_lines(
                    sanitize_macro_markdown_note(
                        raw_sm,
                        suppress_credit_spread_warning=latest_hy_safe,
                        strip_legacy_missing_spread_disclaimer=True,
                    )
                )
            lines.extend([
                f"### {sm.get('file_name', 'Strategy Report')} (`{sm.get('relative_path', 'N/A')}`)",
                rendered_sm,
                "",
                "---",
                "",
            ])


def format_global_and_catalog_notes(snapshot: MacroCorpusSnapshot) -> str:
    """Part 05: Global Policy Rates, Cross-Border Liquidity & Catalog Regional Notes.

    Fixes C04: Evaluates full_body before body_snippet so long notes are never truncated.
    """
    obs = snapshot.market_observables
    catalog_notes = snapshot.catalog_notes

    bis_st, _, bis_data = _extract_obs_payload(obs, "global_policy_rates")
    cr_st, _, cr_data = _extract_obs_payload(obs, "crypto_macro_liquidity")
    btc_etf_st, _, btc_etf_data = _extract_obs_payload(obs, "btc_spot_etf_flows")
    eth_etf_st, _, eth_etf_data = _extract_obs_payload(obs, "eth_spot_etf_flows")

    lines = [
        "# Global & Regional Macro Telemetry",
        "",
        "## 1. Cross-Border Policy Rates & Liquidity",
        f"- **BIS Global Policy Rates Status:** `{bis_st}`",
        f"- **Crypto Macro Liquidity Proxy Status:** `{cr_st}`",
        f"- **Spot ETF Flows (BTC / ETH) Status:** `BTC={btc_etf_st} | ETH={eth_etf_st}`",
        "",
    ]

    _add_policy_rates(bis_st, bis_data, lines)
    _add_crypto_liquidity(cr_data, cr_st, btc_etf_st, btc_etf_data, eth_etf_st, eth_etf_data, lines)

    if (btc_etf_st.startswith("cached") and isinstance(btc_etf_data, dict)) or (eth_etf_st.startswith("cached") and isinstance(eth_etf_data, dict)):
        lines.append("### US Spot Crypto ETF Institutional Flows")
        if btc_etf_st.startswith("cached") and isinstance(btc_etf_data, dict):
            _render_spot_etf_flows(lines, "BTC Spot ETFs", btc_etf_data)
        if eth_etf_st.startswith("cached") and isinstance(eth_etf_data, dict):
            _render_spot_etf_flows(lines, "ETH Spot ETFs", eth_etf_data)
        lines.append("")

    _add_prediction_markets(obs, lines)
    _add_perpetuals(obs, lines)
    _add_catalog_snapshots(snapshot, lines)

    latest_hy_safe = is_false_credit_spread_warning(
        (snapshot.latest_report or {}).get("observable_registry") if isinstance(snapshot.latest_report, dict) else None
    )

    _add_catalog_notes(catalog_notes, lines, latest_hy_safe)

    if snapshot.narrative_contexts:
        lines.extend([
            "## 3. Persisted Narrative Context Baselines",
            f"Total narrative context files: `{len(snapshot.narrative_contexts)}`",
            "",
        ])
        for nc in snapshot.narrative_contexts:
            lines.extend([
                f"### {nc.get('file_name', 'NarrativeContext')} (`{nc.get('relative_path', 'N/A')}`)",
                f"```json\n{json.dumps(nc.get('data', {}), ensure_ascii=False, indent=2, default=str)}\n```",
                "",
            ])

    _add_strategy_reports(snapshot, lines, latest_hy_safe)

    return "\n".join(lines)


def format_sector_rotation(snapshot: MacroCorpusSnapshot) -> str:
    """Part 06: Sector Rotation Dashboard Snapshot & Historical Metrics."""
    sec = snapshot.sector_rotation
    lines = [
        "# Sector Rotation & Industry Relative Strength",
        "",
    ]
    if not sec:
        lines.append("*No Sector Rotation snapshot is available in runtime store.*")
        return "\n".join(lines)

    state = sec.get("state") or {}
    latest_snap = sec.get("latest_snapshot") or sec.get("snapshot") or (
        sec if isinstance(sec.get("rows"), list) and sec.get("rows") else {}
    )
    hist_snaps = sec.get("historical_snapshots") or []
    rows = latest_snap.get("rows") if isinstance(latest_snap, dict) else None

    leading_list: List[str] = []
    weakening_list: List[str] = []
    lagging_list: List[str] = []
    improving_list: List[str] = []
    if isinstance(rows, list) and rows:
        for r in rows:
            if not isinstance(r, dict):
                continue
            q = r.get("quadrant")
            label = f"{r.get('ticker', '?')} ({r.get('name', '').split('(')[0].strip()})"
            if q == "Leading":
                leading_list.append(label)
            elif q == "Weakening":
                weakening_list.append(label)
            elif q == "Lagging":
                lagging_list.append(label)
            elif q == "Improving":
                improving_list.append(label)

    top_leaders = (
        state.get("leading_sectors")
        or sec.get("leaders")
        or leading_list
    )
    bottom_laggards = (
        state.get("lagging_sectors")
        or sec.get("laggards")
        or lagging_list
    )
    as_of_dt = state.get("latest_as_of") or state.get("updated_at") or (latest_snap.get("as_of_date") if isinstance(latest_snap, dict) else None) or "N/A"
    snap_id = state.get("latest_snapshot_id") or (latest_snap.get("snapshot_id") if isinstance(latest_snap, dict) else None) or "N/A"
    derived_regime = state.get("current_regime")
    if not derived_regime and isinstance(rows, list) and rows:
        derived_regime = (
            f"{len(leading_list)} Leading / {len(improving_list)} Improving / "
            f"{len(weakening_list)} Weakening / {len(lagging_list)} Lagging vs "
            f"{latest_snap.get('benchmark', 'SPY')}"
        )

    lines.extend([
        f"- **State Timestamp / As-Of Date:** `{as_of_dt}`",
        f"- **Latest Snapshot ID:** `{snap_id}`",
        f"- **Current RRG Regime Breakdown:** `{derived_regime or 'N/A'}`",
        f"- **Leading Sectors:** `{', '.join(top_leaders) if isinstance(top_leaders, list) and top_leaders else 'None'}`",
        f"- **Improving Sectors:** `{', '.join(improving_list) if improving_list else 'None'}`",
        f"- **Weakening Sectors:** `{', '.join(weakening_list) if weakening_list else 'None'}`",
        f"- **Lagging Sectors:** `{', '.join(bottom_laggards) if isinstance(bottom_laggards, list) and bottom_laggards else 'None'}`",
        "",
    ])
    if sec.get("summary"):
        lines.extend([f"- **Summary:** {sec.get('summary')}", ""])

    if isinstance(latest_snap, dict) and isinstance(rows, list) and rows:
        bm_ret = latest_snap.get("benchmark_returns_pct") or {}
        if isinstance(bm_ret, dict) and bm_ret:
            bm_str = ", ".join(f"{k}: `{_fmt_num_val(v, 2, '%', signed=True)}`" for k, v in bm_ret.items())
            lines.append(f"- **Benchmark ({latest_snap.get('benchmark', 'SPY')}) Returns:** {bm_str}")
            lines.append("")

        lines.extend([
            "## Current 11-Sector RRG & Relative Performance Table",
            "| Ticker | Sector | Quadrant | RS | Rel Trend | Rel Mom | Mom Dir | Changed At | 1W / 1M / 3M / 6M / 1Y / YTD Abs (%) | 1W / 1M / 3M / 6M / 1Y / YTD Excess (pp) | 1W / 1M / 3M / 6M / 1Y / YTD Rel (%) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        confirmed_transitions: List[Tuple[str, str, Dict[str, Any]]] = []
        provisional_transitions: List[Tuple[str, str, Dict[str, Any]]] = []
        horizons = (
            ("1w", "1W"),
            ("1m", "1M"),
            ("3m", "3M"),
            ("6m", "6M"),
            ("1y", "1Y"),
            ("ytd", "YTD"),
        )
        for r in rows:
            if not isinstance(r, dict):
                continue
            rets = r.get("returns_pct") or {}
            rmets = r.get("return_metrics") or {}
            abs_vals = []
            exc_vals = []
            rel_vals = []
            for lower_k, upper_k in horizons:
                rm_entry = rmets.get(upper_k) or rmets.get(lower_k) or {}
                v_abs = rets.get(f"{upper_k}_absolute_pct")
                if v_abs is None:
                    v_abs = rets.get(lower_k)
                if v_abs is None and isinstance(rm_entry, dict):
                    v_abs = rm_entry.get("absolute_return_pct")
                abs_vals.append(_fmt_num_val(v_abs, 1, signed=True))

                v_exc = rets.get(f"{upper_k}_excess_pp")
                if v_exc is None:
                    v_exc = rets.get(f"{upper_k}_excess_pct")
                if v_exc is None and isinstance(rm_entry, dict):
                    v_exc = rm_entry.get("excess_return_pp")
                exc_vals.append(_fmt_num_val(v_exc, 1, signed=True))

                v_rel = rets.get(f"{upper_k}_relative_pct")
                if v_rel is None and isinstance(rm_entry, dict):
                    v_rel = rm_entry.get("relative_return_pct")
                rel_vals.append(_fmt_num_val(v_rel, 1, signed=True))

            lines.append(
                f"| `{r.get('ticker', '?')}` | {r.get('name', 'N/A')} | **{r.get('quadrant', 'N/A')}** | "
                f"`{_fmt_num_val(r.get('relative_strength'), 2)}` | `{_fmt_num_val(r.get('relative_trend'), 2)}` | "
                f"`{_fmt_num_val(r.get('relative_momentum'), 2)}` | {r.get('momentum_direction', 'N/A')} | "
                f"`{r.get('quadrant_changed_at', 'N/A')}` | `{' / '.join(abs_vals)}` | "
                f"`{' / '.join(exc_vals)}` | `{' / '.join(rel_vals)}` |"
            )
            for ev in r.get("quadrant_transitions") or []:
                if isinstance(ev, dict):
                    dt_ev = str(ev.get("confirmed_at") or ev.get("changed_at") or "")
                    ev_type = str(ev.get("event_type") or "").strip().lower()
                    if ev_type == "transition":
                        provisional_transitions.append((dt_ev, str(r.get("ticker", "?")), ev))
                    else:
                        confirmed_transitions.append((dt_ev, str(r.get("ticker", "?")), ev))
        lines.append("")

        if confirmed_transitions:
            confirmed_transitions.sort(key=lambda x: x[0], reverse=True)
            lines.extend([
                "## Confirmed Sector Quadrant Transitions",
                "| Date | Ticker | Timeframe | From | To | Event Type |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for dt_ev, tk, ev in confirmed_transitions:
                lines.append(
                    f"| `{dt_ev}` | `{tk}` | `{ev.get('timeframe', 'daily')}` | "
                    f"{ev.get('from_quadrant', 'N/A')} | **{ev.get('to_quadrant', 'N/A')}** | `{ev.get('event_type', 'confirmed_transition')}` |"
                )
            lines.append("")

        if provisional_transitions:
            provisional_transitions.sort(key=lambda x: x[0], reverse=True)
            lines.extend([
                "## Provisional / Single-Day Sector Quadrant Transitions",
                "| Date | Ticker | Timeframe | From | To | Event Type |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for dt_ev, tk, ev in provisional_transitions:
                lines.append(
                    f"| `{dt_ev}` | `{tk}` | `{ev.get('timeframe', 'daily')}` | "
                    f"{ev.get('from_quadrant', 'N/A')} | **{ev.get('to_quadrant', 'N/A')}** | `{ev.get('event_type', 'transition')}` |"
                )
            lines.append("")
    elif latest_snap:
        lines.extend([
            "## Current Snapshot Payload",
            f"```json\n{json.dumps(latest_snap, ensure_ascii=False, indent=2, default=str)}\n```",
            "",
        ])

    if hist_snaps:
        lines.extend([
            f"## Retained Historical Sector Snapshots ({len(hist_snaps)})",
            "| Snapshot ID | As Of Date | Available Sectors | Leaders |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for hs in hist_snaps:
            if not isinstance(hs, dict):
                continue
            s_id = hs.get("snapshot_id", "N/A")
            h_snap = hs.get("snapshot") or {}
            h_as_of = h_snap.get("as_of_date", "N/A") if isinstance(h_snap, dict) else "N/A"
            h_avail = h_snap.get("available_sectors", "N/A") if isinstance(h_snap, dict) else "N/A"
            h_leaders = [
                str(hr.get("ticker"))
                for hr in (h_snap.get("rows") or [])
                if isinstance(hr, dict) and hr.get("quadrant") == "Leading"
            ] if isinstance(h_snap, dict) else []
            lines.append(f"| `{s_id}` | `{h_as_of}` | `{h_avail}` | `{', '.join(h_leaders) if h_leaders else 'Available in store'}` |")
        lines.append("")

    return "\n".join(lines)


def _clean_table_cell(val: Any, max_len: Optional[int] = None) -> str:
    """Normalize text inside Markdown table cells without raw HTML, newlines, or unescaped pipes."""
    text = _strip_html_for_markdown(val).replace("|", "/").strip()
    if max_len is not None and len(text) > max_len:
        return text[:max_len]
    return text


def _format_funnel_source(item: Dict[str, Any]) -> str:
    """Resolve publisher/source across legacy and canonical News Funnel payloads."""
    direct = item.get("publisher") or item.get("source")
    if direct:
        return str(direct)
    sources = item.get("sources")
    if isinstance(sources, list) and sources:
        return ", ".join(str(s) for s in sources)
    return "N/A"


def _format_funnel_impact(item: Dict[str, Any]) -> str:
    """Format canonical macro/asset impact scores with fallback to legacy single score."""
    macro_s = item.get("macro_impact_score")
    asset_s = item.get("asset_impact_score")
    if macro_s is not None or asset_s is not None:
        return f"Macro {macro_s if macro_s is not None else 'N/A'}/10, Asset {asset_s if asset_s is not None else 'N/A'}/10"
    legacy = item.get("impact_score") if item.get("impact_score") is not None else item.get("impact")
    return str(legacy) if legacy is not None else "N/A"


def _format_daily_digest_lines(digest: Dict[str, Any]) -> List[str]:
    """Format @Digest payload supporting both canonical digest_service keys and legacy keys."""
    digest_items = digest.get("items") or []
    yt_highlights = digest.get("youtube_highlights") or []
    digest_date = digest.get("date") or digest.get("as_of") or "latest"
    digest_period = digest.get("period") or digest.get("digest_type") or "daily"

    lines = [
        f"## 1. Daily Intelligence Digest ({digest_date} | {digest_period})",
        f"- **Market Mood:** `{digest.get('market_mood', 'neutral')}` — {digest.get('market_mood_summary', 'N/A')}",
    ]
    if digest.get("generated_at"):
        lines.append(f"- **Generated At:** `{str(digest['generated_at'])[:19]}`")
    if digest.get("transmission_chain") or digest.get("macro_transmission"):
        chain = digest.get("transmission_chain") or digest.get("macro_transmission")
        lines.append(f"- **Macro-to-Portfolio Transmission Chain:** {chain}")
    focus_raw = digest.get("top_portfolio_focus")
    if focus_raw:
        if isinstance(focus_raw, list):
            focus_str = ", ".join(str(f) for f in focus_raw)
            lines.append(f"- **Top Portfolio Focus:** `{focus_str}`")
        else:
            lines.append(f"- **Top Portfolio Focus:** {focus_raw}")
    lines.append("")

    if digest_items:
        lines.append(f"### Curated High-Impact News & Transmission ({len(digest_items)})")
        for idx, item in enumerate(digest_items, 1):
            if not isinstance(item, dict):
                continue
            tickers = ", ".join(str(t) for t in (item.get("affected_tickers") or [])) or "Macro"
            sectors = ", ".join(str(s) for s in (item.get("affected_sectors") or []))
            macro_imp = item.get("macro_impact_score", "N/A")
            asset_imp = item.get("asset_impact_score", "N/A")
            headline = _strip_html_for_markdown(item.get("thai_headline") or item.get("headline") or item.get("title") or "Untitled")
            cat_or_impact = item.get("impact_type") or item.get("category") or "N/A"
            fresh_tag = f" [{item['freshness_label']}]" if item.get("freshness_label") else ""
            primary_link = item.get("link") or (
                item["links"][0] if isinstance(item.get("links"), list) and item["links"] else ""
            )
            link_part = f" | [Source Link]({primary_link})" if primary_link else ""
            horizon_part = f" | **Horizon:** `{item['time_horizon']}`" if item.get("time_horizon") else ""
            sector_part = f" | **Sectors:** `{sectors}`" if sectors else ""
            lines.extend([
                f"#### {idx}. {headline}{fresh_tag}",
                f"- **Source / Time:** `{item.get('source', 'N/A')}` | `{item.get('published_at', 'N/A')}` | **Tickers:** `{tickers}`{link_part}",
                f"- **Category / Signal:** `{cat_or_impact}` | **Thesis Signal:** `{item.get('thesis_signal', 'N/A')}` | **Macro Impact:** `{macro_imp}/10` | **Asset Impact:** `{asset_imp}/10`{horizon_part}{sector_part}",
            ])
            what_happened = item.get("what_happened") or item.get("summary")
            if what_happened:
                lines.append(f"- **What Happened:** {_strip_html_for_markdown(what_happened)}")
            if item.get("why_it_matters"):
                lines.append(f"- **Why It Matters:** {_strip_html_for_markdown(item['why_it_matters'])}")
            if item.get("portfolio_impact_note"):
                lines.append(f"- **Portfolio Impact:** {_strip_html_for_markdown(item['portfolio_impact_note'])}")
            if item.get("youtube_corroboration"):
                lines.append(f"- **YouTube Corroboration:** `{item['youtube_corroboration']}`")
            lines.append("")

    if yt_highlights:
        lines.append(f"### YouTube & Macro Channel Highlights ({len(yt_highlights)})")
        for idx, yh in enumerate(yt_highlights, 1):
            if not isinstance(yh, dict):
                continue
            align = yh.get("alignment_with_news", "unknown")
            yt_title = yh.get("thai_title") or yh.get("title") or "Untitled Video"
            yt_tickers = yh.get("mentioned_tickers") or yh.get("affected_tickers") or []
            tickers_str = ", ".join(str(t) for t in yt_tickers) or "Macro"
            lines.extend([
                f"#### {idx}. {yt_title} ({yh.get('channel', 'YouTube')})",
                f"- **Published / Tickers:** `{yh.get('published_at', 'N/A')}` | **Mentioned Tickers:** `{tickers_str}`",
                f"- **Alignment with News:** `{align}`"
                + (f" — {yh['alignment_note']}" if yh.get("alignment_note") else ""),
            ])
            if yh.get("key_takeaways"):
                for kt in yh["key_takeaways"]:
                    lines.append(f"  - {kt}")
            lines.append("")

    return lines


def _format_weekly_digest_lines(weekly: Dict[str, Any], section_num: int) -> List[str]:
    """Render full Weekly Macro & Portfolio Intelligence Digest without truncation."""
    from_d = weekly.get("from_date") or "N/A"
    to_d = weekly.get("to_date") or weekly.get("digest_id") or "N/A"
    lines: List[str] = [
        f"## {section_num}. Weekly Intelligence Digest ({from_d} to {to_d})",
        f"- **Generated At:** `{weekly.get('generated_at', 'N/A')}` | **Digest ID:** `{weekly.get('digest_id', 'N/A')}`",
    ]
    if weekly.get("portfolio_health_summary"):
        lines.append(f"- **Portfolio Health Summary:** {weekly['portfolio_health_summary']}")
    lines.append("")

    for heading, key in [
        ("Executive Themes", "executive_themes"),
        ("Consensus Narratives", "consensus_narratives"),
        ("Contrarian Views & Pitches", "contrarian_and_pitches"),
        ("Week-Ahead Checklist", "week_ahead_checklist"),
    ]:
        val = weekly.get(key)
        if not val:
            continue
        lines.append(f"### {heading}")
        if isinstance(val, list):
            for entry in val:
                lines.append(f"- {entry}")
        elif isinstance(val, dict):
            lines.append(f"```json\n{json.dumps(val, ensure_ascii=False, indent=2, default=str)}\n```")
        else:
            lines.append(str(val))
        lines.append("")

    p_matrix = weekly.get("portfolio_matrix") or []
    if isinstance(p_matrix, list) and p_matrix:
        lines.extend(["### Weekly Portfolio Matrix"])
        for pm in p_matrix:
            pmd = _as_dict(pm)
            if isinstance(pmd, dict):
                lines.append(f"- {json.dumps(pmd, ensure_ascii=False, default=str)}")
            else:
                lines.append(f"- {pm}")
        lines.append("")

    w_items = weekly.get("items") or []
    if w_items:
        lines.append(f"### Weekly News Items ({len(w_items)})")
        for idx, item in enumerate(w_items, 1):
            if not isinstance(item, dict):
                continue
            headline = _strip_html_for_markdown(item.get("thai_headline") or item.get("headline") or item.get("title") or "Untitled")
            tickers = ", ".join(str(t) for t in (item.get("affected_tickers") or [])) or "Macro"
            sig_bits = []
            if item.get("thesis_signal"):
                sig_bits.append(f"Signal={item['thesis_signal']}")
            if item.get("impact_type"):
                sig_bits.append(f"Impact={item['impact_type']}")
            if item.get("macro_impact_score") is not None or item.get("asset_impact_score") is not None:
                sig_bits.append(f"Macro={item.get('macro_impact_score', 'N/A')}/Asset={item.get('asset_impact_score', 'N/A')}")
            sig_str = f" | {' | '.join(sig_bits)}" if sig_bits else ""
            lines.append(
                f"#### {idx}. {headline} (`{item.get('source', 'N/A')}` | `{item.get('published_at', 'N/A')}` | Tickers: `{tickers}`{sig_str})"
            )
            what = item.get("what_happened") or item.get("summary")
            if what:
                lines.append(f"- **Summary:** {_strip_html_for_markdown(what)}")
            if item.get("why_it_matters"):
                lines.append(f"- **Why It Matters:** {_strip_html_for_markdown(item['why_it_matters'])}")
            if item.get("portfolio_impact_note"):
                lines.append(f"- **Portfolio Impact:** {_strip_html_for_markdown(item['portfolio_impact_note'])}")
            item_links = item.get("links") or ([item["link"]] if item.get("link") else [])
            if item_links:
                lines.append(f"- **Links:** {', '.join(str(u) for u in item_links)}")
        lines.append("")

    w_yt = weekly.get("youtube_highlights") or []
    if w_yt:
        lines.append(f"### Weekly YouTube Highlights ({len(w_yt)})")
        for idx, yh in enumerate(w_yt, 1):
            yhd = _as_dict(yh)
            if not isinstance(yhd, dict):
                continue
            yt_tks = ", ".join(str(t) for t in (yhd.get("mentioned_tickers") or yhd.get("tickers") or []))
            yt_tks_part = f" | Tickers: `{yt_tks}`" if yt_tks else ""
            yt_align = f" | Alignment: `{yhd['alignment_with_news']}`" if yhd.get("alignment_with_news") else ""
            lines.append(
                f"- **{idx}. {yhd.get('thai_title') or yhd.get('title') or 'Video'}** (`{yhd.get('channel', 'YouTube')}` | `{yhd.get('published_at', 'N/A')}`{yt_tks_part}{yt_align}): "
                + "; ".join(str(k) for k in (yhd.get("key_takeaways") or []))
            )
        lines.append("")

    return lines


def _add_pending_news(pending: Any, lines: List[str]) -> None:
    if pending:
        lines.extend([
            "| ID | Title | Source | Impact | Date | Evidence Summary |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for p in pending:
            ev_id = p.get("event_id") or p.get("id") or "N/A"
            title = _clean_table_cell(p.get("canonical_title") or p.get("original_title") or p.get("title") or "N/A")
            source = _clean_table_cell(_format_funnel_source(p))
            impact = _clean_table_cell(_format_funnel_impact(p))
            pub_date = p.get("published_at") or p.get("ingested_at") or p.get("date") or "N/A"
            ev_summary = _clean_table_cell(
                p.get("comprehensive_summary") or p.get("summary") or p.get("snippet") or "-",
                max_len=None,
            )
            lines.append(
                f"| `{ev_id}` | {title} | {source} | {impact} | {pub_date} | {ev_summary} |"
            )
        lines.append("")
    else:
        lines.append("*No pending news events in the funnel.*")
        lines.append("")


def _add_synthesized_news(synthesized: Any, lines: List[str]) -> None:
    if synthesized:
        for idx, s in enumerate(synthesized, 1):
            ev_id = s.get("event_id") or s.get("id") or f"syn_{idx}"
            title = _strip_html_for_markdown(s.get("canonical_title") or s.get("original_title") or s.get("title") or "Untitled Event")
            source = _format_funnel_source(s)
            impact = _format_funnel_impact(s)
            pub_date = s.get("synthesized_at") or s.get("published_at") or s.get("ingested_at") or "N/A"
            lines.extend([
                f"### {idx}. {title} (`{ev_id}`)",
                f"- **Source:** {source} | **Impact:** {impact} | **Timestamp:** `{pub_date}`",
            ])
            if s.get("affected_tickers"):
                lines.append(f"- **Affected Tickers:** {', '.join(str(t) for t in s['affected_tickers'])}")
            summary_body = (
                s.get("comprehensive_summary")
                or s.get("synthesis_report")
                or s.get("narrative")
                or s.get("summary")
                or s.get("snippet")
            )
            if summary_body:
                lines.append(f"- **Synthesis / Evidence:** {_strip_html_for_markdown(summary_body)}")
            if s.get("transmission_chain"):
                lines.append(f"- **Transmission Chain:** {s['transmission_chain']}")
            if s.get("links"):
                lines.append(f"- **Links:** {', '.join(str(u) for u in s['links'])}")
            lines.append("")
    else:
        lines.append("*No synthesized events currently stored in the funnel.*")
        lines.append("")


def _add_filtered_news(filtered: Any, lines: List[str]) -> None:
    if filtered:
        lines.extend([
            "| ID | Title | Filter Reason | Date |",
            "| :--- | :--- | :--- | :--- |",
        ])
        # C06 fix: Formats all filtered events without arbitrary truncation
        for f in filtered:
            ev_id = f.get("event_id") or f.get("id") or "N/A"
            title = _clean_table_cell(f.get("canonical_title") or f.get("original_title") or f.get("title") or "N/A")
            reason = (
                f.get("filter_reason")
                or f.get("rejection_reason")
                or f.get("triage_reasoning")
                or f.get("error_msg")
                or f.get("status")
                or "N/A"
            )
            if f.get("macro_impact_score") is not None or f.get("asset_impact_score") is not None:
                reason = f"{reason} ({_format_funnel_impact(f)})"
            pub_date = f.get("published_at") or f.get("ingested_at") or f.get("date") or "N/A"
            lines.append(
                f"| `{ev_id}` | {title} | {_clean_table_cell(reason)} | {pub_date} |"
            )
        lines.append("")
    else:
        lines.append("*No filtered events logged.*")
        lines.append("")


def _add_raw_candidates(lines: List[str], sec_no: int, raw_candidates: Any) -> None:
    if raw_candidates:
        lines.extend([
            f"## {sec_no + 1}. Pre-Gate Raw News Candidates ({len(raw_candidates)})",
            "| Title | Source | Category | Age / Freshness | Published At | Summary | URL |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for rc in raw_candidates:
            if not isinstance(rc, dict):
                continue
            rc_title = _clean_table_cell(rc.get("canonical_title") or rc.get("original_title") or rc.get("title") or "N/A")
            rc_src = _clean_table_cell(_format_funnel_source(rc))
            rc_cat = _clean_table_cell(rc.get("category") or rc.get("topic") or "-")
            rc_fresh = _clean_table_cell(
                rc.get("freshness_reason") or rc.get("freshness_label") or (f"{rc['age_hours']}h" if rc.get("age_hours") is not None else "-")
            )
            rc_dt = rc.get("published_at") or rc.get("fetched_at") or "N/A"
            rc_sum = _clean_table_cell(rc.get("summary") or rc.get("snippet") or "-", max_len=None)
            rc_url = _clean_table_cell(rc.get("url") or rc.get("link") or "-")
            lines.append(f"| {rc_title} | {rc_src} | {rc_cat} | {rc_fresh} | `{rc_dt}` | {rc_sum} | {rc_url} |")
        lines.append("")


def _add_digest_history(snapshot: MacroCorpusSnapshot, lines: List[str], sec_no: int, raw_candidates: Any) -> None:
    if snapshot.digest_history:
        dh = snapshot.digest_history
        daily_hist_map = dh.get("daily_history") or {}
        weekly_hist_map = dh.get("weekly_history") or {}
        daily_dates = dh.get("daily_history_dates") or sorted(daily_hist_map.keys(), reverse=True)
        weekly_keys = dh.get("weekly_history_keys") or sorted(weekly_hist_map.keys(), reverse=True)
        cached_news_cands = dh.get("cached_news_candidates") or []
        cached_yt_cands = dh.get("cached_youtube_candidates") or []
        lines.extend([
            f"## {sec_no + (2 if raw_candidates else 1)}. Retained @Digest History & Cached Candidates",
            f"- **Retained Daily Digest Dates ({len(daily_dates)}):** {', '.join(f'`{d}`' for d in daily_dates) or 'None'}",
            f"- **Retained Weekly Digest Keys ({len(weekly_keys)}):** {', '.join(f'`{w}`' for w in weekly_keys) or 'None'}",
            f"- **Cached Pre-LLM Candidates:** News `{len(cached_news_cands)}` | YouTube `{len(cached_yt_cands)}` | Stale Dropped `{dh.get('stale_dropped_count', 0)}`",
            "",
        ])
        for d_key in daily_dates:
            d_obj = daily_hist_map.get(d_key)
            if isinstance(d_obj, dict):
                lines.append(
                    f"### Historical Daily Digest `{d_key}`: {d_obj.get('market_mood_summary') or d_obj.get('market_mood') or 'N/A'}"
                )
                if d_obj.get("transmission_chain"):
                    lines.append(f"- **Transmission Chain:** {d_obj['transmission_chain']}")
                for dit in (d_obj.get("items") or []):
                    if isinstance(dit, dict):
                        lines.append(
                            f"  - **{_strip_html_for_markdown(dit.get('thai_headline') or dit.get('title') or 'Item')}:** {_strip_html_for_markdown(dit.get('what_happened') or dit.get('summary') or '')}"
                        )
                lines.append("")
        for w_key in weekly_keys:
            w_obj = weekly_hist_map.get(w_key)
            if isinstance(w_obj, dict):
                lines.append(
                    f"### Historical Weekly Digest `{w_key}`: {w_obj.get('portfolio_health_summary') or w_obj.get('market_mood_summary') or 'N/A'}"
                )
                for wit in (w_obj.get("items") or []):
                    if isinstance(wit, dict):
                        lines.append(
                            f"  - **{_strip_html_for_markdown(wit.get('thai_headline') or wit.get('title') or 'Item')}:** {_strip_html_for_markdown(wit.get('what_happened') or wit.get('summary') or '')}"
                        )
                lines.append("")
        if cached_news_cands:
            lines.append(f"### Cached News Candidates in Digest Store ({len(cached_news_cands)})")
            for cn in cached_news_cands:
                if isinstance(cn, dict):
                    cn_title = _strip_html_for_markdown(cn.get("title") or cn.get("headline") or "Untitled")
                    cn_body = _strip_html_for_markdown(cn.get("summary") or "") or str(cn.get("link") or "")
                    lines.append(
                        f"- **{cn_title}** (`{cn.get('source', 'N/A')}` | `{cn.get('published_at', 'N/A')}`): {cn_body}"
                    )
            lines.append("")
        if cached_yt_cands:
            lines.append(f"### Cached YouTube Candidates in Digest Store ({len(cached_yt_cands)})")
            for cy in cached_yt_cands:
                if isinstance(cy, dict):
                    lines.append(
                        f"- **{cy.get('title') or cy.get('thai_title', 'Video')}** (`{cy.get('channel', 'YouTube')}` | `{cy.get('published_at', 'N/A')}`)"
                    )
            lines.append("")


def format_news_and_references(snapshot: MacroCorpusSnapshot) -> str:
    """Part 07: High-Impact Macro News Events, Daily/Weekly Digests (@Digest), Synthesized & Filtered Items."""
    news = snapshot.news_funnel or {}
    pending = news.get("pending", [])
    synthesized = news.get("synthesized", [])
    filtered = news.get("filtered", [])
    digest = snapshot.daily_digest if isinstance(snapshot.daily_digest, dict) else None
    weekly = snapshot.weekly_digest if isinstance(snapshot.weekly_digest, dict) else None

    lines = [
        "# Macro News Funnel & Content References",
        "",
        f"- **Pending High-Impact Events:** `{len(pending)}`",
        f"- **Synthesized High-Impact Events:** `{len(synthesized)}`",
        f"- **Filtered / Rejected Events:** `{len(filtered)}`",
        f"- **Daily Digest Available:** `{'Yes' if digest else 'No'}`",
        f"- **Weekly Digest Available:** `{'Yes' if weekly else 'No'}`",
        "",
    ]

    sec_no = 1
    if digest:
        lines.extend(_format_daily_digest_lines(digest))
        sec_no += 1

    if weekly:
        lines.extend(_format_weekly_digest_lines(weekly, sec_no))
        sec_no += 1

    lines.append(f"## {sec_no}. Pending High-Impact Macro Events")
    sec_no += 1

    _add_pending_news(pending, lines)

    lines.append(f"## {sec_no}. Synthesized High-Impact Macro Events (Completed Intelligence)")
    sec_no += 1
    _add_synthesized_news(synthesized, lines)

    lines.extend([
        f"## {sec_no}. Filtered or Rejected Macro Events (Auditing Context)",
    ])
    _add_filtered_news(filtered, lines)

    raw_candidates = news.get("raw_candidates") or []
    _add_raw_candidates(lines, sec_no, raw_candidates)
    _add_digest_history(snapshot, lines, sec_no, raw_candidates)

    return "\n".join(lines)


def format_structured_appendix(snapshot: MacroCorpusSnapshot) -> str:
    """Part 08: Structured Appendix preserving all raw schema fields and formulas.

    Fixes C07: In addition to indicator points, appends full raw JSON blocks for strategy report,
    market observables, Thailand hard data, sector rotation, and news funnel.
    """
    lines = [
        "# Structured Appendix & Lineage Mappings",
        "",
        "Preserves complete raw payloads, mathematical inputs, formulas, and unrendered fields.",
        "",
        "## 1. Indicator Series Data Points",
    ]

    for s in snapshot.indicator_series:
        series_lines = [
            f"### Series: {s.get('label')} (`{s.get('series_key')}`)",
            f"- **Indicator ID:** `{s.get('indicator_id')}`",
            f"- **Unit:** `{s.get('unit')}`",
            f"- **Points count:** `{len(s.get('points', []))}`",
        ]
        if s.get("error"):
            series_lines.append(f"- **Load Error:** `{s.get('error')}`")
        series_lines.extend([
            "```json",
            json.dumps(s, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])
        lines.extend(series_lines)

    latest_hy_safe = is_false_credit_spread_warning(
        (snapshot.latest_report or {}).get("observable_registry") if isinstance(snapshot.latest_report, dict) else None
    )

    # C07 addition: Full raw Strategy Report JSON (sanitized against legacy false warnings/disclaimers)
    if snapshot.latest_report:
        lines.extend([
            "## 2. Complete Strategy Report Canonical Payload",
            "```json:latest_report",
            json.dumps(
                sanitize_macro_report_copy(
                    snapshot.latest_report,
                    suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                    strip_legacy_missing_spread_disclaimer=True,
                ),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            "```",
            "",
        ])

    # C07 addition: Full raw Market Observables JSON
    if snapshot.market_observables:
        lines.extend([
            "## 3. Complete Market Observables Telemetry Snapshot",
            "```json:market_observables",
            json.dumps(snapshot.market_observables, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    # C07 addition: Full raw Thailand Hard Data JSON
    if snapshot.thailand_hard_data:
        lines.extend([
            "## 4. Complete Thailand Official Hard Data Payload",
            "```json:thailand_hard_data",
            json.dumps(snapshot.thailand_hard_data, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    # C07 addition: Complete untruncated Sector Rotation Payload (compact & history-deduplicated)
    if snapshot.sector_rotation:
        lines.extend([
            "## 5. Complete Sector Rotation Telemetry Payload",
            "```json:sector_rotation",
            _compact_json(_compact_sector_rotation(snapshot.sector_rotation)),
            "```",
            "",
        ])

    if snapshot.daily_digest:
        lines.extend([
            "## 6. Complete Daily Intelligence Digest Payload",
            "```json:daily_digest",
            json.dumps(snapshot.daily_digest, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    if snapshot.weekly_digest:
        lines.extend([
            "## 7. Complete Weekly Intelligence Digest Payload",
            "```json:weekly_digest",
            json.dumps(snapshot.weekly_digest, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    if snapshot.historical_reports:
        sanitized_hist = [
            sanitize_macro_report_copy(
                h,
                suppress_unsubstantiated_legacy_credit_warning=latest_hy_safe,
                strip_legacy_missing_spread_disclaimer=True,
            )
            if isinstance(h, dict)
            else h
            for h in snapshot.historical_reports
        ]
        lines.extend([
            "## 8. Complete Historical Macro Reports Payload",
            "```json:historical_reports",
            _compact_json(sanitized_hist),
            "```",
            "",
        ])

    if snapshot.news_funnel:
        lines.extend([
            "## 9. Complete Macro News Funnel Payload",
            "```json:news_funnel",
            _compact_json(snapshot.news_funnel),
            "```",
            "",
        ])

    if snapshot.catalog_notes:
        catalog_index = [
            {
                **{k: v for k, v in note.items() if k not in ("full_body", "body_snippet")},
                "full_body_rendered_in": "observables-global",
            }
            if isinstance(note, dict)
            else note
            for note in snapshot.catalog_notes
        ]
        lines.extend([
            "## 10. Complete Knowledge Catalog Notes Index & Provenance",
            "```json:catalog_notes",
            _compact_json(catalog_index),
            "```",
            "",
        ])

    if snapshot.narrative_contexts or snapshot.strategy_markdown_reports or snapshot.vault_observables_snapshots or snapshot.digest_history:
        strategy_md_index = [
            {
                **{k: v for k, v in sm.items() if k != "content"},
                "content_rendered_in": "observables-global",
            }
            if isinstance(sm, dict)
            else sm
            for sm in (snapshot.strategy_markdown_reports or [])
        ]
        lines.extend([
            "## 11. Extended Vault Baselines, Strategy Reports, Archived Observables & Digest History",
            "```json:extended_macro_archive",
            _compact_json(
                {
                    "narrative_contexts": snapshot.narrative_contexts,
                    "strategy_markdown_reports": strategy_md_index,
                    "vault_observables_snapshots": snapshot.vault_observables_snapshots,
                    "digest_history": snapshot.digest_history,
                }
            ),
            "```",
            "",
        ])

    if snapshot.metadata:
        lines.extend([
            "## 12. Snapshot Metadata & Warnings",
            "```json:metadata",
            json.dumps(snapshot.metadata, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ])

    return "\n".join(lines)
