"""Reading and writing helpers that several parts of the macro files use."""
from __future__ import annotations

import dataclasses
import html
import json
import re
from typing import Any, Dict, Optional, Tuple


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


def _compact_json(payload: Any) -> str:
    """Serialize large appendix payloads compactly with line breaks so NotebookLM DOM reads stay aligned."""
    return json.dumps(payload, ensure_ascii=False, separators=(",\n", ":"), default=str)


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


def _clean_table_cell(val: Any, max_len: Optional[int] = None) -> str:
    """Normalize text inside Markdown table cells without raw HTML, newlines, or unescaped pipes."""
    text = _strip_html_for_markdown(val).replace("|", "/").strip()
    if max_len is not None and len(text) > max_len:
        return text[:max_len]
    return text
