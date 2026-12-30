"""Valuation harness: capture the exact inputs both DCF engines receive, replay them offline,
and turn the outputs into ``ValuationSnapshot`` objects for the sanity checks.

Architecture Layer: tools/market (driven adapter / tooling). The checks themselves live in
``core.equity_analytics.valuation_sanity``; this module only moves data in and out.

Capture works by wrapping ``compute_institutional_reverse_dcf`` and ``compute_dcf_valuation``
inside ``tools.market.equity_analysis.valuation`` for the duration of one call, so no production code
path changes. Evidence (CAS) payloads written during a live run are redirected out of the vault.
"""
from __future__ import annotations

import contextlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from core.equity_analytics.sector_policy import is_balance_sheet_business
from core.equity_analytics.valuation_sanity import HistoricalYear, ValuationSnapshot
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import HistoricalFinancialItem

CAPTURE_FORMAT_VERSION = 1


def _dec(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


# ---------------------------------------------------------------------------
# Serialisation of DCF keyword arguments
# ---------------------------------------------------------------------------

# Both engines receive the same macro registry; it is stored once per capture under this key.
# The whole registry is kept: the engines scan every observable (10Y yield candidates, ERP),
# so trimming by name silently changed the risk-free rate in an earlier attempt.
SHARED_MACRO_REF = "__shared_macro_registry__"


def encode_macro_registry(registry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: (v.model_dump(mode="json", exclude_defaults=True) if hasattr(v, "model_dump") else v)
        for k, v in registry.items()
    }


def _encode_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if key == "macro_registry" and isinstance(value, dict):
            out[key] = encode_macro_registry(value)
        elif key == "historical_financials" and value is not None:
            out[key] = [h.model_dump(mode="json") if hasattr(h, "model_dump") else h for h in value]
        else:
            out[key] = value
    return out


def _decode_kwargs(kwargs: Dict[str, Any], shared_macro: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = dict(kwargs)
    if out.get("macro_registry") == SHARED_MACRO_REF:
        out["macro_registry"] = dict(shared_macro or {})
    if isinstance(out.get("macro_registry"), dict):
        out["macro_registry"] = {k: MarketObservable(**v) for k, v in out["macro_registry"].items()}
    if out.get("historical_financials") is not None:
        out["historical_financials"] = [HistoricalFinancialItem(**h) for h in out["historical_financials"]]
    return out


# ---------------------------------------------------------------------------
# Live capture
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def redirect_evidence_store(cas_dir: Path) -> Iterator[None]:
    """Send CAS evidence payloads to ``cas_dir`` instead of the vault for the duration of the block.

    The caller (scripts/run_valuation_harness.py) creates ``cas_dir``; this module writes nothing.
    """
    from tools.market import evidence_store

    previous = evidence_store._DEFAULT_CAS_DIR
    evidence_store._DEFAULT_CAS_DIR = cas_dir
    try:
        yield
    finally:
        evidence_store._DEFAULT_CAS_DIR = previous


@contextlib.contextmanager
def capture_dcf_inputs() -> Iterator[Dict[str, Any]]:
    """Record the keyword arguments each DCF engine receives inside the analysis."""
    from tools.market.equity_analysis import valuation

    captured: Dict[str, Any] = {}
    orig_reverse = valuation.compute_institutional_reverse_dcf
    orig_generic = valuation.compute_dcf_valuation

    def _reverse(**kwargs: Any) -> Any:
        captured["reverse_dcf_kwargs"] = _encode_kwargs(kwargs)
        return orig_reverse(**kwargs)

    def _generic(**kwargs: Any) -> Any:
        captured["generic_dcf_kwargs"] = _encode_kwargs(kwargs)
        return orig_generic(**kwargs)

    valuation.compute_institutional_reverse_dcf = _reverse
    valuation.compute_dcf_valuation = _generic
    try:
        yield captured
    finally:
        valuation.compute_institutional_reverse_dcf = orig_reverse
        valuation.compute_dcf_valuation = orig_generic


def run_live(ticker: str, cas_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run the full quant pipeline for one US ticker; return (quant_signals dict, capture record)."""
    from tools.market.equity_quant_tool import compute_equity_quant_signals

    with redirect_evidence_store(cas_dir), capture_dcf_inputs() as captured:
        raw = compute_equity_quant_signals.func(ticker, "US")
    payload = json.loads(raw)
    quant = payload.get("quant_signals", payload)
    record = {
        "format_version": CAPTURE_FORMAT_VERSION,
        "ticker": ticker.upper(),
        "as_of_date": quant.get("as_of_date"),
        "sector": quant.get("peer_sector"),
        "reverse_dcf_kwargs": captured.get("reverse_dcf_kwargs"),
        "generic_dcf_kwargs": captured.get("generic_dcf_kwargs"),
    }
    return quant, share_macro_registry(record)


def share_macro_registry(record: Dict[str, Any]) -> Dict[str, Any]:
    """Move an identical macro registry out of both kwargs blocks into one top-level copy."""
    blocks = [record.get(k) for k in ("reverse_dcf_kwargs", "generic_dcf_kwargs") if record.get(k)]
    registries = [b.get("macro_registry") for b in blocks if isinstance(b.get("macro_registry"), dict)]
    if registries and all(r == registries[0] for r in registries):
        record["macro_registry"] = registries[0]
        for b in blocks:
            if isinstance(b.get("macro_registry"), dict):
                b["macro_registry"] = SHARED_MACRO_REF
    return record


# ---------------------------------------------------------------------------
# Offline replay
# ---------------------------------------------------------------------------

def replay_capture(record: Dict[str, Any]) -> Dict[str, Any]:
    """Re-run the DCF engine from a capture record the way production does; returns a
    quant-signals-shaped dict. The forward view comes from the reverse DCF when it produced a
    valuation, otherwise from the FCF-growth fallback (when the capture recorded its inputs)."""
    from tools.market.dcf_valuation import compute_dcf_valuation, compute_institutional_reverse_dcf, derive_dcf_result

    quant: Dict[str, Any] = {"ticker": record.get("ticker"), "peer_sector": record.get("sector")}
    reverse = None
    if record.get("reverse_dcf_kwargs"):
        reverse, _ = compute_institutional_reverse_dcf(
            **_decode_kwargs(record["reverse_dcf_kwargs"], record.get("macro_registry"))
        )
        quant["reverse_dcf_result"] = reverse.model_dump(mode="json") if reverse else None
    forward = derive_dcf_result(reverse)
    if forward is None and record.get("generic_dcf_kwargs"):
        forward, _ = compute_dcf_valuation(**_decode_kwargs(record["generic_dcf_kwargs"], record.get("macro_registry")))
    if forward is not None or "generic_dcf_kwargs" in record:
        quant["dcf_result"] = forward.model_dump(mode="json") if forward else None
    return quant


# ---------------------------------------------------------------------------
# Snapshot building
# ---------------------------------------------------------------------------

def actual_ttm_fcf(record: Optional[Dict[str, Any]], quant: Dict[str, Any]) -> Optional[Decimal]:
    """TTM free cash flow after stock compensation when the capture has it (same basis as the
    model's NOPAT); otherwise reported FCF/share x shares, else FCF margin x revenue."""
    rev_kwargs = (record or {}).get("reverse_dcf_kwargs") or {}
    after_sbc = _dec(rev_kwargs.get("ttm_fcf_after_sbc"))
    if after_sbc is not None:
        return after_sbc
    gen = (record or {}).get("generic_dcf_kwargs") or {}
    fcf_ps, mcap, price = _dec(gen.get("fcf_per_share")), _dec(gen.get("market_cap")), _dec(gen.get("current_price"))
    if fcf_ps is not None and mcap is not None and price is not None and price > 0 and fcf_ps != 0:
        return fcf_ps * mcap / price
    margin = _dec(quant.get("fcf_margin_pct"))
    revenue = _dec((quant.get("reverse_dcf_result") or {}).get("base_revenue"))
    if margin is not None and revenue is not None:
        return margin / Decimal("100") * revenue
    return None


def model_nopat_ttm(record: Optional[Dict[str, Any]]) -> Optional[Decimal]:
    """Revenue x (EBIT margin + amortisation add-back) x (1 - tax): the NOPAT the reverse DCF projects from."""
    k = (record or {}).get("reverse_dcf_kwargs") or {}  # base_ebit_margin_pct here is the reported input
    if "ttm_fcf_after_sbc" not in k:
        return None  # capture predates the cash-earnings inputs
    revenue, margin, tax = _dec(k.get("base_revenue")), _dec(k.get("base_ebit_margin_pct")), _dec(k.get("tax_rate"))
    if revenue is None or margin is None or tax is None:
        return None
    addback = _dec(k.get("acquired_amortization_pct")) or Decimal("0")
    return revenue * (margin + max(addback, Decimal("0"))) / Decimal("100") * (Decimal("1") - tax)


def build_snapshot(ticker: str, quant: Dict[str, Any], record: Optional[Dict[str, Any]] = None) -> ValuationSnapshot:
    r = quant.get("reverse_dcf_result") or {}
    dcf = quant.get("dcf_result") or {}
    projections = r.get("explicit_forecast_5y") or []
    fixed = r.get("fixed_parameters") or {}
    tax_pct = _dec(fixed.get("tax_rate_pct"))
    history: List[HistoricalYear] = []
    for h in r.get("historical_financials_3y") or []:
        ebit, fcf = _dec(h.get("ebit")), _dec(h.get("fcf"))
        if ebit is not None and fcf is not None:
            history.append(HistoricalYear(ebit=ebit, fcf=fcf))
    base = (dcf.get("scenarios") or {}).get("base") or {}
    audit = r.get("valuation_sanity_audit") or {}
    sector = quant.get("peer_sector") or (record or {}).get("sector")
    return ValuationSnapshot(
        ticker=ticker.upper(),
        is_lender=is_balance_sheet_business(sector, ticker),
        archetype=r.get("company_archetype"),
        price=_dec(r.get("current_stock_price")),
        reverse_status=r.get("status"),
        solver_status=r.get("solver_status"),
        implied_growth_pct=_dec(r.get("market_implied_growth_pct")),
        intrinsic_today=_dec(r.get("intrinsic_value_today")),
        target_12m=_dec(r.get("target_price_12m")),
        upside_12m_pct=_dec(r.get("upside_12m_pct")),
        projected_fcf_year1=_dec(projections[0].get("projected_fcf")) if projections else None,
        actual_ttm_fcf=actual_ttm_fcf(record, quant),
        tax_rate=(tax_pct / Decimal("100")) if tax_pct is not None else None,
        history=tuple(history),
        model_nopat_ttm=model_nopat_ttm(record),
        consensus_target=_dec(r.get("consensus_target_price")),
        analyst_count=r.get("analyst_count"),
        generic_base_target=_dec(base.get("target_price")),
        terminal_value_share_pct=_dec(audit.get("terminal_value_pct_of_ev")),
    )
