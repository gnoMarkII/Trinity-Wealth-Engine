"""Valuation and Credit Spread guardrail rules for Macro Strategy Direction."""
from decimal import Decimal, InvalidOperation
from typing import Any, Optional
from schemas.warning_registry import (
    WarningMessage,
    VALUATION_RICH_WARNING,
    CREDIT_SPREAD_WARNING,
)
from core.macro.constants import (
    VALUATION_RICH_ERP_THRESHOLD,
    VALUATION_RICH_ERP_THRESHOLD_DEC,
    CREDIT_SPREAD_DANGER_THRESHOLD,
    CREDIT_SPREAD_DANGER_THRESHOLD_DEC,
    CREDIT_SPREAD_WIDENING_3M_BPS_DEC,
)
from core.financial_parsers import extract_valuation_decimal, extract_valuation_metric
from validators.contradiction_rules import ContradictionFinding, apply_contradiction_findings

# Aliases for backward compatibility across valuation guardrails
_parse_val_to_float = extract_valuation_metric
_parse_val_to_decimal = extract_valuation_decimal
_MGMT_CREDIBILITY_MIN_DEC = Decimal("55.0")


def _to_dec(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool):
        return None
    try:
        d = val if isinstance(val, Decimal) else Decimal(str(val))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def check_valuation_contradiction(direction: Any, observable_registry: Optional[dict[str, Any]] = None) -> list[ContradictionFinding]:
    """
    Check if Equity Risk Premium (ERP) is below VALUATION_RICH_ERP_THRESHOLD (1.5%)
    when US Equities is Overweight with HIGH confidence and without hedging/defensive rationale.
    """
    findings: list[ContradictionFinding] = []
    reg = observable_registry if observable_registry is not None else getattr(direction, "observable_registry", {})
    if not reg and hasattr(direction, "market_observables"):
        reg = {o.observable_id: o for o in getattr(direction, "market_observables", [])}

    # Locate ERP observable
    erp_obs = None
    if isinstance(reg, dict):
        erp_obs = reg.get("obs_erp_gspc")
        if not erp_obs:
            for obs in reg.values():
                if "erp" in getattr(obs, "observable_id", "").lower() or "equity risk premium" in getattr(obs, "indicator", "").lower():
                    erp_obs = obs
                    break
    elif isinstance(reg, list):
        for obs in reg:
            if "erp" in getattr(obs, "observable_id", "").lower() or "equity risk premium" in getattr(obs, "indicator", "").lower():
                erp_obs = obs
                break

    if not erp_obs or not getattr(erp_obs, "is_valid", True):
        return findings

    # Get ERP decimal deterministically
    erp_dec: Optional[Decimal] = None
    meta = getattr(erp_obs, "metadata", {})
    if isinstance(meta, dict) and "erp_decimal" in meta and meta["erp_decimal"] is not None:
        erp_dec = _to_dec(meta["erp_decimal"])
    else:
        val_num = _parse_val_to_decimal(getattr(erp_obs, "value", None))
        if val_num is not None:
            # If value is e.g. 0.75 and unit is %, convert to decimal
            unit = str(getattr(erp_obs, "unit", "")).strip()
            erp_dec = (val_num / Decimal("100")) if (unit == "%" or val_num > Decimal("0.20")) else val_num

    if erp_dec is None or erp_dec >= VALUATION_RICH_ERP_THRESHOLD_DEC:
        return findings

    # Check US Equities allocation
    for a in getattr(direction, "asset_allocation", []):
        bucket = str(getattr(a, "asset_bucket", "")).lower()
        ac = str(getattr(a, "asset_class", "")).lower()
        stance = str(getattr(a, "stance", "")).split(".")[-1].upper()
        conf = str(getattr(a, "confidence", "")).lower()

        is_us_eq = (bucket == "equities" or "equity" in ac or "equities" in ac or "หุ้น" in ac) and ("us" in ac or "สหรัฐ" in ac or "s&p" in ac or "nasdaq" in ac or bucket == "equities")
        if is_us_eq and stance == "OVERWEIGHT" and conf == "high":
            # Check keywords for hedging or earnings revision
            text_lower = (
                str(getattr(a, "rationale", "")) + " " +
                " ".join(str(x) for x in getattr(a, "supporting_data", [])) + " " +
                str(getattr(a, "why_not_high", ""))
            ).lower()
            hedge_keywords = ["hedge", "defensive", "option", "put", "collar", "barbell", "earnings revision", "ป้องกันความเสี่ยง", "ปรับประมาณการ", "ประกันความเสี่ยง"]
            if not any(k in text_lower for k in hedge_keywords):
                findings.append(ContradictionFinding(
                    warning=WarningMessage(VALUATION_RICH_WARNING),
                    target_object=a,
                    downgrade_confidence=True,
                ))

    return findings


def _is_exact_hy_spread_id(obs_id: str) -> bool:
    oid = (obs_id or "").lower()
    return oid == "obs_hy_spread" or "bamlh0a0hym2" in oid or "hy_oas" in oid


def _is_hy_spread_obs(obs: Any) -> bool:
    """Match genuine High Yield Credit Spread/OAS observables; exclude bond ETFs (e.g. HYG) and price ratios."""
    if not obs or not getattr(obs, "is_valid", True):
        return False
    oid = str(getattr(obs, "observable_id", "") or "").lower()
    indicator = str(getattr(obs, "indicator", "") or "").lower()
    unit = str(getattr(obs, "unit", "") or "").strip().lower()

    if _is_exact_hy_spread_id(oid):
        return True
    if unit in ("usd", "$", "ratio", "shares"):
        return False
    if any(tok in oid or tok in indicator for tok in ("etf", "(hyg)", "_hyg_", "hyg/", "/hyg", "ratio")):
        return False
    return "high yield" in indicator and ("spread" in indicator or "oas" in indicator)


def _find_hy_spread_observable(reg: Any) -> Any:
    items = list(reg.values()) if isinstance(reg, dict) else list(reg) if isinstance(reg, list) else []
    if isinstance(reg, dict) and "obs_hy_spread" in reg and _is_hy_spread_obs(reg["obs_hy_spread"]):
        return reg["obs_hy_spread"]
    matches = [obs for obs in items if _is_hy_spread_obs(obs)]
    if not matches:
        return None
    matches.sort(key=lambda o: 0 if _is_exact_hy_spread_id(str(getattr(o, "observable_id", "") or "")) else 1)
    return matches[0]


def check_credit_spread_warning(direction: Any, observable_registry: Optional[dict[str, Any]] = None) -> list[ContradictionFinding]:
    """
    Check High Yield Credit Spread observable against CREDIT_SPREAD_DANGER_THRESHOLD (5.0%)
    or widening > 100 bps over 3 months. Warning-only (no confidence/conviction downgrade).
    """
    findings: list[ContradictionFinding] = []
    reg = observable_registry if observable_registry is not None else getattr(direction, "observable_registry", {})
    if not reg and hasattr(direction, "market_observables"):
        reg = {o.observable_id: o for o in getattr(direction, "market_observables", [])}

    hy_obs = _find_hy_spread_observable(reg)
    if not hy_obs or not getattr(hy_obs, "is_valid", True):
        return findings

    val_num: Optional[Decimal] = None
    meta = getattr(hy_obs, "metadata", {})
    widening_3m = Decimal("0")
    if isinstance(meta, dict):
        if "hy_spread_pct" in meta and meta["hy_spread_pct"] is not None:
            val_num = _to_dec(meta["hy_spread_pct"])
        if "widening_3m_bps" in meta and meta["widening_3m_bps"] is not None:
            parsed_w = _to_dec(meta["widening_3m_bps"])
            if parsed_w is not None:
                widening_3m = parsed_w

    if val_num is None:
        val_num = _parse_val_to_decimal(getattr(hy_obs, "value", None))

    if val_num is not None:
        if val_num > CREDIT_SPREAD_DANGER_THRESHOLD_DEC or widening_3m > CREDIT_SPREAD_WIDENING_3M_BPS_DEC:
            findings.append(ContradictionFinding(
                warning=WarningMessage(CREDIT_SPREAD_WARNING),
                target_object=direction,
                downgrade_confidence=False,
                downgrade_conviction=False,
            ))

    return findings


def validate_valuation_guardrails(direction: Any) -> list[ContradictionFinding]:
    findings = check_valuation_contradiction(direction)
    findings.extend(check_credit_spread_warning(direction))
    apply_contradiction_findings(findings, direction)
    return findings


def check_management_credibility_guardrail(
    credibility_score: Optional[float | Decimal],
    bias_classification: Optional[str] = None,
) -> list[str]:
    """Check management track record warnings for equity valuation & thesis discounting."""
    warnings: list[str] = []
    if bias_classification == "Overpromiser":
        warnings.append(
            "MANAGEMENT_OVERPROMISER_RISK: Company management has a documented history of guiding high "
            "and missing actuals (Overpromiser bias). Forward guidance and growth projections should be discounted."
        )
    score_dec = _to_dec(credibility_score)
    if score_dec is not None and score_dec < _MGMT_CREDIBILITY_MIN_DEC:
        warnings.append(
            f"MANAGEMENT_LOW_CREDIBILITY_RISK: Management commitment delivery score is {score_dec:.1f}/100 "
            "(Grade D/F). Track record reflects elevated miss and quiet-drop rates across past 8 quarters."
        )
    return warnings
