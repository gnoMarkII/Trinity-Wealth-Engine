"""Macro API Schemas."""
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field
from core.financial_parsers import extract_valuation_decimal
from core.macro.constants import (
    CREDIT_SPREAD_DANGER_THRESHOLD_DEC,
    CREDIT_SPREAD_WIDENING_3M_BPS_DEC,
)
from core.macro.sanitizers import (
    resolve_verified_us_th_policy_spread_bps,
    sanitize_policy_spread_copy,
)
from schemas.warning_registry import CREDIT_SPREAD_WARNING, WarningMessage, translate_warning

class SourceOverrideAck(BaseModel):
    acknowledged: Literal[True]
    policy_version: Literal["unverified-draft-v1"]
    eligibility_token: str
    reason: Optional[str] = None


class UnverifiedDraftSelection(BaseModel):
    pitch_id: str
    ack: SourceOverrideAck


class WarningDTO(BaseModel):
    """แสดง warning แบบ generic — code อาจเป็น ID ที่ registry ยังไม่มี Thai template ก็ยังโชว์ได้
    (ไม่ hardcode switch-case ตาม warning_registry.py วันนี้ ดู Rev.5 ข้อ 7)
    """
    code: Optional[str] = None
    message: str


def _to_warning_dto(raw: str) -> WarningDTO:
    parsed = WarningMessage.from_str(raw)
    return WarningDTO(code=parsed.id if parsed else None, message=translate_warning(raw))


def _warnings(raw_list: list[str] | None) -> list[WarningDTO]:
    return [_to_warning_dto(w) for w in (raw_list or [])]


def _is_false_credit_spread_warning(registry: Any) -> bool:
    """Return True when the report's own valid HY Credit Spread (BAMLH0A0HYM2/OAS)
    is strictly within safe limits (<= 5.0% and 3M widening <= 100 bps), proving a
    legacy persisted CREDIT_SPREAD_WARNING was falsely triggered by the HYG ETF price bug.
    """
    if not isinstance(registry, dict) or not registry:
        return False

    exact_match: Optional[dict[str, Any]] = None
    fallback_match: Optional[dict[str, Any]] = None
    for key, item in registry.items():
        if not isinstance(item, dict) or item.get("is_valid") is False:
            continue
        oid = str(item.get("observable_id") or key or "").lower()
        indicator = str(item.get("indicator") or item.get("canonical_name") or "").lower()
        unit = str(item.get("unit") or "").strip().lower()
        if oid == "obs_hy_spread" or "bamlh0a0hym2" in oid or "hy_oas" in oid:
            exact_match = item
            break
        if unit in ("usd", "$", "ratio", "shares"):
            continue
        if any(tok in oid or tok in indicator for tok in ("etf", "(hyg)", "_hyg_", "hyg/", "/hyg", "ratio")):
            continue
        if "high yield" in indicator and ("spread" in indicator or "oas" in indicator):
            fallback_match = item

    hy_item = exact_match or fallback_match
    if not hy_item:
        return False

    meta = hy_item.get("metadata") if isinstance(hy_item.get("metadata"), dict) else {}
    val_dec: Optional[Decimal] = None
    if meta.get("hy_spread_pct") is not None:
        try:
            d = Decimal(str(meta["hy_spread_pct"]))
            if d.is_finite():
                val_dec = d
        except (InvalidOperation, ValueError, TypeError):
            val_dec = None
    if val_dec is None:
        val_dec = extract_valuation_decimal(hy_item.get("value"))
    if val_dec is None:
        return False

    widening_dec = Decimal("0")
    if meta.get("widening_3m_bps") is not None:
        try:
            w = Decimal(str(meta["widening_3m_bps"]))
            if w.is_finite():
                widening_dec = w
        except (InvalidOperation, ValueError, TypeError):
            widening_dec = Decimal("0")

    return (
        val_dec <= CREDIT_SPREAD_DANGER_THRESHOLD_DEC
        and widening_dec <= CREDIT_SPREAD_WIDENING_3M_BPS_DEC
    )


def _sanitized_validation_warnings(raw_list: list[str] | None, registry: Any) -> list[WarningDTO]:
    if not raw_list:
        return []
    suppress_credit = _is_false_credit_spread_warning(registry)
    filtered: list[str] = []
    for entry in raw_list:
        parsed = WarningMessage.from_str(entry)
        is_credit_warning = (parsed is not None and parsed.id == CREDIT_SPREAD_WARNING) or (
            isinstance(entry, str) and entry.strip() == CREDIT_SPREAD_WARNING
        )
        if suppress_credit and is_credit_warning:
            continue
        filtered.append(entry)
    return _warnings(filtered)


class AssetAllocationDTO(BaseModel):
    asset_class: str
    asset_bucket: Optional[str] = None
    region: str = "Global"
    stance: str
    confidence: str
    rationale: str
    supporting_data: list[str] = []
    why_not_high: str = ""
    allocation_delta: str = ""
    invalidation_conditions: list[str] = []
    source_refs: list[str] = []
    observable_refs: list[str] = []
    warnings: list[WarningDTO] = []


class PairTradeDTO(BaseModel):
    long_leg: str
    short_leg: str
    thesis: str
    catalyst: str
    risk: str
    time_horizon: str = ""
    confidence: str
    sizing_guidance: str = ""
    instrument_proxy: str = ""
    hedge_ratio: str = ""
    implementation_idea: str = ""
    entry_trigger: str = ""
    stop_loss_trigger: str = ""
    target_gain_or_rebalance: str = ""
    supporting_data: list[str] = []
    source_refs: list[str] = []
    observable_refs: list[str] = []
    warnings: list[WarningDTO] = []


class RiskScenarioDTO(BaseModel):
    tail_risk: str
    probability: str
    impact: str
    trigger_to_activate: str
    hedge_instruments: list[str] = []
    unwind_or_cover_condition: str = ""
    early_warning_indicators: list[str] = []
    mitigation_strategy: str = ""
    cost_or_tradeoff: str = ""
    hedge_size: str = ""
    hedge_purpose: str = ""
    supporting_data: list[str] = []
    warnings: list[WarningDTO] = []


class RegimeEvidenceDTO(BaseModel):
    dimension: str
    signal: str
    evidence: str
    conflict: str = ""
    confidence: str
    source_refs: list[str] = []
    observable_refs: list[str] = []


class PortfolioDTO(BaseModel):
    evaluated_at: str
    overall_regime: str
    time_horizon: str
    conviction_level: str
    conviction_rationale: str
    quant_narrative_alignment: str
    divergence_note: str = ""
    focus_themes: list[str] = []
    asset_allocation: list[AssetAllocationDTO] = []
    pair_trades: list[PairTradeDTO] = []
    risk_scenarios: list[RiskScenarioDTO] = []
    warnings: list[WarningDTO] = []


class MacroIndicatorDTO(BaseModel):
    indicator_id: str
    series_key: str
    label: str
    value: float | None = None
    display_value: str = ""
    unit: str = ""
    observed_at: str = ""
    provider: str = ""
    source_file: str = ""
    is_valid: bool = True
    stale_reason: str = ""
    chart_available: bool = False
    region: str = "Global"
    source_type: str = "provider"
    status: str = "verified"


class MacroReferenceDTO(BaseModel):
    reference_id: str
    kind: Literal["news", "youtube"]
    title: str
    url: str
    publisher: str = ""
    published_at: str = ""
    age_hours: int | None = None
    summary: str = ""
    thumbnail_url: str = ""
    is_stale: bool = False
    related_observable_ids: list[str] = []


class MacroSeriesPointDTO(BaseModel):
    observed_at: str
    value: float


class MacroIndicatorSeriesDTO(BaseModel):
    indicator_id: str
    series_key: str
    label: str
    unit: str
    range: Literal["1m", "3m", "1y"]
    points: list[MacroSeriesPointDTO] = []


class MacroDashboardDTO(BaseModel):
    evaluated_at: str
    overall_regime: str
    time_horizon: str
    conviction_level: str = ""
    conviction_rationale: str = ""
    quant_narrative_alignment: str = ""
    divergence_note: str = ""
    focus_themes: list[str] = []
    key_assumptions: list[str] = []
    regime_probabilities: dict[str, Any] = {}
    regime_evidence: list[RegimeEvidenceDTO] = []
    asset_allocation: list[AssetAllocationDTO] = []
    pair_trades: list[PairTradeDTO] = []
    risk_scenarios: list[RiskScenarioDTO] = []
    source_files: list[str] = []
    generated_by: str = ""
    dashboard_indicators: list[MacroIndicatorDTO] = []
    report_references: list[MacroReferenceDTO] = []
    thailand_market_stance: Optional[dict[str, Any]] = None
    warnings: list[WarningDTO] = []
    run_id: Optional[str] = None
    job_id: Optional[str] = None
    snapshot_id: Optional[str] = None
    strategy_report_id: Optional[str] = None
    sector_snapshot_id: Optional[str] = None
    sector_analysis: Optional[dict[str, Any]] = None
    run_started_at: Optional[str] = None
    regional_assessments: Optional[dict[str, Any]] = None
    observable_registry: Optional[dict[str, Any]] = None
    evaluated_sources: list[str] = []



def _asset_dto(a: dict, verified_us_th_spread_bps: Optional[Decimal] = None) -> AssetAllocationDTO:
    rationale, why_not_high = sanitize_policy_spread_copy(
        a.get("rationale", ""),
        a.get("why_not_high", ""),
        verified_us_th_spread_bps,
    )
    return AssetAllocationDTO(
        asset_class=a.get("asset_class", ""),
        asset_bucket=a.get("asset_bucket"),
        region=a.get("region", "Global") or "Global",
        stance=a.get("stance", ""),
        confidence=a.get("confidence", ""),
        rationale=rationale,
        supporting_data=a.get("supporting_data", []),
        why_not_high=why_not_high,
        allocation_delta=a.get("allocation_delta", ""),
        invalidation_conditions=a.get("invalidation_conditions", []),
        source_refs=a.get("source_refs", []),
        observable_refs=a.get("observable_refs", []),
        warnings=_warnings(a.get("validation_warnings")),
    )


def _pair_trade_dto(pt: dict) -> PairTradeDTO:
    return PairTradeDTO(
        long_leg=pt.get("long_leg", ""),
        short_leg=pt.get("short_leg", ""),
        thesis=pt.get("thesis", ""),
        catalyst=pt.get("catalyst", ""),
        risk=pt.get("risk", ""),
        time_horizon=pt.get("time_horizon", ""),
        confidence=pt.get("confidence", ""),
        sizing_guidance=pt.get("sizing_guidance", ""),
        instrument_proxy=pt.get("instrument_proxy", ""),
        hedge_ratio=pt.get("hedge_ratio", ""),
        implementation_idea=pt.get("implementation_idea", ""),
        entry_trigger=pt.get("entry_trigger", ""),
        stop_loss_trigger=pt.get("stop_loss_trigger", ""),
        target_gain_or_rebalance=pt.get("target_gain_or_rebalance", ""),
        supporting_data=pt.get("supporting_data", []),
        source_refs=pt.get("source_refs", []),
        observable_refs=pt.get("observable_refs", []),
        warnings=_warnings(pt.get("validation_warnings")),
    )


def _risk_scenario_dto(rs: dict) -> RiskScenarioDTO:
    return RiskScenarioDTO(
        tail_risk=rs.get("tail_risk", ""),
        probability=rs.get("probability", ""),
        impact=rs.get("impact", ""),
        trigger_to_activate=rs.get("trigger_to_activate", ""),
        hedge_instruments=rs.get("hedge_instruments", []),
        unwind_or_cover_condition=rs.get("unwind_or_cover_condition", ""),
        early_warning_indicators=rs.get("early_warning_indicators", []),
        mitigation_strategy=rs.get("mitigation_strategy", ""),
        cost_or_tradeoff=rs.get("cost_or_tradeoff", ""),
        hedge_size=rs.get("hedge_size", ""),
        hedge_purpose=rs.get("hedge_purpose", ""),
        supporting_data=rs.get("supporting_data", []),
        warnings=_warnings(rs.get("validation_warnings")),
    )


def _regime_evidence_dto(re_: dict) -> RegimeEvidenceDTO:
    return RegimeEvidenceDTO(
        dimension=re_.get("dimension", ""),
        signal=re_.get("signal", ""),
        evidence=re_.get("evidence", ""),
        conflict=re_.get("conflict", ""),
        confidence=re_.get("confidence", ""),
        source_refs=re_.get("source_refs", []),
        observable_refs=re_.get("observable_refs", []),
    )


def _macro_indicator_dto(item: Any) -> MacroIndicatorDTO:
    raw = item if isinstance(item, dict) else {}
    value = raw.get("value")
    if not isinstance(value, (int, float)):
        value = None
    return MacroIndicatorDTO(
        indicator_id=str(raw.get("indicator_id", "")),
        series_key=str(raw.get("series_key", "")),
        label=str(raw.get("label", "")),
        value=float(value) if value is not None else None,
        display_value=str(raw.get("display_value", "")),
        unit=str(raw.get("unit", "")),
        observed_at=str(raw.get("observed_at", "")),
        provider=str(raw.get("provider", "")),
        source_file=str(raw.get("source_file", "")),
        is_valid=bool(raw.get("is_valid", True)),
        stale_reason=str(raw.get("stale_reason", "")),
        chart_available=bool(raw.get("chart_available", False)),
        region=str(raw.get("region", "Global") or "Global"),
        source_type=str(raw.get("source_type", "provider") or "provider"),
        status=str(raw.get("status", "verified") or "verified"),
    )


def _macro_reference_dto(item: Any) -> MacroReferenceDTO | None:
    raw = item if isinstance(item, dict) else {}
    kind = raw.get("kind")
    url = str(raw.get("url", ""))
    if kind not in {"news", "youtube"} or not url.startswith("https://"):
        return None
    related_ids = raw.get("related_observable_ids", [])
    return MacroReferenceDTO(
        reference_id=str(raw.get("reference_id", "")),
        kind=kind,
        title=str(raw.get("title", "")),
        url=url,
        publisher=str(raw.get("publisher", "")),
        published_at=str(raw.get("published_at", "")),
        age_hours=raw.get("age_hours") if isinstance(raw.get("age_hours"), int) else None,
        summary=str(raw.get("summary", "")),
        thumbnail_url=str(raw.get("thumbnail_url", "")) if str(raw.get("thumbnail_url", "")).startswith("https://") else "",
        is_stale=bool(raw.get("is_stale", False)),
        related_observable_ids=[str(value) for value in related_ids] if isinstance(related_ids, list) else [],
    )


def portfolio_dto_from_raw(raw: dict) -> PortfolioDTO:
    """map จาก dict ที่ json.load มาตรงๆ จากไฟล์ sidecar — ไม่ re-instantiate ผ่าน
    MacroStrategyDirection(**raw) เพราะจะไป trigger guardrail validator ซ้ำโดยไม่จำเป็น
    (ข้อมูลผ่าน validation ครบแล้วตอนเขียนไฟล์)
    """
    verified_spread = resolve_verified_us_th_policy_spread_bps(raw)
    return PortfolioDTO(
        evaluated_at=raw.get("evaluated_at", ""),
        overall_regime=raw.get("overall_regime", ""),
        time_horizon=raw.get("time_horizon", ""),
        conviction_level=raw.get("conviction_level", ""),
        conviction_rationale=raw.get("conviction_rationale", ""),
        quant_narrative_alignment=raw.get("quant_narrative_alignment", ""),
        divergence_note=raw.get("divergence_note", ""),
        focus_themes=raw.get("focus_themes", []),
        asset_allocation=[_asset_dto(a, verified_spread) for a in raw.get("asset_allocation", [])],
        pair_trades=[_pair_trade_dto(pt) for pt in raw.get("pair_trades", [])],
        risk_scenarios=[_risk_scenario_dto(rs) for rs in raw.get("risk_scenarios", [])],
        warnings=_sanitized_validation_warnings(raw.get("validation_warnings"), raw.get("observable_registry"))
        + _warnings(raw.get("stale_data_warnings")),
    )


def macro_dashboard_dto_from_raw(raw: dict) -> MacroDashboardDTO:
    report_references = [_macro_reference_dto(item) for item in raw.get("report_references", [])]
    verified_spread = resolve_verified_us_th_policy_spread_bps(raw)
    raw_th_stance = raw.get("thailand_market_stance")
    if isinstance(raw_th_stance, dict) and isinstance(raw_th_stance.get("rationale"), str):
        th_stance_copy = dict(raw_th_stance)
        th_rat, _ = sanitize_policy_spread_copy(th_stance_copy["rationale"], "", verified_spread)
        th_stance_copy["rationale"] = th_rat
        thailand_market_stance = th_stance_copy
    else:
        thailand_market_stance = raw_th_stance
    return MacroDashboardDTO(
        evaluated_at=raw.get("evaluated_at", ""),
        overall_regime=raw.get("overall_regime", ""),
        time_horizon=raw.get("time_horizon", ""),
        conviction_level=raw.get("conviction_level", ""),
        conviction_rationale=raw.get("conviction_rationale", ""),
        quant_narrative_alignment=raw.get("quant_narrative_alignment", ""),
        divergence_note=raw.get("divergence_note", ""),
        focus_themes=raw.get("focus_themes", []),
        key_assumptions=raw.get("key_assumptions", []),
        regime_probabilities=raw.get("regime_probabilities", {}),
        regime_evidence=[_regime_evidence_dto(r) for r in raw.get("regime_evidence", [])],
        asset_allocation=[_asset_dto(a, verified_spread) for a in raw.get("asset_allocation", [])],
        pair_trades=[_pair_trade_dto(pt) for pt in raw.get("pair_trades", [])],
        risk_scenarios=[_risk_scenario_dto(rs) for rs in raw.get("risk_scenarios", [])],
        source_files=raw.get("source_files", []),
        generated_by=raw.get("generated_by", ""),
        dashboard_indicators=[_macro_indicator_dto(item) for item in raw.get("dashboard_indicators", [])],
        report_references=[item for item in report_references if item is not None],
        thailand_market_stance=thailand_market_stance,
        warnings=_sanitized_validation_warnings(raw.get("validation_warnings"), raw.get("observable_registry"))
        + _warnings(raw.get("stale_data_warnings")),
        run_id=raw.get("run_id"),
        job_id=raw.get("job_id"),
        snapshot_id=raw.get("snapshot_id"),
        strategy_report_id=raw.get("strategy_report_id"),
        sector_snapshot_id=raw.get("sector_snapshot_id"),
        sector_analysis=raw.get("sector_analysis"),
        run_started_at=raw.get("run_started_at"),
        regional_assessments=raw.get("regional_assessments"),
        observable_registry=raw.get("observable_registry"),
        evaluated_sources=raw.get("evaluated_sources", []),
    )




class MacroAsOfRowDTO(BaseModel):
    series_id: str
    observation_date: str
    cutoff_date: str
    selected_vintage_date: Optional[str] = None
    asof_value: Optional[float] = None
    latest_vintage_date: Optional[str] = None
    latest_value: Optional[float] = None
    revision_after_cutoff: Optional[float] = None
    unit: str
    seasonal_adjustment: str
    status: str = "REVIEW_REQUIRED"
    evidence_label: str = "SYNTHETIC"


class MacroVintageWalkResponseDTO(BaseModel):
    cutoff_date: str
    rows: list[MacroAsOfRowDTO]
    total_series_count: int
    status: str = "REVIEW_REQUIRED"


class ThaiHardDataRecordDTO(BaseModel):
    series_id: str
    indicator_name: str
    thai_label: str
    source_authority: str
    frequency: str
    unit: str
    value: Optional[float] = None
    prev: Optional[float] = None
    ma: Optional[float] = None
    period: Optional[str] = None
    observed_at: Optional[str] = None
    published_at: Optional[str] = None
    is_verified: bool = False
    status: str = "missing"
    age_days: Optional[int] = None
    cutoff_days: int = 90
    sync_mode: str = "manual_official"
    editable: bool = False
    gap_reason: str = ""


class EconomicEventDTO(BaseModel):
    kind: str
    title: str
    why: str
    country: Literal["US", "TH", "EU", "JP"]
    importance: Literal["high", "medium"]
    event_date: str = Field(description="Date in Thailand")
    event_time: Optional[str] = Field(default=None, description="Time in Thailand (HH:MM), null when no official time is known")
    local_date: str = Field(description="Date where the announcement is made")
    days_until: int
    may_move: bool = Field(description="Taken from the yearly table, so a later change is not seen")
    source_name: str
    source_url: str


class EconomicCalendarSourceDTO(BaseModel):
    source_id: str
    name: str
    status: Literal["current", "saved", "missing", "ending", "ended"] = Field(
        description="saved: the site cannot be read now; ending / ended: the schedule needs next year's dates"
    )
    fetched_at: Optional[str] = None
    last_date: Optional[str] = None


class EconomicCalendarDTO(BaseModel):
    generated_at: str
    events: list[EconomicEventDTO] = Field(default_factory=list)
    sources: list[EconomicCalendarSourceDTO] = Field(default_factory=list)


class ThaiHardDataSnapshotDTO(BaseModel):
    as_of_date: str
    last_refreshed_at: Optional[str] = None
    last_synced_at: Optional[str] = None
    records: list[ThaiHardDataRecordDTO] = Field(default_factory=list)
    verified_count: int = 0
    total_count: int = 0
    data_gaps: list[str] = Field(default_factory=list)
    is_hard_data_complete: bool = False


class ThaiHardDataRecordRequestDTO(BaseModel):
    series_id: str = Field(..., min_length=3, max_length=64)
    value: Optional[float] = None
    prev: Optional[float] = None
    period: Optional[str] = Field(default=None, max_length=32)
    observed_at: Optional[str] = Field(default=None, max_length=32)
    published_at: Optional[str] = Field(default=None, max_length=32)
    source_authority: Optional[str] = Field(default=None, max_length=200)
    csv_text: Optional[str] = Field(default=None, max_length=200000)
