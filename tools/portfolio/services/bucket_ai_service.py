"""AI-Powered Bucket Auto-Assignment Service.

Analyzes portfolio holdings against strategy bucket definitions and recommends
appropriate bucket placement for unassigned and misallocated assets.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from core.logger import get_logger
import core.llm_factory as llm_factory
from core.model_registry import get_model_name
from core.portfolio.fund_performance_models import FundFacts
from core.portfolio.security_identity import is_coop
from core.prompt_harness import get_harness
from tools.portfolio.domain.models import PortfolioState

logger = get_logger(__name__)

_STRATEGY_CHARS = 600


class HoldingBucketRecommendationItem(BaseModel):
    symbol: str
    asset_type: str = "Stock"
    current_bucket_id: Optional[str] = None
    recommended_bucket_id: Optional[str] = None
    is_changed: bool = False
    reason: str = ""
    # False when the AI left this holding out or named a bucket that does not exist
    is_evaluated: bool = True
    weight_percent: float = 0.0


class HoldingsBucketRecommendationResult(BaseModel):
    recommendations: List[HoldingBucketRecommendationItem] = Field(default_factory=list)
    summary: str = ""
    total_unassigned: int = 0
    total_mismatched: int = 0


class HoldingRecommendationLLMItem(BaseModel):
    symbol: str
    recommended_bucket_id: str
    reason: str


class HoldingBucketRecommendationLLMResult(BaseModel):
    recommendations: List[HoldingRecommendationLLMItem] = Field(default_factory=list)


def _holding_weights(state: PortfolioState) -> Dict[str, Decimal]:
    """Percent of the portfolio in each holding, by symbol."""
    values = {h.symbol: Decimal(str(h.market_value_thb or 0)) for h in state.holdings}
    total = sum(values.values(), Decimal("0"))
    if total <= 0:
        return {symbol: Decimal("0") for symbol in values}
    return {symbol: value / total * 100 for symbol, value in values.items()}


def _bucket_weights(state: PortfolioState, weights: Dict[str, Decimal]) -> Dict[str, Decimal]:
    totals = {t.bucket_id: Decimal("0") for t in state.allocation_targets}
    for h in state.holdings:
        if h.bucket_id in totals:
            totals[h.bucket_id] += weights[h.symbol]
    return totals


def _percent(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _describe_buckets(state: PortfolioState, weights: Dict[str, Decimal]) -> List[Dict[str, Any]]:
    policy = state.allocation_policy if isinstance(state.allocation_policy, dict) else {}
    purposes = {p.get("bucket_id"): p for p in policy.get("purpose_buckets") or [] if isinstance(p, dict)}
    current = _bucket_weights(state, weights)
    described = []
    for t in state.allocation_targets:
        purpose = purposes.get(t.bucket_id, {})
        described.append({
            "bucket_id": t.bucket_id,
            "name": t.name,
            "role": purpose.get("role"),
            "eligible_assets": purpose.get("eligible_assets") or [],
            "linked_goal": purpose.get("linked_goal_name"),
            "target_percent": t.target_percent,
            "current_percent": _percent(current[t.bucket_id]),
        })
    return described


def _describe_fund(symbol: str, fund_provider: Any) -> Optional[Dict[str, Any]]:
    """What the fund really holds and pays; None when the provider does not know it."""
    try:
        constituents = fund_provider.fetch_constituents(symbol)
        if constituents is None:
            return None
        facts = fund_provider.fetch_fund_facts(constituents.fund_id) if constituents.fund_id else FundFacts()
    except Exception as exc:
        logger.warning("No fund details for %s: %s", symbol, exc)
        return None
    return {
        "pays_dividend": {"PAYING": True, "NON_PAYING": False}.get(facts.dividend_policy or ""),
        "category": facts.category,
        "risk_level_1_to_8": facts.risk_level,
        "master_fund": constituents.master_fund_name,
        "investment_strategy": (facts.investment_strategy or "")[:_STRATEGY_CHARS] or None,
        "top_sectors": [s.sector_name_th for s in constituents.sector_breakdown[:3]],
    }


def _describe_holdings(
    state: PortfolioState, weights: Dict[str, Decimal], fund_provider: Any
) -> List[Dict[str, Any]]:
    fund_symbols = [h.symbol for h in state.holdings if h.asset_type == "Fund"] if fund_provider else []
    with ThreadPoolExecutor(max_workers=4) as pool:
        funds = dict(zip(fund_symbols, pool.map(lambda s: _describe_fund(s, fund_provider), fund_symbols)))

    current = _bucket_weights(state, weights)
    described = []
    for h in state.holdings:
        weight = weights[h.symbol]
        item: Dict[str, Any] = {
            "symbol": h.symbol,
            "name": h.company_name or h.symbol,
            "asset_type": h.asset_type,
            "current_bucket_id": h.bucket_id,
            "weight_percent": _percent(weight),
            "bucket_weight_if_placed_percent": {
                bucket_id: _percent(total if bucket_id == h.bucket_id else total + weight)
                for bucket_id, total in current.items()
            },
        }
        if h.asset_type == "Fund":
            item["fund"] = funds.get(h.symbol)
        elif is_coop(h.asset_type):
            item["about"] = "หุ้นสหกรณ์ออมทรัพย์: มูลค่าคงที่ ได้ปันผลปีละครั้ง ถอนได้ตามระเบียบสหกรณ์ ไม่ใช่หุ้นในตลาด"
        elif h.asset_type not in ("Cash", "Gold", "PVD"):
            item["pe_ratio"] = h.pe_ratio
            item["dividend_yield_percent"] = h.dividend_yield
            item["market_cap_tier"] = getattr(h, "market_cap_tier", None)
        described.append(item)
    return described


def _summarize(results: List[HoldingBucketRecommendationItem]) -> str:
    """Written from the results, because the AI has named holdings it did not move."""
    evaluated = sum(r.is_evaluated for r in results)
    moved = [r.symbol for r in results if r.is_changed]
    advice = f"แนะนำให้เปลี่ยนกลุ่ม {len(moved)} รายการ: {', '.join(moved)}" if moved else "ไม่มีรายการที่แนะนำให้ย้าย"
    return f"AI ประเมินแล้ว {evaluated} จาก {len(results)} รายการ {advice}"


def recommend_holding_buckets(
    state: PortfolioState, fund_provider: Any = None
) -> HoldingsBucketRecommendationResult:
    """Analyze all holdings in the portfolio state and generate AI bucket recommendations."""
    if not state.holdings:
        return HoldingsBucketRecommendationResult(
            recommendations=[],
            summary="ไม่มีสินทรัพย์ในพอร์ตการลงทุน",
            total_unassigned=0,
            total_mismatched=0,
        )

    if not state.allocation_targets:
        return HoldingsBucketRecommendationResult(
            recommendations=[],
            summary="ยังไม่ได้กำหนดกลุ่ม Strategy Buckets ในพอร์ต",
            total_unassigned=0,
            total_mismatched=0,
        )

    valid_bucket_ids = {t.bucket_id for t in state.allocation_targets}
    weights = _holding_weights(state)
    prompt = get_harness("bucket_assigner").get_system_prompt(
        buckets_json=json.dumps(_describe_buckets(state, weights), ensure_ascii=False, indent=2),
        holdings_json=json.dumps(_describe_holdings(state, weights, fund_provider), ensure_ascii=False, indent=2),
        holding_count=len(state.holdings),
    )

    try:
        llm_result: HoldingBucketRecommendationLLMResult = llm_factory.invoke_structured_llm(
            schema=HoldingBucketRecommendationLLMResult,
            model_env="BUCKET_AUTO_ASSIGN_MODEL",
            prompt_lines=[prompt],
            purpose="bucket_auto_assign",
            task="bucket_assign",
            default_model=get_model_name("extractor"),
            provider="google",
        )
    except Exception as exc:
        logger.error("AI Bucket Auto-assign invocation failed: %s", exc)
        raise RuntimeError(f"ระบบ AI ไม่สามารถวิเคราะห์การจัดกลุ่มได้ในขณะนี้: {exc}") from exc

    rec_map: Dict[str, HoldingRecommendationLLMItem] = {
        item.symbol.strip().upper(): item for item in llm_result.recommendations
    }

    results: List[HoldingBucketRecommendationItem] = []
    total_unassigned = 0
    total_mismatched = 0

    for h in state.holdings:
        sym_key = h.symbol.strip().upper()
        current_b = h.bucket_id
        is_unassigned = current_b not in valid_bucket_ids

        if is_unassigned:
            total_unassigned += 1

        rec_item = rec_map.get(sym_key)
        is_evaluated = rec_item is not None and rec_item.recommended_bucket_id in valid_bucket_ids
        if rec_item is not None and is_evaluated:
            target_b = rec_item.recommended_bucket_id
            reason = rec_item.reason
        else:
            target_b = None if is_unassigned else current_b
            reason = "AI ไม่ได้ประเมินรายการนี้ จึงคงไว้ตามเดิม"

        is_changed = is_evaluated and target_b != current_b
        if is_changed and not is_unassigned:
            total_mismatched += 1

        results.append(
            HoldingBucketRecommendationItem(
                symbol=h.symbol,
                asset_type=h.asset_type,
                current_bucket_id=current_b,
                recommended_bucket_id=target_b,
                is_changed=is_changed,
                reason=reason,
                is_evaluated=is_evaluated,
                weight_percent=float(weights[h.symbol]),
            )
        )

    return HoldingsBucketRecommendationResult(
        recommendations=results,
        summary=_summarize(results),
        total_unassigned=total_unassigned,
        total_mismatched=total_mismatched,
    )
