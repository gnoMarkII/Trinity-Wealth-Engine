"""Pure standard-library domain models for News and YouTube Digest.

Architecture Rule (Layer 1 - Core):
Strictly stdlib only — zero Pydantic, FastAPI, or infrastructure imports.
LLM structured output Pydantic schemas live in `schemas/news_digest_schemas.py`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional

FreshnessTier = Literal["ultra_fresh", "fresh_today", "weekly_window", "stale"]
ThesisSignal = Literal["thesis_breaker", "buy_on_dip", "thesis_reinforcer", "noise"]
PortfolioImpactType = Literal[
    "direct_holding",
    "fund_lookthrough",
    "watchlist",
    "second_order",
    "macro_general",
]
MarketMood = Literal["risk_on", "risk_off", "mixed"]


@dataclass
class PortfolioHoldingContext:
    """Context of investor holding or watchlist item matching news/video."""

    symbol: str
    impact_type: Literal["direct_holding", "fund_lookthrough", "watchlist"]
    company_name: Optional[str] = None
    weight_pct: Optional[float] = None
    unrealized_pnl_pct: Optional[float] = None
    source_fund_codes: List[str] = field(default_factory=list)
    target_entry_price: Optional[float] = None
    sector: Optional[str] = None

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def model_validate(cls, data: Any) -> "PortfolioHoldingContext":
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for PortfolioHoldingContext, got {type(data).__name__}")
        return cls(
            symbol=str(data["symbol"]),
            impact_type=data["impact_type"],
            company_name=data.get("company_name"),
            weight_pct=data.get("weight_pct"),
            unrealized_pnl_pct=data.get("unrealized_pnl_pct"),
            source_fund_codes=list(data.get("source_fund_codes") or []),
            target_entry_price=data.get("target_entry_price"),
            sector=data.get("sector"),
        )


@dataclass
class PreLLMNewsCandidate:
    """Cleaned, deduplicated, and freshness-checked news candidate ready for triage."""

    candidate_id: str
    title: str
    source: str
    summary: str = ""
    links: List[str] = field(default_factory=list)
    sources_count: int = 1
    published_at: Optional[str] = None
    age_hours: int = 0
    freshness_tier: FreshnessTier = "fresh_today"
    freshness_label: str = ""
    is_stale: bool = False
    matched_tickers: List[str] = field(default_factory=list)
    portfolio_badges: List[PortfolioHoldingContext] = field(default_factory=list)

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def model_validate(cls, data: Any) -> "PreLLMNewsCandidate":
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for PreLLMNewsCandidate, got {type(data).__name__}")
        raw_badges = data.get("portfolio_badges") or []
        badges = [PortfolioHoldingContext.model_validate(b) for b in raw_badges]
        return cls(
            candidate_id=str(data["candidate_id"]),
            title=str(data["title"]),
            source=str(data["source"]),
            summary=str(data.get("summary") or ""),
            links=list(data.get("links") or []),
            sources_count=int(data.get("sources_count", 1)),
            published_at=data.get("published_at"),
            age_hours=int(data.get("age_hours", 0)),
            freshness_tier=data.get("freshness_tier", "fresh_today"),
            freshness_label=str(data.get("freshness_label") or ""),
            is_stale=bool(data.get("is_stale", False)),
            matched_tickers=list(data.get("matched_tickers") or []),
            portfolio_badges=badges,
        )


@dataclass
class PreLLMYouTubeCandidate:
    """Cleaned YouTube candidate ready for investor curation before LLM call."""

    video_id: str
    title: str
    channel: str
    link: str
    published_at: Optional[str] = None
    age_hours: int = 0
    freshness_tier: FreshnessTier = "fresh_today"
    freshness_label: str = ""
    thumbnail: str = ""
    is_fetched: bool = False
    cached_summary_snippet: Optional[str] = None
    cached_tickers: List[str] = field(default_factory=list)

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def model_validate(cls, data: Any) -> "PreLLMYouTubeCandidate":
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for PreLLMYouTubeCandidate, got {type(data).__name__}")
        return cls(
            video_id=str(data["video_id"]),
            title=str(data["title"]),
            channel=str(data["channel"]),
            link=str(data["link"]),
            published_at=data.get("published_at"),
            age_hours=int(data.get("age_hours", 0)),
            freshness_tier=data.get("freshness_tier", "fresh_today"),
            freshness_label=str(data.get("freshness_label") or ""),
            thumbnail=str(data.get("thumbnail") or ""),
            is_fetched=bool(data.get("is_fetched", False)),
            cached_summary_snippet=data.get("cached_summary_snippet"),
            cached_tickers=list(data.get("cached_tickers") or []),
        )
