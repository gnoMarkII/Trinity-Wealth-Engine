"""Core News and YouTube Digest Package (Pure Domain Layer)."""
from core.news_digest.models import (
    FreshnessTier,
    MarketMood,
    PortfolioHoldingContext,
    PortfolioImpactType,
    PreLLMNewsCandidate,
    PreLLMYouTubeCandidate,
    ThesisSignal,
)
from core.news_digest.engine import (
    build_one_shot_daily_prompt,
    build_one_shot_weekly_prompt,
    evaluate_freshness,
    filter_fresh_news_candidates,
    match_tickers_and_portfolio,
)

__all__ = [
    "FreshnessTier",
    "ThesisSignal",
    "PortfolioImpactType",
    "MarketMood",
    "PortfolioHoldingContext",
    "PreLLMNewsCandidate",
    "PreLLMYouTubeCandidate",
    "evaluate_freshness",
    "filter_fresh_news_candidates",
    "match_tickers_and_portfolio",
    "build_one_shot_daily_prompt",
    "build_one_shot_weekly_prompt",
]
