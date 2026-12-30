"""Earnings against estimates and analysts' ratings of US stocks, from Yahoo Finance."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import math
from typing import Any, Mapping, Optional, Tuple

import yfinance as yf

from core.company_data.models import Part
from core.logger import get_logger
from tools.market.company_data.bootstrap import get_company_data
from tools.market.terminal_v2.application.cache import TerminalTtlCache
from tools.market.terminal_v2.domain.errors import ProviderError
from tools.market.terminal_v2.domain.models import (
    AnalystRatingConsensus,
    EarningsSurpriseItem,
    NasdaqEarningsConsensusSnapshot,
)
from tools.market.terminal_v2.ports.driven_ports import NasdaqEquityIntelligencePort
from tools.market.yahoo_session import get_yahoo_session

logger = get_logger(__name__)

SOURCE = "Yahoo Finance"
CONSENSUS_TTL_SECONDS = 14400
# Half an answer is shown, but asked for again this soon.
PARTIAL_TTL_SECONDS = 300.0


def _surprises(history: Any) -> Tuple[EarningsSurpriseItem, ...]:
    """Newest quarter first. Yahoo gives the quarter, not the day the results came out."""
    if history is None or history.empty:
        return ()
    items = []
    for quarter, row in history.sort_index(ascending=False).iterrows():
        eps, estimate, surprise = (float(row[c]) for c in ("epsActual", "epsEstimate", "surprisePercent"))
        if math.isfinite(eps) and math.isfinite(estimate) and math.isfinite(surprise):
            items.append(EarningsSurpriseItem(
                fiscal_quarter_end=quarter.strftime("%b %Y"), date_reported="", eps=eps, consensus_eps=estimate,
                surprise_pct=float(Decimal(str(surprise)) * 100),  # Yahoo publishes a fraction
            ))
    return tuple(items)


def _ratings(symbol: str, info: Mapping[str, Any]) -> Optional[AnalystRatingConsensus]:
    key = str(info.get("recommendationKey") or "none")
    if key == "none":
        return None
    return AnalystRatingConsensus(
        symbol=symbol, consensus=key.replace("_", " ").title(),
        analyst_count=int(info.get("numberOfAnalystOpinions") or 0),  # 0 = count not stated (unknown)
        broker_names=(),
    )


class YFinanceConsensusAdapter(NasdaqEquityIntelligencePort):
    def __init__(self, cache: Optional[TerminalTtlCache] = None) -> None:
        self._cache = cache or TerminalTtlCache(
            default_ttl_seconds=CONSENSUS_TTL_SECONDS, max_stale_seconds=86400 * 2, max_entries=200
        )

    def fetch_earnings_consensus(self, symbol: str) -> NasdaqEarningsConsensusSnapshot:
        ticker = symbol.upper().strip()
        cache_key = f"yahoo:consensus:{ticker}"
        incomplete = False

        def _fetch() -> NasdaqEarningsConsensusSnapshot:
            nonlocal incomplete
            stock = yf.Ticker(ticker, session=get_yahoo_session())
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = (executor.submit(stock.get_earnings_history), executor.submit(self._info, ticker))
            errors = [future.exception() for future in futures]
            for error in filter(None, errors):
                logger.warning("Yahoo consensus request failed for %s: %s", ticker, error)
            if all(errors):
                raise ProviderError(f"Yahoo Finance did not respond for {ticker}", source=SOURCE) from errors[0]
            incomplete = any(errors)
            history, info = (None if future.exception() else future.result() for future in futures)
            surprises, ratings = _surprises(history), _ratings(ticker, info or {})
            found = bool(surprises) + bool(ratings)
            return NasdaqEarningsConsensusSnapshot(
                symbol=ticker,
                coverage_status=("no_coverage", "partial", "full")[found],
                has_earnings_surprise=bool(surprises),
                has_analyst_ratings=ratings is not None,
                surprise_history=surprises,
                ratings=ratings,
                source=SOURCE,
            )

        snapshot = self._cache.get_or_compute(cache_key, _fetch, ttl_seconds=CONSENSUS_TTL_SECONDS)
        if incomplete:
            self._cache.set(cache_key, snapshot, ttl_seconds=PARTIAL_TTL_SECONDS)
        return snapshot

    @staticmethod
    def _info(ticker: str) -> Mapping[str, Any]:
        company = get_company_data().get(ticker, Part.PROFILE)
        if company.is_old or not company.content.get("quoteType"):  # the card has no place for the day of an old rating
            raise ValueError("Yahoo returned no new company data")
        return company.content
