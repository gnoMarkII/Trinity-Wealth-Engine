"""Adapter for the persisted Macro news funnel store."""
from __future__ import annotations

from typing import Any

from tools.macro import news_funnel_store


class NewsFunnelStoreAdapter:
    def pending(self) -> list[dict[str, Any]]:
        return news_funnel_store.get_pending_high_impact_events()

    def filtered(self) -> list[dict[str, Any]]:
        return news_funnel_store.get_filtered_or_rejected_events()

    def synthesized(self) -> list[dict[str, Any]]:
        return news_funnel_store.get_synthesized_events()

    def raw_candidates(self) -> list[dict[str, Any]]:
        return news_funnel_store.get_raw_candidates()
