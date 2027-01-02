"""The simulated stock league."""
from typing import Any

from api.composition.entrance import wiring
from application.arena.ai_round import AiRound
from application.arena.notices import StartReminder
from application.arena.service import ArenaService
from application.arena.stock_list import ScreenerStockList


def get_arena_service() -> ArenaService:
    """The simulated stock league, for the web page and for its background job."""
    from datetime import datetime, timezone
    from uuid import uuid4

    from api.config import arena_enabled
    from api.db.adapters import SqliteArenaStoreAdapter
    from tools.arena.adapters.economy_refresh import refresh_economy
    from tools.arena.adapters.llm_contestant_adapter import LlmContestants
    from tools.desktop_notice import show_desktop_notice
    from tools.arena.adapters.price_adapter import YahooArenaPrices
    from tools.arena.adapters.research_adapter import ArenaResearch
    from tools.market.terminal_v2.adapters.rss_news_adapter import RssNewsDiscoveryAdapter

    def plain(found: Any) -> Any:
        return found.model_dump(mode="json") if hasattr(found, "model_dump") else found

    store = SqliteArenaStoreAdapter()
    research = ArenaResearch(
        report=lambda: plain(wiring().get_macro_service().dashboard()),
        rotation=lambda: plain(wiring().get_sector_rotation_service().latest(timeframe="weekly", tail=1)),
        calendar=lambda: plain(wiring().get_economic_calendar_service().get_calendar()),
        refresh=refresh_economy,
        headlines=RssNewsDiscoveryAdapter().company_news,
        after_reports=lambda symbol: wiring().get_event_study_service().run_event_study(symbol, "earnings", horizons=[5]),
        talked_about=lambda: wiring().get_stock_buzz_service().current()["stocks"],
        revenue=wiring().get_revenue_parts().of,
        cyclical=wiring().get_margin_cycle_service().for_the_text,
    )
    return ArenaService(
        store=store,
        prices=YahooArenaPrices(),
        stock_list=ScreenerStockList(wiring().get_equity_screener_service()),
        research=research,
        ai=AiRound(store, research, LlmContestants(), lambda: datetime.now(timezone.utc), lambda: uuid4().hex),
        notify=show_desktop_notice,
        enabled=arena_enabled(),
    )


def make_arena_start_reminder() -> StartReminder:
    from datetime import datetime, timezone

    from api.db.adapters import SqliteArenaStoreAdapter
    from tools.desktop_notice import show_desktop_notice

    return StartReminder(SqliteArenaStoreAdapter(), show_desktop_notice, lambda: datetime.now(timezone.utc))
