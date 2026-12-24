"""Outbound ports for Macro and portfolio calendar use cases."""
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, Tuple

from core.macro.economic_calendar import EconomicRelease


class StrategySnapshotPort(Protocol):
    def latest(self) -> Dict[str, Any]:
        ...

    def report_by_id(self, strategy_report_id: str) -> Dict[str, Any]:
        ...


class IndicatorSeriesPort(Protocol):
    def load(self, series_key: str, range_name: str) -> List[Dict[str, Any]]:
        ...


class NewsFunnelPort(Protocol):
    def pending(self) -> List[Dict[str, Any]]:
        ...

    def filtered(self) -> List[Dict[str, Any]]:
        ...

    def reject(self, event_id: str) -> int:
        """Reject an event and return the remaining pending count."""
        ...


class NewsFunnelCardPort(Protocol):
    """Persistence port for the approval card emitted by the funnel."""

    def upsert_open_card(self, card: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically create or update the open card for a flow."""
        ...

    def find_open_card(self, flow: str) -> Optional[Dict[str, Any]]:
        ...

    def create_card(self, card: Dict[str, Any]) -> None:
        ...

    def update_card(self, card_id: str, card: Dict[str, Any]) -> None:
        ...


class NewsFunnelPromptPort(Protocol):
    def format_prompt(self, period: str, events: List[Dict[str, Any]]) -> str:
        ...


class PortfolioReadPort(Protocol):
    def get_state(self, portfolio_id: str) -> Any:
        ...

    def get_watchlist(self, portfolio_id: str) -> Any:
        ...


class AssetResolverPort(Protocol):
    def resolve(self, symbol: str) -> Any:
        ...


class MarketCalendarPort(Protocol):
    def fetch(self, provider_symbol: str) -> Dict[str, Any]:
        ...


class ThaiHardDataPort(Protocol):
    """Persistence and keyless sync port for official Thailand macroeconomic records."""

    def load_snapshot_raw(self) -> Dict[str, Any]:
        ...

    def sync_keyless(self) -> Dict[str, Any]:
        ...

    def sync_if_stale(self, max_age_hours: float = 24.0) -> bool:
        """Sync only when the last feed sync is older than ``max_age_hours``; never raises."""
        ...

    def save_record(self, series_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
        ...

    def import_csv(
        self, series_id: str, csv_text: str, default_authority: str
    ) -> Dict[str, Any]:
        ...


class EconomicReleaseSourcePort(Protocol):
    """One official schedule of announcements."""

    source_id: str
    name: str
    is_yearly: bool  # a schedule kept in the project, which has to be extended every year

    def fetch(self) -> List[EconomicRelease]:
        """Read the schedule; raise when it cannot be read."""
        ...


class EconomicReleaseStorePort(Protocol):
    """The last schedule read from each source, kept across restarts."""

    def load(self, source_id: str) -> Optional[Tuple[datetime, List[EconomicRelease]]]:
        ...

    def save(self, source_id: str, fetched_at: datetime, releases: List[EconomicRelease]) -> None:
        ...
