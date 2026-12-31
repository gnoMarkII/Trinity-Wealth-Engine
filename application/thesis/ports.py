"""Hexagonal Ports for Structured Thesis & As-Of Research State.

Architecture Rule (Layer 2 - Application):
Depends only on Core Domain and standard library Protocols.
Zero imports from infrastructure, SQLite, or API layers.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import List, Optional, Protocol, Sequence

from core.thesis.metrics import QuarterFigure
from core.thesis.models import (
    ThesisClaimRecord,
    ThesisExceptionRow,
)


class ThesisStorePort(Protocol):
    """Port for persisting and loading append-only thesis claim records."""

    def save_claim(self, claim: ThesisClaimRecord) -> None:
        """Saves a verified thesis claim record."""
        ...

    def get_active_claim(self, ticker: str) -> Optional[ThesisClaimRecord]:
        """Loads latest active claim for the ticker."""
        ...

    def load_claims(self, ticker: str) -> List[ThesisClaimRecord]:
        """Loads all historical claims for the ticker."""
        ...

    def list_all_active_claims(self) -> List[ThesisClaimRecord]:
        """Lists active claims across all tracked tickers."""
        ...


class ThesisExceptionStorePort(Protocol):
    """Port for persisting and managing watchdog exceptions."""

    def insert_exception(self, exc: ThesisExceptionRow) -> None:
        ...

    def list_pending_exceptions(self, ticker: Optional[str] = None, limit: int = 50) -> List[ThesisExceptionRow]:
        ...

    def acknowledge_exception(self, exception_id: str) -> None:
        ...

    def supersede_exceptions(self, claim_ids: Sequence[str]) -> int:
        """Closes pending rows raised against claims that are no longer in force."""
        ...

    def resolve_exceptions(self, exception_ids: Sequence[str]) -> int:
        """Closes pending rows whose condition has cleared."""
        ...


class QuarterFigurePort(Protocol):
    """Port for reported quarterly figures that saved analyses do not hold."""

    def latest(self, ticker: str, metric_name: str) -> Optional[QuarterFigure]:
        """Latest saved figure; never waits for the network."""
        ...

    def record(self, ticker: str, metric_name: str, figure: QuarterFigure) -> None:
        """Adds a figure entered by hand; earlier entries stay in history."""
        ...

    def refresh(self, ticker: str) -> None:
        """Fetches the company's latest statements."""
        ...


class ResultsDayPort(Protocol):
    """Port for the next day a company is expected to report."""

    def saved_results_day(self, ticker: str) -> Optional[date]:
        """The day from the last calendar read, unless it has passed or is old; never waits for the network."""
        ...

    def refresh_results_day(self, ticker: str) -> None:
        """Reads the calendar again when the saved copy is a day old."""
        ...


class MarketObservationPort(Protocol):
    """Port for fetching latest point-in-time metrics for watchdog verification."""

    def snapshot(self) -> "MarketObservationPort":
        """Return an observer that answers every query from a single read of the source."""
        ...

    def get_financial_metric(self, ticker: str, metric_name: str) -> Optional[Decimal]:
        ...
