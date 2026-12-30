from __future__ import annotations

from typing import Optional, Protocol

from core.company_data.models import CompanyAnswer, Fetched, Part


class CompanyDataUnavailableError(RuntimeError):
    """The source failed a moment ago and is not asked again yet."""


class CompanySourcePort(Protocol):
    name: str

    def fetch(self, symbol: str, part: Part) -> Fetched:
        """Raises when the source does not answer."""
        ...


class CompanyStorePort(Protocol):
    """Never raises: without it every answer still comes from the source."""

    def latest(self, symbol: str, part: Part) -> Optional[CompanyAnswer]:
        """The last whole answer."""
        ...

    def save(self, answer: CompanyAnswer) -> None: ...
