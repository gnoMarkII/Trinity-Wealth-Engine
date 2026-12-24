"""Application service and ports for system component health and harness telemetry."""
from __future__ import annotations

from typing import Any, Callable, Dict, Protocol, Tuple


class DatabaseHealthPort(Protocol):
    """Port for verifying primary relational database connectivity."""

    def ping(self) -> bool:
        ...


class LlmHealthPort(Protocol):
    """Port for verifying LLM provider preflight readiness."""

    def is_ready(self) -> Tuple[bool, str]:
        ...


class TelemetryStatsPort(Protocol):
    """Port for aggregating harness probe telemetry statistics."""

    def aggregate_statistics(self) -> Dict[str, Any]:
        ...


class SystemHealthService:
    """Coordinates component health checks and telemetry aggregation via ports."""

    def __init__(
        self,
        db_health: DatabaseHealthPort,
        llm_health: LlmHealthPort | Callable[[], Tuple[bool, str]],
        telemetry_stats: TelemetryStatsPort | Callable[[], Dict[str, Any]],
        market_status: Callable[[], str] = lambda: "unknown",
    ) -> None:
        self._db_health = db_health
        self._llm_health = llm_health
        self._telemetry_stats = telemetry_stats
        self._market_status = market_status

    def get_component_health(self) -> dict[str, str]:
        """Check status of core system components (API, Database, Job Worker, Market Provider, LLM)."""
        health: dict[str, str] = {
            "api": "ok",
            "database": "ok",
            "job_worker": "ok",
            "market_provider": "unknown",
            "llm": "ok",
        }

        try:
            if not self._db_health.ping():
                health["database"] = "unavailable"
        except Exception:
            health["database"] = "unavailable"

        try:
            health["market_provider"] = self._market_status()
        except Exception:
            pass  # stays unknown

        try:
            if callable(self._llm_health):
                is_llm_ready, _ = self._llm_health()
            else:
                is_llm_ready, _ = self._llm_health.is_ready()
            if not is_llm_ready:
                health["llm"] = "unavailable"
        except Exception:
            health["llm"] = "unavailable"

        return health

    def get_harness_telemetry(self) -> Dict[str, Any]:
        """Return aggregated probe telemetry statistics for continuous learning diagnostics."""
        try:
            if callable(self._telemetry_stats):
                return self._telemetry_stats()
            return self._telemetry_stats.aggregate_statistics()
        except Exception as exc:
            return {
                "total_events": 0,
                "resolved_rate": 0.0,
                "issue_counts": {},
                "top_recurring_issues": [],
                "error": str(exc),
            }
