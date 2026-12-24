"""Turns on the notes about outside data sources in a program: the web server or a scheduled script."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from api.db.adapters import SqliteDataHealthAdapter
from application.resilience.data_health_service import DataHealthService
from core.data_health import set_sink


@contextmanager
def recording_data_health() -> Iterator[DataHealthService]:
    service = DataHealthService(SqliteDataHealthAdapter())
    set_sink(service.note)
    try:
        yield service
    finally:
        set_sink(None)
        service.save()
