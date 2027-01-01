"""State of the database, the data sources and the AI budget."""
from collections import Counter
from datetime import date
from decimal import Decimal
from typing import Callable, Dict, Optional, Sequence

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.ai_budget_repository as ai_budget_repo_dao
import api.db.repositories.data_health_repository as data_health_repo_dao
from application.resilience.ai_cost_service import AiBudgetPort
from application.resilience.data_health_service import DataHealthStorePort
from application.resilience.health_service import DatabaseHealthPort
from core.data_health.state import Report, SourceState


class SqliteDatabaseHealthAdapter(_SqliteAdapterBase, DatabaseHealthPort):
    """Concrete SQLite adapter implementing DatabaseHealthPort with guaranteed connection closing."""

    def ping(self) -> bool:
        with self._connection() as conn:
            conn.execute("SELECT 1").fetchone()
            return True


class SqliteDataHealthAdapter(_SqliteAdapterBase, DataHealthStorePort):
    """States and daily totals of outside sources; several programs may add to them at once."""

    def add(self, reports: Sequence[Report], day_of: Callable[[Report], date], keep_from: date) -> None:
        totals = Counter((r.dataset, day_of(r).isoformat(), r.outcome.value) for r in reports)
        with self._connection(write=True) as conn:
            stored = data_health_repo_dao.load_states(conn)
            changed: Dict[str, SourceState] = {}
            for r in reports:
                if r.dataset not in changed:
                    changed[r.dataset] = SourceState.from_dict(stored.get(r.dataset, {}))
                changed[r.dataset].apply(r)
            data_health_repo_dao.save_states(conn, {name: state.to_dict() for name, state in changed.items()})
            data_health_repo_dao.add_daily(conn, [(*key, times) for key, times in totals.items()])
            data_health_repo_dao.delete_daily_before(conn, keep_from.isoformat())

    def load_states(self) -> Dict[str, SourceState]:
        with self._connection() as conn:
            return {name: SourceState.from_dict(raw) for name, raw in data_health_repo_dao.load_states(conn).items()}

    def load_daily(self, since: date) -> Dict[str, Dict[str, Dict[str, int]]]:
        out: Dict[str, Dict[str, Dict[str, int]]] = {}
        with self._connection() as conn:
            for row in data_health_repo_dao.load_daily(conn, since.isoformat()):
                out.setdefault(row["dataset"], {}).setdefault(row["day"], {})[row["outcome"]] = row["times"]
        return out


class SqliteAiBudgetAdapter(_SqliteAdapterBase, AiBudgetPort):
    """The most the user wants to spend on AI in a month, in US dollars."""

    def load(self) -> Optional[Decimal]:
        with self._connection() as conn:
            usd = ai_budget_repo_dao.load(conn)
        return Decimal(usd) if usd is not None else None

    def save(self, usd: Optional[Decimal]) -> None:
        with self._connection(write=True) as conn:
            ai_budget_repo_dao.save(conn, None if usd is None else str(usd))
