"""Cards of the Kanban board."""
from typing import Any, Dict, List, Optional

from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.kanban_repository as kanban_repo_dao
from application.kanban.ports import KanbanRepositoryPort


class SqliteKanbanRepositoryAdapter(_SqliteAdapterBase, KanbanRepositoryPort):
    """Concrete SQLite adapter for :class:`KanbanRepositoryPort`."""

    def list_kanban_cards(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            rows = kanban_repo_dao.list_kanban_cards(conn)
            return [dict(r) for r in rows]

    def list_kanban_card_versions(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return [dict(row) for row in kanban_repo_dao.list_kanban_card_versions(conn)]

    def get_kanban_card(self, card_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None

    def find_kanban_card_by_title_in_column(
        self, title: str, column_name: str, prompt: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.find_kanban_card_by_title_in_column(
                conn, title, column_name, prompt=prompt
            )
            return dict(row) if row else None

    def find_kanban_card_by_source_key(
        self, source_key: str
    ) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = kanban_repo_dao.find_kanban_card_by_source_key(conn, source_key)
            return dict(row) if row else None

    def create_kanban_card(
        self,
        card_id: str,
        title: str,
        column_name: str,
        flow: str = "manager",
        prompt: Optional[str] = None,
        source_key: Optional[str] = None,
        scope: str = "both",
        discord_notify: bool = True,
        is_verified: bool = True,
    ) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.create_kanban_card(
                conn=conn,
                card_id=card_id,
                title=title,
                column_name=column_name,
                flow=flow,
                prompt=prompt,
                source_key=source_key,
                scope=scope,
                is_verified=is_verified,
                discord_notify=discord_notify,
            )

    def update_kanban_card(
        self,
        card_id: str,
        title: str,
        flow: str,
        prompt: Optional[str] = None,
        scope: str = "both",
        discord_notify: Optional[bool] = None,
    ) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.update_kanban_card(
                conn=conn,
                card_id=card_id,
                title=title,
                flow=flow,
                prompt=prompt,
                scope=scope,
                discord_notify=discord_notify,
            )

    def delete_kanban_card(self, card_id: str) -> bool:
        with self._connection(write=True) as conn:
            existing = kanban_repo_dao.get_kanban_card(conn, card_id)
            if existing is None:
                return False
            kanban_repo_dao.delete_kanban_card(conn, card_id)
            return True

    def move_kanban_card(
        self,
        card_id: str,
        target_column: str,
        job_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._connection(write=True) as conn:
            kanban_repo_dao.move_kanban_card(conn, card_id, target_column, job_id=job_id)
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None

    def update_kanban_display_seq(self, card_id: str, new_seq: int) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.update_kanban_display_seq(conn, card_id, new_seq)

    def toggle_discord(
        self, card_id: str, enabled: Optional[bool] = None
    ) -> Optional[Dict[str, Any]]:
        with self._connection(write=True) as conn:
            kanban_repo_dao.toggle_kanban_card_discord(
                conn, card_id, enabled=enabled if enabled is not None else True
            )
            row = kanban_repo_dao.get_kanban_card(conn, card_id)
            return dict(row) if row else None


class SqliteNewsFunnelCardAdapter(_SqliteAdapterBase):
    """Connection-bound Kanban adapter for News Funnel approval cards (zero api.state_db)."""

    def upsert_open_card(self, card: Dict[str, Any]) -> Dict[str, Any]:
        with self._connection(write=True) as conn:
            row = kanban_repo_dao.upsert_open_card(conn, card)
            return dict(row)

    def list_cards(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            return [dict(row) for row in kanban_repo_dao.list_kanban_cards(conn)]

    def find_open_card(self, flow: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM kanban_cards WHERE flow = ? AND column_name IN ('backlog', 'approval') "
                "ORDER BY created_at ASC LIMIT 1",
                (flow,),
            ).fetchone()
            return dict(row) if row is not None else None

    def create_card(self, card: Dict[str, Any]) -> None:
        with self._connection(write=True) as conn:
            kanban_repo_dao.create_kanban_card(
                conn=conn,
                card_id=str(card.get("card_id") or ""),
                title=str(card.get("title") or ""),
                column_name=str(card.get("column_name") or "backlog"),
                flow=str(card.get("flow") or "news_funnel"),
                prompt=str(card.get("prompt")) if card.get("prompt") is not None else None,
                source_key=str(card.get("source_key")) if card.get("source_key") is not None else None,
                scope=str(card.get("scope") or "both"),
                is_verified=bool(card.get("is_verified", True)),
            )

    def update_card(self, card_id: str, card: Dict[str, Any]) -> None:
        with self._connection(write=True) as conn:
            existing = kanban_repo_dao.get_kanban_card(conn, card_id)
            kanban_repo_dao.update_kanban_card(
                conn=conn,
                card_id=card_id,
                title=str(card.get("title") or (existing["title"] if existing else "")),
                prompt=str(card.get("prompt")) if card.get("prompt") is not None else (existing["prompt"] if existing else None),
                flow=str(card.get("flow") or (existing["flow"] if existing else "news_funnel")),
                scope=str(card.get("scope") or (existing["scope"] if existing else "both")),
            )
